"""
model_rx_neighborhood.py  (same pipeline as modeltrain.py)
==========================================================
Tree-level harvest (kept / removed) model.

Features (X) are PRE-treatment only: tree size, 10 m neighborhood metrics,
treatment intensity, BAT, and Treat_Type. Labels (y) come from POST LiDAR
(POST is never used as a predictor).

Neighborhood metrics use every PRE tree in the CORE mosaic (including the
40 m tile buffer produced by makinggrids + bufferhandling). Training rows
are then subset to FOCAL trees whose stem falls inside the unit shapefile.

Inputs
------
Per site in SITES:
  PRE_DIR  — segmented CORE tiles with global_tree_id / PredInstance
  POST_DIR — cropped post-treatment LAS/LAZ
  SHP      — unit polygons with Treat_Type, Intensity, BAT

Outputs
-------
  OUT_DIR/modeltrain_data.joblib
  OUT_DIR/modeltrain_model.joblib

How to run
----------
    python model_rx_neighborhood.py --site site_a
    python model_rx_neighborhood.py --round1
    python model_rx_neighborhood.py --train-only
    python model_rx_neighborhood.py --status

Requires modeltreattype.py on PYTHONPATH (same folder).
Replace every CHANGE_ME path in SITES and OUT_DIR with your own folders.
"""
from __future__ import annotations

import argparse
import os
import gc
import sys
import time
from pathlib import Path

import joblib
import laspy
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

import modeltreattype as mt

# ---------------------------------------------------------------------------
# CHANGE THESE. PRE_DIR = CORE .laz with tree IDs. POST_DIR = post-harvest
# .laz used only for labels. SHP = unit polygons (Treat_Type, Intensity, BAT).
# ---------------------------------------------------------------------------
SITE_NOW = "site_a"
ROUND1 = ("site_a",)
DEFERRED = ()

SHP_DIR = Path(os.environ.get("SHP_DIR", r"CHANGE_ME/path/to/shapefiles"))

SITES = {
    "site_a": {
        "PRE_DIR": Path(r"CHANGE_ME/path/to/pre_core_laz"),
        "POST_DIR": Path(r"CHANGE_ME/path/to/post_cropped_laz"),
        "SHP": SHP_DIR / "units.shp",
    },
}

OUT_DIR = Path(os.environ.get("MODEL_OUT_DIR", r"CHANGE_ME/path/to/model_outputs"))
DATA_STORE = OUT_DIR / "modeltrain_data.joblib"
MODEL_PATH = OUT_DIR / "modeltrain_model.joblib"

NEIGH_R_MAIN = 10.0
NEIGH_R_ALT = 20.0
COVER_CELL_M = 1.0
H_BINS = np.arange(0.0, 42.0, 3.0)

# Tree size (PRE) + 10 m neighborhood + intensity/BAT + prescription.
# 20 m columns are stored but not in the default X (ablation later).
FEATURE_COLS = [
    "h_p95",
    "crown_area",
    "n_points",
    "ca_comp_10",
    "clark_evans_10",
    "vert_complex_10",
    "canopy_cover_10",
    "intensity",
    "bat",
    "rx_SAV",
    "rx_UEA",
    "rx_MSOR",
    "rx_MASOR",
    "rx_GL",
    "rx_WUI",
    "rx_IT",
    "rx_SI",
    "rx_UNK",
]
# Same model without Treat_Type — tests whether prescription adds information.
FEATURE_COLS_NO_RX = [c for c in FEATURE_COLS if not c.startswith("rx_")]

TREE_ID_DIMS = tuple(mt.TREE_ID_DIMS) + (
    "preds_instance_segmentation",
    "instance",
    "InstanceID",
)


def list_laz_deep(folder: Path, max_depth: int = 2) -> list[Path]:
    """LAZ at folder and up to two subfolder levels (SAT TILE_* folders)."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    out: list[Path] = []
    seen: set[str] = set()
    stack = [(folder, 0)]
    while stack:
        d, dep = stack.pop()
        try:
            kids = list(d.iterdir())
        except OSError as e:
            print(f"  listdir fail {d}: {e}", flush=True)
            continue
        for p in kids:
            name = p.name.lower()
            if p.is_file() and name.endswith((".laz", ".las")):
                key = str(p).lower()
                if key not in seen:
                    seen.add(key)
                    out.append(p)
            elif p.is_dir() and dep < max_depth and name not in {".git", "__pycache__"}:
                stack.append((p, dep + 1))
    return sorted(out, key=lambda x: x.name.lower())


def laz_dim_names(path: Path) -> tuple[list[str], str | None]:
    try:
        with laspy.open(str(path)) as r:
            names = [str(n) for n in r.header.point_format.dimension_names]
            try:
                names.extend(str(n) for n in r.header.point_format.extra_dimension_names)
            except Exception:
                pass
            try:
                for ed in getattr(r.header, "extra_bytes", []) or []:
                    names.append(str(getattr(ed, "name", "")))
            except Exception:
                pass
        clean = []
        seen = set()
        for n in names:
            n = n.strip().strip("\x00")
            if n and n.lower() not in seen:
                seen.add(n.lower())
                clean.append(n)
        return clean, None
    except Exception as e:
        return [], f"{type(e).__name__}: {e}"


def has_tree_id_dims(names: list[str]) -> bool:
    lower = {n.lower() for n in names}
    return any(t.lower() in lower for t in TREE_ID_DIMS)


def _core_candidates(pre_dir: Path) -> list[Path]:
    raw = Path(pre_dir)
    bases = [raw, raw.parent, raw.parent.parent]
    extra = []
    for b in bases:
        extra.extend(
            [
                b,
                b / "core",
                b / "buffer_globalid" / "core",
                b / "gridsegmented_globalid" / "core",
                b / "gridsegmnted",
                b / "gridsegmented",
                b / "gridsegmneted",
                b / "segmentedgrid",
            ]
        )
    out, seen = [], set()
    for c in extra:
        key = str(c).lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def resolve_pre_core_dir(pre_dir: Path) -> Path:
    """Find CORE LAZ with a tree-id extra dim. Prints why a folder is skipped."""
    tried = []
    for cand in _core_candidates(pre_dir):
        if not cand.is_dir():
            continue
        files = list_laz_deep(cand)
        print(f"  PRE probe {cand}  n_laz={len(files)}", flush=True)
        if not files:
            tried.append(f"{cand} (empty)")
            continue
        ok = False
        for f in files[:5]:
            names, err = laz_dim_names(f)
            extras = [n for n in names if n.lower() not in {
                "x", "y", "z", "intensity", "return_number", "number_of_returns",
                "classification", "scan_angle_rank", "user_data", "point_source_id",
                "gps_time", "red", "green", "blue", "nir", "scan_direction_flag",
                "edge_of_flight_line", "synthetic", "key_point", "withheld",
            }]
            if err:
                print(f"    {f.name} OPEN FAIL {err}", flush=True)
            else:
                print(f"    {f.name} extra={extras}", flush=True)
                if has_tree_id_dims(names):
                    ok = True
        if not ok:
            for f in files[5:]:
                names, err = laz_dim_names(f)
                if not err and has_tree_id_dims(names):
                    ok = True
                    print(f"    {f.name} has tree-id extra dim", flush=True)
                    break
        if ok:
            print(f"PRE CORE with tree-id: {cand}  n={len(files)}", flush=True)
            return cand
        tried.append(f"{cand} (n={len(files)}, no tree-id extra dim)")
    raise RuntimeError(
        "No PRE LAZ with global_tree_id / PredInstance / TreeID. Tried:\n  "
        + "\n  ".join(tried)
    )


# ---------------------------------------------------------------------------
# Four PRE neighborhood functions. Neighbors may sit in the buffer.
# ---------------------------------------------------------------------------
def _knn_mean_local(pts: np.ndarray) -> float:
    """Mean nearest-neighbor distance inside a small point set (no KDTree)."""
    k = len(pts)
    d0 = pts[:, 0:1] - pts[:, 0]
    d1 = pts[:, 1:2] - pts[:, 1]
    d2 = d0 * d0 + d1 * d1
    np.fill_diagonal(d2, np.inf)
    return float(np.sqrt(d2.min(axis=1)).mean())


def neighborhood_at_radius(
    xy: np.ndarray,
    crown_area: np.ndarray,
    height: np.ndarray,
    radius: float,
    balls,
    idx: np.ndarray,
    n: int,
):
    """ca_comp, Clark-Evans R, vertical complexity from one query_ball list."""
    ca_comp = np.full(n, np.nan, dtype=np.float64)
    ce_r = np.full(n, np.nan, dtype=np.float64)
    vci = np.full(n, np.nan, dtype=np.float64)
    area = np.pi * float(radius) ** 2
    n_bins = len(H_BINS) - 1
    log_b = np.log(n_bins)
    ht_bin = np.clip(np.digitize(height, H_BINS) - 1, 0, n_bins - 1)
    for j, neigh in enumerate(balls):
        gi = int(idx[j])
        neigh = np.asarray(neigh, dtype=np.int64)
        others = neigh[neigh != j]
        if len(others) == 0:
            ca_comp[gi] = 0.0
            vci[gi] = 0.0
            continue
        dxy = xy[others] - xy[j]
        dist = np.maximum(np.sqrt(dxy[:, 0] * dxy[:, 0] + dxy[:, 1] * dxy[:, 1]), 0.5)
        cai = max(float(crown_area[j]), 0.5)
        ca_comp[gi] = float(np.sum((crown_area[others] / cai) / dist))
        counts = np.bincount(ht_bin[neigh], minlength=n_bins).astype(np.float64)
        s = counts.sum()
        if s < 1 or len(neigh) < 2:
            vci[gi] = 0.0
        else:
            p = counts[counts > 0] / s
            vci[gi] = float(-np.sum(p * np.log(p)) / log_b)
        if len(neigh) >= 3:
            dens = len(neigh) / area
            r_exp = 0.5 / np.sqrt(dens)
            if r_exp > 1e-9:
                ce_r[gi] = _knn_mean_local(xy[neigh]) / r_exp
    return ca_comp, ce_r, vci


def paint_cover_grid(xy: np.ndarray, crown_area: np.ndarray, cell: float = COVER_CELL_M):
    """1 m occupancy from equivalent-area crown disks (buffer stems included)."""
    rad = np.sqrt(np.maximum(crown_area, 0.0) / np.pi)
    ok = np.isfinite(xy).all(axis=1) & np.isfinite(rad) & (rad > 0)
    if not np.any(ok):
        return None
    pad = float(np.nanmax(rad[ok])) + 2.0 * cell
    xmin = float(xy[ok, 0].min()) - pad
    ymin = float(xy[ok, 1].min()) - pad
    xmax = float(xy[ok, 0].max()) + pad
    ymax = float(xy[ok, 1].max()) + pad
    nx = int(np.ceil((xmax - xmin) / cell)) + 1
    ny = int(np.ceil((ymax - ymin) / cell)) + 1
    grid = np.zeros((ny, nx), dtype=np.uint8)
    inv = 1.0 / cell
    for i in np.flatnonzero(ok):
        r = float(rad[i])
        cx = (float(xy[i, 0]) - xmin) * inv
        cy = (float(xy[i, 1]) - ymin) * inv
        ir = int(np.ceil(r * inv))
        i0 = max(0, int(cx) - ir)
        i1 = min(nx, int(cx) + ir + 1)
        j0 = max(0, int(cy) - ir)
        j1 = min(ny, int(cy) + ir + 1)
        if i1 <= i0 or j1 <= j0:
            continue
        yy, xx = np.ogrid[j0:j1, i0:i1]
        mask = (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= (r * inv) ** 2
        grid[j0:j1, i0:i1] |= mask.astype(np.uint8)
    return grid, xmin, ymin, cell


def sample_cover(xy: np.ndarray, packed, radius: float) -> np.ndarray:
    n = len(xy)
    out = np.full(n, np.nan, dtype=np.float64)
    if packed is None:
        return out
    grid, xmin, ymin, cell = packed
    ny, nx = grid.shape
    ir = int(np.ceil(radius / cell))
    yy, xx = np.ogrid[-ir : ir + 1, -ir : ir + 1]
    disk = (xx * xx + yy * yy) <= (radius / cell) ** 2
    n_disk = int(disk.sum())
    if n_disk < 1:
        return out
    inv = 1.0 / cell
    for i in range(n):
        if not np.isfinite(xy[i]).all():
            continue
        ci = int(np.floor((float(xy[i, 0]) - xmin) * inv))
        cj = int(np.floor((float(xy[i, 1]) - ymin) * inv))
        i0, i1 = ci - ir, ci + ir + 1
        j0, j1 = cj - ir, cj + ir + 1
        pi0, pj0 = 0, 0
        pi1, pj1 = disk.shape[1], disk.shape[0]
        if i0 < 0:
            pi0 = -i0
            i0 = 0
        if j0 < 0:
            pj0 = -j0
            j0 = 0
        if i1 > nx:
            pi1 -= i1 - nx
            i1 = nx
        if j1 > ny:
            pj1 -= j1 - ny
            j1 = ny
        if i1 <= i0 or j1 <= j0:
            continue
        patch = grid[j0:j1, i0:i1]
        m = disk[pj0:pj1, pi0:pi1]
        if patch.shape != m.shape:
            continue
        out[i] = float(patch[m].mean()) if m.any() else np.nan
    return out


def add_neighborhood_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute 10 m and 20 m metrics on ALL rows (focal + buffer)."""
    out = df.copy()
    xy_all = np.column_stack(
        [
            pd.to_numeric(out["stem_x"], errors="coerce").to_numpy(dtype=np.float64),
            pd.to_numeric(out["stem_y"], errors="coerce").to_numpy(dtype=np.float64),
        ]
    )
    ca_all = pd.to_numeric(out["crown_area"], errors="coerce").to_numpy(dtype=np.float64)
    ht_all = pd.to_numeric(out["h_p95"], errors="coerce").to_numpy(dtype=np.float64)
    n = len(out)
    finite = np.isfinite(xy_all).all(axis=1)
    print(
        f"Neighborhood on {n:,} PRE trees (focal+buffer) at "
        f"{NEIGH_R_MAIN:.0f} m and {NEIGH_R_ALT:.0f} m ...",
        flush=True,
    )
    t0 = time.time()
    packed = paint_cover_grid(xy_all, ca_all)
    print(f"  cover grid painted in {time.time()-t0:.1f}s", flush=True)
    xy_f = xy_all[finite]
    ca_f = ca_all[finite]
    ht_f = ht_all[finite]
    idx = np.flatnonzero(finite)
    kd = cKDTree(xy_f) if int(finite.sum()) >= 2 else None
    for rad, tag in ((NEIGH_R_MAIN, "10"), (NEIGH_R_ALT, "20")):
        t1 = time.time()
        if kd is None:
            out[f"ca_comp_{tag}"] = np.nan
            out[f"clark_evans_{tag}"] = np.nan
            out[f"vert_complex_{tag}"] = np.nan
        else:
            balls = kd.query_ball_point(xy_f, r=float(rad))
            ca_c, ce, vc = neighborhood_at_radius(xy_f, ca_f, ht_f, rad, balls, idx, n)
            out[f"ca_comp_{tag}"] = ca_c
            out[f"clark_evans_{tag}"] = ce
            out[f"vert_complex_{tag}"] = vc
        out[f"canopy_cover_{tag}"] = sample_cover(xy_all, packed, rad)
        print(
            f"  r={tag} m ({time.time()-t1:.1f}s)  "
            f"ca_comp median={np.nanmedian(out[f'ca_comp_{tag}']):.3f}  "
            f"CE-R median={np.nanmedian(out[f'clark_evans_{tag}']):.3f}  "
            f"VCI median={np.nanmedian(out[f'vert_complex_{tag}']):.3f}  "
            f"cover median={np.nanmedian(out[f'canopy_cover_{tag}']):.3f}",
            flush=True,
        )
    print(f"Neighborhood wall {time.time() - t0:.1f}s", flush=True)
    return out


def matrix_X(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    X = np.column_stack(
        [pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64) for c in cols]
    )
    col_med = np.nanmedian(X, axis=0)
    col_med = np.where(np.isfinite(col_med), col_med, 0.0)
    inds = np.where(~np.isfinite(X))
    X[inds] = col_med[inds[1]]
    return X.astype(np.float32)


def print_scores(y_true, y_pred, title: str):
    acc = accuracy_score(y_true, y_pred)
    f1m = f1_score(y_true, y_pred, average="macro", zero_division=0)
    print(f"\n=== {title} ===", flush=True)
    print(f"acc={acc:.4f}  macro_F1={f1m:.4f}", flush=True)
    print(classification_report(y_true, y_pred, digits=4, zero_division=0), flush=True)
    print(confusion_matrix(y_true, y_pred, labels=["kept", "removed"]), flush=True)
    return acc, f1m


def load_store() -> pd.DataFrame:
    if DATA_STORE.exists():
        obj = joblib.load(DATA_STORE)
        if isinstance(obj, dict) and "df" in obj:
            return obj["df"]
        if isinstance(obj, pd.DataFrame):
            return obj
    return pd.DataFrame()


def save_store(df: pd.DataFrame) -> None:
    joblib.dump({"df": df}, DATA_STORE)
    print(f"Saved {len(df):,} rows -> {DATA_STORE}", flush=True)


def unit_name_of(row, site_id: str) -> str:
    """Unit id from shapefile attributes. Edit the field names for your SHP."""
    for key in (
        "Unit",
        "unit_name",
        "NAME",
        "Name",
        "CutUnit",
        "Poly_Name",
        "Unit_Numbe",
        "SUID",
    ):
        tok = mt._fmt_unit_token(row.get(key))
        if tok:
            return tok
    return ""


def assign_site_split(df: pd.DataFrame, site_id: str, shp: Path) -> pd.DataFrame:
    """Attach Treat_Type/Intensity/BAT from the new Rx SHP; hold out units for TEST/VAL."""
    import geopandas as gpd
    from shapely.geometry import Point as ShpPoint
    from shapely.ops import unary_union

    out = df.copy()
    g = gpd.read_file(Path(shp))
    if g.empty:
        raise RuntimeError(f"Empty shapefile: {shp}")
    if g.crs is None:
        g = g.set_crs(mt.LIDAR_CRS)
    elif str(g.crs) != mt.LIDAR_CRS:
        g = g.to_crs(mt.LIDAR_CRS)
    g = g[g.geometry.notna()].copy()
    g["unit_name"] = [unit_name_of(r, site_id) for _, r in g.iterrows()]
    units = [u for u in g["unit_name"].astype(str).tolist() if u]
    unit_names = sorted(set(units))
    n_test = mt.n_jsb_test_units(len(unit_names))
    listed = [
        str(x)
        for x in mt.JSB_TEST_UNITS.get(str(site_id).lower(), ())
        if str(x) in set(units)
    ]
    if listed:
        hold = listed[:n_test]
        extra = [u for u in mt.choose_holdout_names(unit_names, n_test, mt.HOLDOUT_SEED) if u not in hold]
        if len(hold) < n_test:
            hold = (hold + extra)[:n_test]
    else:
        hold = mt.choose_holdout_names(unit_names, n_test, mt.HOLDOUT_SEED)
    hold_set = set(hold)
    print(
        f"HOLDOUT [{site_id}] TEST units={hold}  n_units={len(unit_names)}  shp={shp.name}",
        flush=True,
    )
    rx_keep = ["unit_name", "geometry"]
    for c in ("Treat_Type", "Intensity", "BAT"):
        if c in g.columns:
            rx_keep.append(c)
    pts = gpd.GeoDataFrame(
        {
            "geometry": [
                ShpPoint(float(x), float(y))
                for x, y in zip(
                    pd.to_numeric(out["stem_x"], errors="coerce"),
                    pd.to_numeric(out["stem_y"], errors="coerce"),
                )
            ]
        },
        crs=mt.LIDAR_CRS,
    )
    hit = gpd.sjoin(pts, g[rx_keep], how="left", predicate="within")
    if hit.index.duplicated().any():
        hit = hit[~hit.index.duplicated(keep="first")]
    hit = hit.reindex(pts.index)
    out["unit_name"] = hit["unit_name"].astype(str).fillna("").to_numpy()
    if "Treat_Type" in hit.columns:
        out["treat_type"] = [mt.normalize_treat_type(v) for v in hit["Treat_Type"].to_numpy()]
    else:
        out["treat_type"] = "UNK"
    if "Intensity" in hit.columns:
        out["intensity"] = pd.to_numeric(hit["Intensity"], errors="coerce").to_numpy(dtype=np.float64)
    else:
        out["intensity"] = np.full(len(out), np.nan, dtype=np.float64)
    if "BAT" in hit.columns:
        out["bat"] = pd.to_numeric(hit["BAT"], errors="coerce").to_numpy(dtype=np.float64)
    else:
        out["bat"] = np.full(len(out), np.nan, dtype=np.float64)
    xy = np.column_stack(
        [
            pd.to_numeric(out["stem_x"], errors="coerce").to_numpy(dtype=np.float64),
            pd.to_numeric(out["stem_y"], errors="coerce").to_numpy(dtype=np.float64),
        ]
    )
    test_poly = unary_union(g.loc[g["unit_name"].astype(str).isin(hold_set), "geometry"])
    in_test = np.zeros(len(out), dtype=bool)
    if test_poly is not None and not getattr(test_poly, "is_empty", True):
        in_test = mt.points_in_poly_mask(xy, test_poly)
    val_listed = [
        str(x)
        for x in mt.JSB_VAL_UNITS.get(str(site_id).lower(), ())
        if str(x) in set(units) and str(x) not in hold_set
    ]
    n_val_want = max(1, int(round(float(mt.VAL_FRAC) * len(set(units)))))
    rest = [u for u in unit_names if u not in hold_set]
    if val_listed:
        val_hold = val_listed[:n_val_want]
    else:
        val_hold = mt.choose_holdout_names(rest, min(n_val_want, max(len(rest) - 1, 0)), mt.HOLDOUT_SEED + 1)
    val_set = set(val_hold)
    val_poly = unary_union(g.loc[g["unit_name"].astype(str).isin(val_set), "geometry"])
    in_val = np.zeros(len(out), dtype=bool)
    if val_poly is not None and not getattr(val_poly, "is_empty", True):
        in_val = mt.points_in_poly_mask(xy, val_poly) & (~in_test)
    split = np.full(len(out), "train", dtype=object)
    split[in_val] = "val"
    split[in_test] = "test"
    out["split"] = split
    print(
        f"  Treat_Type counts: "
        + ", ".join(
            f"{t}={int((np.asarray(out['treat_type'])==t).sum())}"
            for t in sorted(set(out["treat_type"]))
        ),
        flush=True,
    )
    print(
        f"  split TRAIN={int((split=='train').sum())} VAL={int((split=='val').sum())} "
        f"TEST={int((split=='test').sum())}  VAL units={val_hold}",
        flush=True,
    )
    return out


def build_site(site_id: str) -> pd.DataFrame:
    if site_id not in SITES:
        raise SystemExit(f"Unknown site {site_id}. Known: {sorted(SITES)}")
    cfg = SITES[site_id]
    for key in ("PRE_DIR", "POST_DIR", "SHP"):
        if "CHANGE_ME" in str(cfg[key]):
            raise SystemExit(
                f"Set SITES['{site_id}']['{key}'] to your LAS/LAZ or shapefile path."
            )
    if "CHANGE_ME" in str(OUT_DIR):
        raise SystemExit("Set OUT_DIR to a folder for joblib outputs.")
    print(f"\n######## BUILD SITE {site_id} ########", flush=True)
    pre_dir = resolve_pre_core_dir(cfg["PRE_DIR"])
    post_dir = mt.laz_dir(cfg["POST_DIR"])
    shp = cfg["SHP"]
    print(f"  PRE  {pre_dir}", flush=True)
    print(f"  POST {post_dir}", flush=True)
    print(f"  SHP  {shp}", flush=True)
    if not post_dir.is_dir():
        raise FileNotFoundError(f"POST missing: {post_dir}")
    if not shp.exists():
        raise FileNotFoundError(f"SHP missing: {shp}")

    unit_poly = mt.load_unit_polygon(shp)

    pre_files = list_laz_deep(pre_dir)
    post_files = list_laz_deep(post_dir) or mt.list_laz_files(post_dir)
    t = time.time()
    print(f"  folder={pre_dir}  n={len(pre_files)}", flush=True)
    pre_xyz, pre_tid = mt.merge_laz_files(pre_files, True)
    print(f"MERGE PRE {time.time()-t:.1f}s", flush=True)
    t = time.time()
    print(f"  folder={post_dir}  n={len(post_files)}", flush=True)
    post_xyz, _ = mt.merge_laz_files(post_files, False)
    print(f"MERGE POST {time.time()-t:.1f}s", flush=True)

    pre_xyz, pre_tid, post_xyz, _, _ = mt.require_laz_coverage(
        pre_xyz, post_xyz, site_id, pre_tid=pre_tid
    )

    # ALL trees in the mosaic = focal + buffer (do not clip yet).
    trees = mt.build_trees_from_global_ids(pre_xyz, pre_tid)
    trees = mt.apply_pre_agl_heights(trees, pre_xyz)

    xy_all = np.array([tr["stem_xy"] for tr in trees], dtype=np.float64)
    in_unit = mt.points_in_poly_mask(xy_all, unit_poly)
    print(
        f"Stems in mosaic={len(trees):,}  focal (inside unit)={int(in_unit.sum()):,}  "
        f"buffer-only={int((~in_unit).sum()):,}",
        flush=True,
    )

    pre_grid = mt.AglCanopyGrid(pre_xyz, name="PRE")
    del pre_xyz
    gc.collect()
    post_grid = mt.AglCanopyGrid(post_xyz, name="POST")
    del post_xyz
    gc.collect()

    # Labels on everyone we can; model will keep focal only.
    trees = mt.label_all(trees, pre_grid, post_grid)
    del pre_grid, post_grid
    gc.collect()

    rows = []
    for tr, foc in zip(trees, in_unit.tolist()):
        rows.append(
            {
                "site_id": site_id,
                "plot_id": site_id,
                "global_tree_id": int(tr["global_tree_id"]),
                "stem_id": int(tr["stem_id"]),
                "is_focal": bool(foc),
                "label": tr["label"],
                "stem_x": float(tr["stem_xy"][0]),
                "stem_y": float(tr["stem_xy"][1]),
                "h_p95": float(tr["h_p95"]),
                "h_max": float(tr["h_max"]),
                "n_points": int(tr["n"]),
                "crown_area": float(tr["crown_area"]),
            }
        )
    df = pd.DataFrame(rows)
    df = add_neighborhood_metrics(df)

    n_all = len(df)
    df = df.loc[df["is_focal"]].copy()
    print(
        f"Subset to focal trees: {len(df):,} / {n_all:,} "
        f"(buffer used in neighborhood, dropped from training rows)",
        flush=True,
    )

    df = assign_site_split(df, site_id, shp)
    df = mt.add_rx_feature_columns(df)
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0), flush=True)
    print(df.groupby(["treat_type", "label"]).size().unstack(fill_value=0), flush=True)
    return df.reset_index(drop=True)


def merge_into_store(new_df: pd.DataFrame, site_id: str) -> pd.DataFrame:
    old = load_store()
    if old.empty:
        out = new_df
    else:
        keep = old.loc[old["site_id"].astype(str) != str(site_id)]
        out = pd.concat([keep, new_df], ignore_index=True)
    save_store(out)
    return out


def fit_one(Xtr, ytr, Xva, yva, title: str):
    model = mt.CutModel()
    if Xva is not None and len(Xva) and yva is not None and len(yva):
        model.fit(Xtr, ytr, eval_X=Xva, eval_y=yva)
        pr = np.asarray(model._p_removed(Xva), dtype=np.float64)
        t_cut, _, _, _, _ = mt.choose_loso_threshold(pr, yva)
    else:
        model.fit(Xtr, ytr)
        pr = np.asarray(model._p_removed(Xtr), dtype=np.float64)
        t_cut, _, _, _, _ = mt.choose_loso_threshold(pr, ytr)
    model.threshold_ = float(t_cut)
    print(f"{title}: operating cutoff t={t_cut:.3f}", flush=True)
    return model, float(t_cut)


def train_from_store():
    df = load_store()
    if df.empty:
        raise RuntimeError(f"No rows in {DATA_STORE}. Run without --train-only first.")
    df = mt.add_rx_feature_columns(df)
    split = df["split"].astype(str).str.strip().str.lower().to_numpy()
    tr = split == "train"
    va = split == "val"
    te = split == "test"
    y = df["label"].to_numpy()
    print(
        f"Store n={len(df)} sites={sorted(df['site_id'].astype(str).unique())}  "
        f"TRAIN={int(tr.sum())} VAL={int(va.sum())} TEST={int(te.sum())}",
        flush=True,
    )
    print("Default X (prescription IN):", FEATURE_COLS, flush=True)

    X = matrix_X(df, FEATURE_COLS)
    Xn = matrix_X(df, FEATURE_COLS_NO_RX)
    Xva = X[va] if int(va.sum()) else None
    yva = y[va] if int(va.sum()) else None

    print("\n--- Model A: intensity + BAT + PRE neighborhood + Treat_Type ---", flush=True)
    m_rx, t_rx = fit_one(X[tr], y[tr], Xva, yva, "WITH Rx")
    m_rx.feature_names = list(FEATURE_COLS)
    mt.print_feature_importance(m_rx, title="IMPORTANCE WITH Rx")
    print_scores(y[tr], m_rx.predict(X[tr]), f"TRAIN WITH Rx @t={t_rx:.3f}")
    if int(te.sum()):
        pred_te = np.where(m_rx._p_removed(X[te]) >= t_rx, "removed", "kept")
        acc, f1m = print_scores(y[te], pred_te, f"TEST WITH Rx @t={t_rx:.3f}")
        mt.print_rx_slice_scores(df, y, pred_te, te, f"TEST WITH Rx @t={t_rx:.3f}")
    else:
        acc, f1m = 0.0, 0.0
        print("No TEST rows yet (need held-out units). Train scores only.", flush=True)

    print("\n--- Model B: same but NO Treat_Type (intensity + BAT + PRE still in) ---", flush=True)
    Xva_n = Xn[va] if int(va.sum()) else None
    m_norx, t_n = fit_one(Xn[tr], y[tr], Xva_n, yva, "NO Rx")
    m_norx.feature_names = list(FEATURE_COLS_NO_RX)
    mt.print_feature_importance(m_norx, title="IMPORTANCE NO Rx")
    if int(te.sum()):
        pred_n = np.where(m_norx._p_removed(Xn[te]) >= t_n, "removed", "kept")
        acc_n, f1_n = print_scores(y[te], pred_n, f"TEST NO Rx @t={t_n:.3f}")
        print(
            f"\nRx increment on TEST: macro_F1 WITH={f1m:.4f}  WITHOUT={f1_n:.4f}  "
            f"delta={f1m - f1_n:+.4f}  (positive => prescription adds information)",
            flush=True,
        )
    joblib.dump(
        {
            "model_with_rx": m_rx,
            "model_no_rx": m_norx,
            "features": FEATURE_COLS,
            "features_no_rx": FEATURE_COLS_NO_RX,
            "t_with_rx": t_rx,
            "t_no_rx": t_n,
        },
        MODEL_PATH,
    )
    print(f"Wrote {MODEL_PATH}", flush=True)
    return f1m


def cmd_status():
    df = load_store()
    print(f"store={DATA_STORE} exists={DATA_STORE.exists()}", flush=True)
    if df.empty:
        print("empty", flush=True)
        return
    print(f"n={len(df)} sites={sorted(df['site_id'].astype(str).unique())}", flush=True)
    print(df.groupby(["site_id", "split", "label"]).size().unstack(fill_value=0), flush=True)
    if "treat_type" in df.columns:
        print(df.groupby(["site_id", "treat_type", "label"]).size().unstack(fill_value=0), flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--site", default=SITE_NOW, help="site to build this run")
    p.add_argument("--round1", action="store_true", help="build every site listed in ROUND1")
    p.add_argument("--force", action="store_true", help="allow sites listed in DEFERRED")
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--status", action="store_true")
    args = p.parse_args(argv)

    print("modeltrain.py — one tree-level harvest model across prescriptions", flush=True)
    print(f"round1={list(ROUND1)}  deferred={list(DEFERRED)}  store={DATA_STORE}", flush=True)

    if args.status:
        cmd_status()
        return 0
    if args.train_only:
        train_from_store()
        return 0

    if args.round1:
        for sid in ROUND1:
            df_site = build_site(sid)
            merge_into_store(df_site, sid)
        train_from_store()
        print("\nRound 1 done (deferred sites skipped).", flush=True)
        return 0

    site = str(args.site).strip().lower()
    if site in DEFERRED and not args.force:
        raise SystemExit(
            f"{site} is deferred. Finish round 1 first "
            f"({', '.join(ROUND1)}). Later: --site {site} --force"
        )
    df_site = build_site(site)
    merge_into_store(df_site, site)
    train_from_store()
    nxt = None
    if site in ROUND1:
        i = ROUND1.index(site)
        if i + 1 < len(ROUND1):
            nxt = ROUND1[i + 1]
    if nxt:
        print(f"\nDone. Next: python model_rx_neighborhood.py --site {nxt}", flush=True)
    else:
        print("\nDone.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
