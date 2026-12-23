"""
modeltreattype.py
=================
Tree-level cut-vs-keep model with prescription in X: Treat_Type one-hots,
Intensity, and BAT, plus local PRE neighborhood descriptors.

POST LiDAR is used for labels only. Default holdout is 70% train / 10% val /
20% test by treatment unit. GPU XGBoost when available.

Inputs
------
SITES list: PRE_DIR, POST_DIR, SHP_PRE, SHP_POST (see CONFIG).

Outputs
-------
  OUT_DIR/modeltreattype_data.joblib
  OUT_DIR/modeltreattype_model.joblib

How to run
----------
    python modeltreattype.py
    python modeltreattype.py --train-only
    python modeltreattype.py --label-only
    python modeltreattype.py --status
    python modeltreattype.py --smoke

Replace every CHANGE_ME path. This file is also imported by modeltrain.py.
"""
from __future__ import annotations

import faulthandler
import gc
import hashlib
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import joblib
import laspy
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError, cKDTree
from shapely import contains_xy
from shapely.geometry import MultiPoint, Point, Polygon
from sklearn.cluster import DBSCAN
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

# ---------------------------------------------------------------------------
# Default run set: Junction, Saddle, Beacon + optional Camp Navajo.
# ---------------------------------------------------------------------------
ENABLE_CAMP_NAVAJO = False  # this model is JSB + Rx only; Camp Navajo stays off
HOLDOUT_SEED = 80
TEST_FRAC = 0.20
VAL_FRAC = 0.10  # of all plots/units; TRAIN is the rest (~70%)
MIN_TEST_PLOTS = 4
MIN_VAL_PLOTS = 2
EARLY_STOPPING_ROUNDS = 40
FEW_UNITS_MAX = 8  # hold 2 if n_units <= this
MANY_UNITS_FOR_4 = 16  # hold 3 if 9-16; hold 4 if >16

# JSB unit id fields (inspected from the SHP attribute tables).
JSB_UNIT_FIELDS = {
    "junction": ("Unit",),  # 4 units: 1,2,3,4
    "saddle": ("Poly_Name",),  # 23 units: Unit 01 .. Unit 23
    "beacon": ("Treat_Type", "Unit__No"),  # name = Treat_Type + '_' + Unit__No
}

# JSB TEST units: NOT required to share borders (Rx model tests the prescription,
# not a spatial block). Fallback: random names, seed 80.
JSB_TEST_UNITS = {
    "junction": ("2", "3"),  # UEA + SAV; 4 units → hold 2
    "saddle": ("Unit 02", "Unit 05", "Unit 08", "Unit 14"),  # UEA, WUI, SAV, MSOR
    "beacon": ("SAV_1", "MSOR_3", "UEA_2", "IT_13"),  # mixed Rx, not a cluster
}

# VAL units ~10%, not TEST, not required to share borders.
JSB_VAL_UNITS = {
    "junction": ("1",),
    "saddle": ("Unit 18", "Unit 21"),  # SI + UEA
    "beacon": ("UEA_11", "SAV_8"),
}

# Camp Navajo: 70/10/20 of plot FILES (not adjacent units — plots have no shared
# SHP border). Runtime uses TEST_FRAC/VAL_FRAC on plots that have POST.
CAMP_NAVAJO_TEST_PLOTS = (
    "CN_1_2_out",
    "CN_2_1_out",
    "CN_3_1_out",
    "CN_4_2_out",
    "CN_4_3_out",
    "CN_4_4_out",
    "CN_5_1_out",
    "CN_6_1_out",
    "CN_9_4_out",
    "OE_9_2_out",
    "OE_9_7_out",
    "ONW_5_2_out",
    "ONW_9_5_out",
    "OS_6_5_out",
    "OW_9_10_out",
    "OW_9_6_out",
)
CN_PLOT_PREFIXES = ("CN_", "ONW_", "OS_", "OW_", "OE_")
CN_PRE_CRS = "EPSG:26912"  # NAD83 / UTM 12N m (PRE headers often have crs=None)

# Each site needs PRE_DIR (segmented CORE LAS/LAZ), POST_DIR (cropped post LAS/LAZ),
# and unit shapefiles. Replace CHANGE_ME. Keys (junction, saddle, ...) are examples.
SITES = [
    {
        "id": "junction",
        "enabled": True,
        "kind": "jsb",
        "PRE_DIR": Path(
            "CHANGE_ME"
        ),
        "POST_DIR": Path(
            "CHANGE_ME"
        ),
        "SHP_PRE": Path("CHANGE_ME"),
        "SHP_POST": Path("CHANGE_ME"),
    },
    {
        "id": "saddle",
        "enabled": True,
        "kind": "jsb",
        "PRE_DIR": Path(
            "CHANGE_ME"
        ),
        "POST_DIR": Path(
            "CHANGE_ME"
        ),
        "SHP_PRE": Path("CHANGE_ME"),
        "SHP_POST": Path("CHANGE_ME"),
    },
    {
        "id": "beacon",
        "enabled": True,
        "kind": "jsb",
        # CORE with global_tree_id (buffer_globalid\core). If this folder is
        # missing at run time, this site errors out with a message (not silent).
        "PRE_DIR": Path(
            "CHANGE_ME"
        ),
        "POST_DIR": Path(
            "CHANGE_ME"
        ),
        "SHP_PRE": Path("CHANGE_ME"),
        "SHP_POST": Path("CHANGE_ME"),
    },
]

OUT_DIR = Path(os.environ.get("MODEL_OUT_DIR", "CHANGE_ME"))  # joblib output folder
DATA_STORE = OUT_DIR / "modeltreattype_data.joblib"
MODEL_PATH = OUT_DIR / "modeltreattype_model.joblib"
TARGET_MACRO_F1 = 0.80
RX_TREAT_TYPES = ("SAV", "UEA", "MSOR", "MASOR", "GL", "WUI", "IT", "SI", "UNK")
RX_FEATURE_COLS = ["intensity", "bat"] + [f"rx_{t}" for t in RX_TREAT_TYPES]
LIDAR_CRS = "EPSG:6341"
TREE_ID_DIMS = (
    "global_tree_id",
    "TreeID",
    "treeID",
    "tree_id",
    "PredInstance",
    "treeid",
)
LAZ_COVERAGE_CELL_M = 2.0
LAZ_COVERAGE_IOU_MIN = 0.70
LAZ_COVERAGE_IOU_STRICT = 0.95
LAZ_COVERAGE_AREA_RATIO_LO = 0.95
LAZ_COVERAGE_AREA_RATIO_HI = 1.05
ELLIPSOID_Z_MIN_M = 200.0

BUNDLE_EPS_M = 5.0
BUNDLE_MIN_TREES = 3
LEAVE_NEIGHBOR_M = 12.0
CROWDED_DIST_M = 4.0
N_ANGLE_SECTORS = 8
ANGLE_RADIUS_M = 15.0
LOCAL_COMP_M = 20.0
HEGYI_EXTREME_PCT = 0.80

NOISE_ID = 0
MIN_TREE_POINTS = 30
CROWN_BUFFER_M = 1.0
H_SPLIT_FRAC = 0.50
UPPER_RESIDUAL_MAX = 0.20
POST_P95_FRAC_MAX = 0.50
POST_AGL_DROP_M = 8.0
CANOPY_WIN_M = 2.0
TREE_PT_MIN_M = 2.0
AGL_FLYER_MAX_M = 60.0
AGL_FLYER_MIN_M = -3.0
DTM_MIN_PTS = 8
OVERLAP_MIN_FRAC = 0.70
GRID_CELL_M = 1.0
Z_BIN_M = 0.5
LABEL_PROGRESS_EVERY = 500
BUILD_PROGRESS_EVERY = 500
OVERLAP_CHUNK = 2_000_000
FOOTPRINT_SAMPLE = 150_000
CROWN_HULL_MAX_PTS = 800
SMOKE_PRE_TILES = 2

# Prescription-agnostic selection cues: who is suppressed *here* (~20 m).
# Hegyi / n_taller / rel_ht / knn / n_r* are local percentile or z, not raw.
# Local PRE selection + unit Rx (Treat_Type one-hots + Intensity + BAT).
# Not in X: plot_id, ellipsoid Z, plot-wide rank/z.
TREE_FUNCTIONS = [
    "rel_ht_local",
    "rel_ht_to_max",
    "n_taller_neighbors",
    "dist_nearest",
    "hegyi",
    "bundle_edge",
    "bundle_interior",
    "knn_d1",
    "knn_d2",
    "knn_d3",
    "knn_d5",
    "mean_local_spacing",
    "n_neighbors",
    "n_r5",
    "n_r8",
    "n_r12",
    "sector_n_std",
    "sector_empty_frac",
    "sector_gap_max",
    "crown_area_rel",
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
LABELS = ["kept", "removed"]


def normalize_treat_type(v) -> str:
    if v is None:
        return "UNK"
    s = str(v).strip().upper()
    if s in ("", "NAN", "NONE", "NAT", "<NA>"):
        return "UNK"
    if s in RX_TREAT_TYPES:
        return s
    return "UNK"


def add_rx_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Intensity, BAT (numeric) + Treat_Type one-hots. Same value for every tree in a unit."""
    out = df.copy()
    if "treat_type" not in out.columns and "Treat_Type" in out.columns:
        out["treat_type"] = out["Treat_Type"]
    if "intensity" not in out.columns and "Intensity" in out.columns:
        out["intensity"] = pd.to_numeric(out["Intensity"], errors="coerce")
    if "bat" not in out.columns and "BAT" in out.columns:
        out["bat"] = pd.to_numeric(out["BAT"], errors="coerce")
    if "treat_type" not in out.columns:
        out["treat_type"] = "UNK"
    else:
        out["treat_type"] = [normalize_treat_type(v) for v in out["treat_type"].to_numpy()]
    out["intensity"] = pd.to_numeric(out["intensity"], errors="coerce") if "intensity" in out.columns else np.nan
    out["bat"] = pd.to_numeric(out["bat"], errors="coerce") if "bat" in out.columns else np.nan
    med = float(np.nanmedian(np.asarray(out["intensity"], dtype=np.float64)))
    if not np.isfinite(med):
        med = 40.0
    out["intensity"] = out["intensity"].fillna(med).astype(np.float64)
    med_b = float(np.nanmedian(np.asarray(out["bat"], dtype=np.float64)))
    if not np.isfinite(med_b):
        med_b = 60.0
    out["bat"] = out["bat"].fillna(med_b).astype(np.float64)
    for t in RX_TREAT_TYPES:
        out[f"rx_{t}"] = (out["treat_type"].astype(str) == t).astype(np.float64)
    print(
        f"  Rx on trees: intensity median={med:.1f} BAT median={med_b:.1f}  "
        + " ".join(f"{t}={int((out['treat_type']==t).sum())}" for t in RX_TREAT_TYPES if int((out['treat_type']==t).sum())),
        flush=True,
    )
    return out


def enabled_sites():
    return [s for s in SITES if s.get("enabled", True)]


def site_path_problems(site) -> list[str]:
    """Non-empty if PRE CORE / POST / SHP paths are missing. Never a silent skip."""
    pid = site.get("id", "?")
    problems = []
    pre = Path(site["PRE_DIR"])
    post = Path(site["POST_DIR"])
    shp_pre = Path(site["SHP_PRE"])
    shp_post = Path(site["SHP_POST"])
    if not os.path.isdir(pre):
        problems.append(f"PRE CORE dir missing for {pid}: {pre}")
    if not os.path.isdir(post):
        problems.append(f"POST dir missing for {pid}: {post}")
    if not shp_pre.is_file():
        problems.append(f"SHP_PRE missing for {pid}: {shp_pre}")
    if not shp_post.is_file():
        problems.append(f"SHP_POST missing for {pid}: {shp_post}")
    return problems


def counts_from_df(df: pd.DataFrame):
    y = df["label"].astype(str)
    n_keep = int((y == "kept").sum())
    n_rem = int((y == "removed").sum())
    return n_keep, n_rem, int(len(df))


def print_label_summary(rows):
    print("\n=== PER-SITE KEPT/REMOVED ===", flush=True)
    tot_k = tot_r = tot_n = 0
    n_err = 0
    for r in rows:
        pid = r["id"]
        if r.get("error"):
            n_err += 1
            print(f"  {pid}: ERROR {r['error']}", flush=True)
            continue
        k, rem, n = r["kept"], r["removed"], r["n"]
        tot_k += k
        tot_r += rem
        tot_n += n
        extra = ""
        if r.get("n_test") is not None:
            extra = f"  n_test={r['n_test']}"
        print(
            f"  {pid}: kept={k} removed={rem} total={n} "
            f"pct_removed={100.0 * rem / max(n, 1):.1f}%{extra}",
            flush=True,
        )
    print(
        f"  OVERALL labeled this run: kept={tot_k} removed={tot_r} total={tot_n} "
        f"pct_removed={100.0 * tot_r / max(tot_n, 1):.1f}%  errors={n_err}",
        flush=True,
    )


class LazCoverageMismatchError(ValueError):
    """PRE and POST LAZ 2D coverage do not match (alignment check, not tree labels)."""


def _is_unc(path: Path) -> bool:
    s = os.fspath(path)
    return s.startswith("\\\\") or s.startswith("//")


LAZ_COPY_BUF = 16 * 1024 * 1024
LAZ_COPY_ATTEMPTS = 6


def _unlink_quiet(path: Path):
    try:
        if path.is_file():
            path.unlink()
    except OSError:
        pass


def _copy_sig_ok(src: Path, dst: Path) -> bool:
    """Local file matches source size. Mtime is checked after copystat (5s UNC/FAT slop)."""
    if not dst.is_file():
        return False
    try:
        ss, ds = src.stat(), dst.stat()
    except OSError:
        return False
    if int(ds.st_size) != int(ss.st_size) or ds.st_size <= 0:
        return False
    if abs(float(ds.st_mtime) - float(ss.st_mtime)) > 5.0:
        print(
            f"      copy mtime slop size_ok={ds.st_size} "
            f"src_mtime={ss.st_mtime:.0f} dst_mtime={ds.st_mtime:.0f}",
            flush=True,
        )
    return True


def _copy_bytes_progress(src: Path, dst: Path, buf: int = LAZ_COPY_BUF):
    """shutil-style buffered copy with progress. Never deletes src."""
    total = os.path.getsize(src)
    copied = 0
    last_print = 0
    t0 = time.time()
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
        while True:
            block = fsrc.read(buf)
            if not block:
                break
            fdst.write(block)
            copied += len(block)
            if copied - last_print >= 64 * 1024 * 1024 or copied == total:
                dt = max(time.time() - t0, 1e-6)
                print(
                    f"      copy {copied / 1e6:.0f}/{total / 1e6:.0f} MB  "
                    f"{copied / dt / 1e6:.1f} MB/s",
                    flush=True,
                )
                last_print = copied
        fdst.flush()
        os.fsync(fdst.fileno())
    shutil.copystat(src, dst, follow_symlinks=True)


def _robocopy_one(src: Path, dst: Path):
    """Windows robocopy /J unbuffered copy of one file; timestamps copied."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dst.parent / f".rc_{os.getpid()}_{dst.stem}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        cmd = [
            "robocopy",
            str(src.parent),
            str(tmp_dir),
            src.name,
            "/J",
            "/COPY:DAT",
            "/R:2",
            "/W:2",
            "/NFL",
            "/NDL",
            "/NJH",
            "/NJS",
            "/NC",
            "/NS",
            "/NP",
            "/IS",
            "/IT",
        ]
        r = subprocess.run(cmd, check=False)
        if r.returncode >= 8:
            raise RuntimeError(f"robocopy exit {r.returncode}")
        copied = tmp_dir / src.name
        if not copied.is_file():
            raise RuntimeError("robocopy produced no file")
        print(
            f"      robocopy {copied.stat().st_size / 1e6:.0f} MB  exit={r.returncode}",
            flush=True,
        )
        _unlink_quiet(dst)
        copied.replace(dst)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _laz_cache_file(src: Path, cache: Path) -> Path:
    """Stable TEMP name so a later run can reuse the UNC copy."""
    h = hashlib.md5(os.fspath(src).encode("utf-8", "replace")).hexdigest()[:12]
    return cache / f"{src.stem}_{h}.laz"


def copy_laz_to_local(src: Path, local: Path, attempts: int = LAZ_COPY_ATTEMPTS):
    """Copy full LAZ to local disk. Retries copy only; verifies size+mtime vs source."""
    src = Path(src)
    local = Path(local)
    if local.exists() and _copy_sig_ok(src, local):
        print(f"    reuse local {src.name}", flush=True)
        return local
    last = None
    for i in range(1, attempts + 1):
        partial = local.with_name(local.name + ".partial")
        try:
            _unlink_quiet(partial)
            _unlink_quiet(local)
            print(f"    copy local {src.name} ({i}/{attempts})", flush=True)
            # UNC: robocopy first (SMB Invalid argument / WinError 53). Local: buffered bytes first.
            name_a, fn_a, fn_b = (
                ("robocopy", _robocopy_one, _copy_bytes_progress)
                if _is_unc(src)
                else ("bytes", _copy_bytes_progress, _robocopy_one)
            )
            try:
                fn_a(src, partial)
            except Exception as exc:
                print(f"      {name_a} failed: {type(exc).__name__}: {exc}", flush=True)
                _unlink_quiet(partial)
                fn_b(src, partial)
            if not _copy_sig_ok(src, partial):
                raise RuntimeError(
                    "copy size/mtime mismatch vs source "
                    f"(src={src.stat().st_size if src.exists() else 'missing'} "
                    f"dst={partial.stat().st_size if partial.exists() else 'missing'})"
                )
            partial.replace(local)
            if not _copy_sig_ok(src, local):
                raise RuntimeError("local LAZ failed size/mtime check after rename")
            return local
        except Exception as exc:
            last = exc
            print(
                f"    RETRY COPY {i}/{attempts} {src.name}: {type(exc).__name__}: {exc}",
                flush=True,
            )
            _unlink_quiet(partial)
            _unlink_quiet(local)
            time.sleep(min(20.0, 2.0 * i))
    raise last


def _tree_id_dim(names) -> str | None:
    lower = {str(n).lower(): n for n in names}
    for want in TREE_ID_DIMS:
        if want in names:
            return want
        if want.lower() in lower:
            return lower[want.lower()]
    return None


def _decode_laz_to_arrays(path: Path):
    """Chunked decode so one huge laspy.read cannot native-abort or RAM-spike."""
    with laspy.open(path) as reader:
        n = int(reader.header.point_count)
        names = set(reader.header.point_format.dimension_names)
        tid_dim = _tree_id_dim(names)
        has_tid = tid_dim is not None
        xyz = np.empty((n, 3), dtype=np.float32)
        tid = np.empty(n, dtype=np.int64) if has_tid else None
        off = 0
        chunk = 500_000
        for pts in reader.chunk_iterator(chunk):
            k = len(pts)
            sl = slice(off, off + k)
            xyz[sl, 0] = pts.x
            xyz[sl, 1] = pts.y
            xyz[sl, 2] = pts.z
            if has_tid:
                tid[sl] = np.asarray(pts[tid_dim], dtype=np.int64)
            off += k
            if off % (2_000_000) < chunk or off == n:
                print(f"      decode {off:,}/{n:,}", flush=True)
        if off != n:
            xyz = xyz[:off]
            if tid is not None:
                tid = tid[:off]
    if has_tid:
        print(f"      tree-id dim={tid_dim}", flush=True)
    return xyz, tid


def _worker_read_laz(src: Path, dest: Path):
    """Child: decode a local LAZ only. Never reads UNC; never deletes the LAZ."""
    faulthandler.enable(all_threads=True)
    src = Path(src)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        if _is_unc(src):
            raise RuntimeError(f"worker must not decode UNC: {src}")
        if not src.is_file():
            raise RuntimeError(f"local LAZ missing: {src}")
        print(f"    decode {src.name}", flush=True)
        xyz, tid = _decode_laz_to_arrays(src)
        has = np.int8(1 if tid is not None else 0)
        tid_out = tid if tid is not None else np.zeros(0, dtype=np.int64)
        np.savez(dest, xyz=xyz, tid=tid_out, has_tid=has)
        print(f"    worker saved {src.name} pts={len(xyz):,}", flush=True)
    except BaseException as exc:
        if isinstance(exc, SystemExit):
            raise
        traceback.print_exc()
        sys.exit(2)


def read_one_laz(path: Path, attempts: int = 8):
    """Copy LAZ local (retried), then decode in a child. Worker death triggers recopy."""
    last = None
    cache = Path(os.environ.get("TEMP", ".")) / "modeltrain_laz"
    cache.mkdir(parents=True, exist_ok=True)
    self_py = str(Path(__file__).resolve())
    local = _laz_cache_file(path, cache)
    for i in range(1, attempts + 1):
        dest = cache / f"{path.stem}_{os.getpid()}_{i}.npz"
        try:
            _unlink_quiet(dest)
            print(f"    worker {path.name} ({i}/{attempts})", flush=True)
            copy_laz_to_local(path, local)
            r = subprocess.run(
                [sys.executable, "-u", self_py, "--read-laz-worker", str(local), str(dest)],
                check=False,
            )
            if r.returncode != 0:
                raise RuntimeError(f"laz worker exit {r.returncode}")
            if not dest.exists():
                raise RuntimeError("laz worker produced no npz")
            with np.load(dest, allow_pickle=False) as data:
                xyz = np.array(data["xyz"], dtype=np.float32, copy=True)
                has_tid = bool(np.asarray(data["has_tid"]).reshape(-1)[0])
                tid = (
                    np.array(data["tid"], dtype=np.int64, copy=True) if has_tid else None
                )
            print(f"    ok {path.name} pts={len(xyz):,}", flush=True)
            return xyz, tid
        except Exception as exc:
            last = exc
            print(f"    RETRY DECODE {i}/{attempts} {path.name}: {type(exc).__name__}: {exc}", flush=True)
            _unlink_quiet(local)
            time.sleep(min(15.0, 2.0 * i))
        finally:
            _unlink_quiet(dest)
    raise last


def list_laz_files(folder: Path):
    folder = Path(folder)
    return sorted(list(folder.glob("*.laz")) + list(folder.glob("*.las")))


def merge_laz_files(files, keep_tree_id: bool):
    """Merge given LAZ/LAS paths, with UNC retries."""
    files = [Path(f) for f in files]
    if not files:
        raise FileNotFoundError("No LAZ/LAS files to merge")
    xyzs, tids = [], []
    n_ok = 0
    for f in files:
        print(f"  read {f.name}", flush=True)
        try:
            xyz, tid = read_one_laz(f)
        except Exception as exc:
            print(f"  SKIP {f.name} after retries: {type(exc).__name__}: {exc}", flush=True)
            continue
        n_ok += 1
        xyzs.append(xyz)
        if keep_tree_id:
            tids.append(tid if tid is not None else np.full(len(xyz), -1, np.int64))
        gc.collect()
    if not xyzs:
        raise RuntimeError("All LAZ reads failed")
    xyz = np.vstack(xyzs)
    tid = np.concatenate(tids) if keep_tree_id else None
    print(f"Merged {n_ok}/{len(files)} files -> {len(xyz):,} pts", flush=True)
    return xyz, tid


def merge_folder(folder: Path, keep_tree_id: bool):
    """Merge all LAZ/LAS in folder, with UNC retries."""
    files = list_laz_files(folder)
    if not files:
        raise FileNotFoundError(f"No LAZ/LAS in {folder}")
    print(f"  folder={folder}  n={len(files)}", flush=True)
    return merge_laz_files(files, keep_tree_id)


def laz_dir(folder: Path) -> Path:
    """Prefer a `merged` subfolder if it has LAZ; else the folder itself."""
    folder = Path(folder)
    merged = folder / "merged"
    if os.path.isdir(merged):
        files = list(merged.glob("*.laz")) + list(merged.glob("*.las"))
        if files:
            print(f"  using merged/  ({len(files)} LAZ)  {merged}", flush=True)
            return merged
    return folder


def laz_has_global_tree_id(path: Path) -> bool:
    try:
        with laspy.open(path) as r:
            names = set(r.header.point_format.dimension_names)
        return _tree_id_dim(names) is not None
    except Exception:
        return False


def dir_has_global_tree_id(folder: Path, n_check: int = 3) -> bool:
    files = list_laz_files(folder)
    if not files:
        return False
    return any(laz_has_global_tree_id(f) for f in files[:n_check])


def resolve_pre_core_dir(pre_dir: Path) -> Path:
    """Use CORE global_tree_id LAZ. If PRE_DIR is raw, find gridsegmented_globalid/core."""
    raw = Path(pre_dir)
    folder = laz_dir(raw)
    if dir_has_global_tree_id(folder):
        print(f"PRE CORE with global_tree_id: {folder}", flush=True)
        return folder
    print(
        f"PRE_DIR has no global_tree_id ({folder}); looking for CORE sibling...",
        flush=True,
    )
    bases = [raw, folder, raw.parent, folder.parent, folder.parent.parent]
    seen = set()
    candidates = []
    for b in bases:
        for c in (
            b / "gridsegmented_globalid" / "core",
            b / "buffer_globalid" / "core",
            b / "core",
        ):
            key = str(c)
            if key in seen:
                continue
            seen.add(key)
            candidates.append(c)
    for c in candidates:
        if not os.path.isdir(c):
            continue
        use = laz_dir(c)
        if dir_has_global_tree_id(use):
            print(f"  using CORE sibling {use}", flush=True)
            return use
    raise RuntimeError(
        f"No global_tree_id in {folder} and no sibling gridsegmented_globalid/core. "
        "Point PRE_DIR at CORE-segmented LAZ (not DBSCAN stems / PredInstance tiles)."
    )


def laz_xy_bounds(path: Path):
    with laspy.open(path) as r:
        h = r.header
        return float(h.x_min), float(h.y_min), float(h.x_max), float(h.y_max)


def aabb_overlap(a, b, pad=5.0) -> bool:
    return not (
        a[2] < b[0] - pad
        or a[0] > b[2] + pad
        or a[3] < b[1] - pad
        or a[1] > b[3] + pad
    )


def stage(name, t0=None):
    now = time.time()
    if t0 is None:
        print(f"\n=== {name} ===", flush=True)
        return now
    print(f"=== {name} done in {now - t0:.1f}s ===", flush=True)
    return now


def normalize_plot_id(plot_id) -> str:
    pid = str(plot_id).strip() if plot_id is not None else ""
    if not pid:
        raise ValueError('site id is required (e.g. "junction").')
    return pid


def cloud_footprint(xyz, sample=FOOTPRINT_SAMPLE):
    rng = np.random.default_rng(0)
    idx = rng.choice(len(xyz), size=min(sample, len(xyz)), replace=False)
    return MultiPoint([tuple(p) for p in xyz[idx, :2]]).convex_hull.buffer(0)


def points_in_poly_mask(xy, poly, chunk=OVERLAP_CHUNK):
    minx, miny, maxx, maxy = poly.bounds
    n = len(xy)
    out = np.zeros(n, dtype=bool)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        sl = xy[s:e]
        rough = (
            (sl[:, 0] >= minx) & (sl[:, 0] <= maxx)
            & (sl[:, 1] >= miny) & (sl[:, 1] <= maxy)
        )
        if not np.any(rough):
            continue
        i = np.flatnonzero(rough)
        out[s + i] = contains_xy(poly, sl[i, 0], sl[i, 1])
    return out


def _group_percentile(keys: np.ndarray, values: np.ndarray, q: float, min_pts: int = 1):
    """Per-key percentile of values. keys need not be sorted. Never uses max-z."""
    order = np.lexsort((values, keys))
    keys_s = keys[order]
    vals = values[order]
    del order
    uniq, starts, counts = np.unique(keys_s, return_index=True, return_counts=True)
    idx = starts + np.floor((q / 100.0) * np.maximum(counts - 1, 0)).astype(np.int64)
    pq = vals[idx]
    if min_pts > 1:
        pq = np.where(counts < int(min_pts), vals[starts], pq)
    return uniq, counts.astype(np.int32), pq.astype(np.float32)


class AglCanopyGrid:
    """Compact 1 m rasters: this-cloud p5 DTM, p95 AGL of tree points (never max, no z-hist).

    Query is a 2 m disk on global_tree_id stem XY. POST tree points = AGL in
    [TREE_PT_MIN_M, AGL_FLYER_MAX_M] after this cloud's own DTM.
    """

    def __init__(self, xyz: np.ndarray, cell=GRID_CELL_M, name="cloud"):
        self.cell = float(cell)
        self.name = str(name)
        self.n_pts = int(len(xyz))
        print(
            f"AglCanopyGrid[{self.name}] start: {self.n_pts:,} pts, 1 m p5 DTM + p95 AGL "
            f"(no histogram; tree pts AGL>={TREE_PT_MIN_M:.0f} m)...",
            flush=True,
        )
        x = np.asarray(xyz[:, 0], dtype=np.float64)
        y = np.asarray(xyz[:, 1], dtype=np.float64)
        z = np.asarray(xyz[:, 2], dtype=np.float32)
        self.origin = np.array([float(x.min()), float(y.min())], dtype=np.float64)
        ix = np.floor((x - self.origin[0]) / self.cell).astype(np.int32)
        iy = np.floor((y - self.origin[1]) / self.cell).astype(np.int32)
        del x, y
        nx = int(ix.max()) + 1
        ny = int(iy.max()) + 1
        if nx < 1 or ny < 1 or nx * ny > 25_000_000:
            raise RuntimeError(f"AglCanopyGrid[{self.name}] raster {nx}x{ny} is not usable")
        key = ix.astype(np.int64) * 1_000_000 + iy.astype(np.int64)
        uniq, _cnt, dtm = _group_percentile(key, z, 5.0, min_pts=DTM_MIN_PTS)
        inv = np.searchsorted(uniq, key)
        agl = z.astype(np.float32) - dtm[inv]
        del z, dtm, uniq, inv
        flyer = (agl > np.float32(AGL_FLYER_MAX_M)) | (agl < np.float32(AGL_FLYER_MIN_M))
        self.n_flyer = int(np.count_nonzero(flyer))
        self.flyer_frac = self.n_flyer / max(self.n_pts, 1)
        tree = (~flyer) & (agl >= np.float32(TREE_PT_MIN_M))
        del flyer
        n_tree_pts = int(np.count_nonzero(tree))
        n_map = np.zeros((nx, ny), dtype=np.int32)
        p95_map = np.zeros((nx, ny), dtype=np.float32)
        max_map = np.zeros((nx, ny), dtype=np.float32)
        n_tall = np.zeros((nx, ny), dtype=np.int32)
        if n_tree_pts:
            key_t = key[tree]
            agl_t = agl[tree]
            ix_t = ix[tree]
            iy_t = iy[tree]
            tall = agl_t >= np.float32(POST_AGL_DROP_M)
            np.add.at(n_map, (ix_t, iy_t), 1)
            np.add.at(n_tall, (ix_t[tall], iy_t[tall]), 1)
            u, _c, p95 = _group_percentile(key_t, agl_t, 95.0, min_pts=1)
            _, _, pmax = _group_percentile(key_t, agl_t, 100.0, min_pts=1)
            ux = (u // 1_000_000).astype(np.int32)
            uy = (u % 1_000_000).astype(np.int32)
            p95_map[ux, uy] = p95
            max_map[ux, uy] = pmax
            del key_t, agl_t, ix_t, iy_t, u, p95, pmax, ux, uy, tall
        del key, ix, iy, agl, tree
        self.n_map = n_map
        self.p95_map = p95_map
        self.max_map = max_map
        self.n_tall = n_tall
        self.nx = nx
        self.ny = ny
        print(
            f"AglCanopyGrid[{self.name}]: raster {nx}x{ny} @ {self.cell} m, "
            f"{self.n_pts:,} pts, tree_pts={n_tree_pts:,}, "
            f"flyers={self.n_flyer:,} ({100.0 * self.flyer_frac:.3f}%), "
            f"disk={CANOPY_WIN_M:.1f} m (DTM=p5/min, canopy=p95 AGL, never max-z)",
            flush=True,
        )

    def stats_disk(self, stem_xy: np.ndarray, radius: float, h_split: float):
        """Tree-point count, tall count, p95 AGL and max AGL in a stem-centered disk."""
        sx, sy = float(stem_xy[0]), float(stem_xy[1])
        r = float(radius)
        ix0 = int(np.floor((sx - r - self.origin[0]) / self.cell))
        ix1 = int(np.floor((sx + r - self.origin[0]) / self.cell))
        iy0 = int(np.floor((sy - r - self.origin[1]) / self.cell))
        iy1 = int(np.floor((sy + r - self.origin[1]) / self.cell))
        ix0 = max(ix0, 0)
        iy0 = max(iy0, 0)
        ix1 = min(ix1, self.nx - 1)
        iy1 = min(iy1, self.ny - 1)
        if ix1 < ix0 or iy1 < iy0:
            return 0, 0.0, 0.0, 0.0
        gx = np.arange(ix0, ix1 + 1, dtype=np.int32)
        gy = np.arange(iy0, iy1 + 1, dtype=np.int32)
        cxx = self.origin[0] + (gx.astype(np.float64) + 0.5) * self.cell
        cyy = self.origin[1] + (gy.astype(np.float64) + 0.5) * self.cell
        dx = cxx - sx
        dy = cyy - sy
        inside = (dx[:, None] ** 2 + dy[None, :] ** 2) <= (r * r)
        n_win = self.n_map[ix0 : ix1 + 1, iy0 : iy1 + 1]
        p_win = self.p95_map[ix0 : ix1 + 1, iy0 : iy1 + 1]
        m_win = self.max_map[ix0 : ix1 + 1, iy0 : iy1 + 1]
        t_win = self.n_tall[ix0 : ix1 + 1, iy0 : iy1 + 1]
        n = int(n_win[inside].sum())
        n_upper = int(t_win[inside].sum())
        pmax = float(m_win[inside].max()) if np.any(inside) else 0.0
        if n == 0:
            return 0, 0.0, 0.0, pmax
        w = n_win[inside].astype(np.float64)
        v = p_win[inside].astype(np.float64)
        ok = w > 0
        if not np.any(ok):
            return 0, float(n_upper), 0.0, pmax
        w = w[ok]
        v = v[ok]
        order = np.argsort(v, kind="mergesort")
        cdf = np.cumsum(w[order])
        t = 0.95 * float(n)
        j = int(np.searchsorted(cdf, t, side="left"))
        j = min(j, len(order) - 1)
        p95 = float(v[order[j]])
        if h_split > POST_AGL_DROP_M:
            n_upper = int(w[v >= float(h_split)].sum()) if np.any(v >= float(h_split)) else 0
        return n, float(n_upper), p95, pmax


def _crown_polygon(xy: np.ndarray, stem_xy: np.ndarray) -> Polygon:
    """Fast crown hull via SciPy ConvexHull (avoids Shapely MultiPoint of N pts)."""
    if len(xy) < 3:
        return Point(float(stem_xy[0]), float(stem_xy[1])).buffer(2.0)
    try:
        hull = ConvexHull(xy)
        poly = Polygon(xy[hull.vertices])
    except (QhullError, ValueError):
        poly = Point(float(stem_xy[0]), float(stem_xy[1])).buffer(2.0)
    if poly.is_empty or not poly.is_valid:
        poly = Point(float(stem_xy[0]), float(stem_xy[1])).buffer(2.0)
    return poly.buffer(CROWN_BUFFER_M)


def build_trees_from_global_ids(pre_xyz, pre_tid):
    """One PRE tree per CORE global_tree_id (not DBSCAN stems)."""
    if pre_tid is None:
        raise RuntimeError(
            "PRE LAZ has no global_tree_id. Use CORE mosaic "
            r"(...\gridsegmented_globalid\core), not DBSCAN stems."
        )
    valid = (pre_tid >= 0) & (pre_tid != NOISE_ID)
    if not np.any(valid):
        raise RuntimeError("No valid global_tree_id values in PRE")
    xyz = pre_xyz[valid]
    tid = pre_tid[valid]
    order = np.argsort(tid, kind="mergesort")
    xyz = xyz[order]
    tid = tid[order]
    cuts = np.flatnonzero(np.diff(tid)) + 1
    starts = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [len(tid)]))
    n_ids = len(starts)
    print(f"Building trees from {n_ids:,} global_tree_id groups...", flush=True)
    trees = []
    t0 = time.time()
    for i, (a, b) in enumerate(zip(starts.tolist(), ends.tolist()), 1):
        gid = int(tid[a])
        pts = xyz[a:b]
        if len(pts) < MIN_TREE_POINTS:
            continue
        xy_med = np.array(
            [float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))],
            dtype=np.float64,
        )
        z = pts[:, 2]
        z_stat = (
            z
            if len(z) <= 50_000
            else z[np.random.default_rng(gid).choice(len(z), 50_000, replace=False)]
        )
        h_p95 = float(np.percentile(z_stat, 95))
        h_max = float(z.max())
        zmin = float(z.min())
        h_split = zmin + H_SPLIT_FRAC * (h_p95 - zmin)
        upper_mask = z >= h_split
        upper_n = max(int(np.count_nonzero(upper_mask)), 1)
        use = pts[upper_mask]
        if len(use) < 10:
            use = pts
        if len(use) > CROWN_HULL_MAX_PTS:
            use = use[np.random.default_rng(gid).choice(len(use), CROWN_HULL_MAX_PTS, replace=False)]
        crown = _crown_polygon(np.asarray(use[:, :2], dtype=np.float64), xy_med)
        trees.append({
            "stem_id": gid,
            "global_tree_id": gid,
            "stem_xy": xy_med,
            "h_p95": h_p95,
            "h_max": h_max,
            "h_split": h_split,
            "upper_n": upper_n,
            "n": int(len(pts)),
            "crown": crown,
            "crown_area": float(crown.area),
        })
        if i % BUILD_PROGRESS_EVERY == 0 or i == n_ids:
            print(f"  build {i}/{n_ids} kept={len(trees)}", flush=True)
    print(f"Built {len(trees)} CORE trees in {time.time() - t0:.1f}s", flush=True)
    if not trees:
        raise RuntimeError("No CORE trees after min-point filter")
    return trees


def filter_trees_in_overlap(trees, overlap_poly):
    kept = []
    for tr in trees:
        a = tr["crown"].area
        if a > 0 and (tr["crown"].intersection(overlap_poly).area / a) >= OVERLAP_MIN_FRAC:
            kept.append(tr)
    print(f"Overlap filter: {len(kept)}/{len(trees)}", flush=True)
    return kept


def label_tree_agl(tree, pre_grid: AglCanopyGrid, post_grid: AglCanopyGrid):
    """REMOVED if POST AGL collapsed or inner-disk upper residual is gone.

    Canopy is p95 AGL in a CANOPY_WIN_M stem disk (never max-z). Either signal
    (height collapse OR inner-disk gap) is enough to mark removed.
    """
    stem = tree["stem_xy"]
    r = CANOPY_WIN_M
    n_pre, _, pre_agl, pre_max = pre_grid.stats_disk(stem, r, 0.0)
    h_split = H_SPLIT_FRAC * float(pre_agl)
    n_pre, pre_upper, pre_agl, pre_max = pre_grid.stats_disk(stem, r, h_split)
    n_post, post_upper, post_agl, _ = post_grid.stats_disk(stem, r, h_split)
    tree["h_p95"] = float(pre_agl)
    tree["h_max"] = float(pre_max)
    tree["h_split"] = float(h_split)
    tree["upper_n"] = int(pre_upper)
    tree["post_n"] = int(n_post)
    tree["post_n_upper"] = float(post_upper)
    tree["post_p95"] = float(post_agl)
    tree["pre_n_disk"] = int(n_pre)
    if n_pre == 0 and n_post == 0:
        return "removed"
    if n_pre == 0:
        return "kept"
    collapsed = (post_agl < POST_P95_FRAC_MAX * pre_agl) or (
        (pre_agl - post_agl) >= POST_AGL_DROP_M
    )
    if n_post == 0:
        collapsed = True
    gap = (pre_upper > 0) and (post_upper / float(pre_upper) < UPPER_RESIDUAL_MAX)
    if collapsed or gap:
        return "removed"
    return "kept"


def label_all(trees, pre_grid: AglCanopyGrid, post_grid: AglCanopyGrid):
    n = len(trees)
    print(
        f"Labeling {n} CORE trees via AGL p95 in {CANOPY_WIN_M:.1f} m stem disk "
        f"(PRE DTM and POST DTM separate, 1 m p5/min; never max-z). "
        f"Removed if POST AGL < {POST_P95_FRAC_MAX:.2f}*PRE AGL or drop>="
        f"{POST_AGL_DROP_M:.0f} m or inner-disk n_upper/pre_upper < "
        f"{UPPER_RESIDUAL_MAX:.2f} (or POST disk empty)...",
        flush=True,
    )
    t0 = time.time()
    for i, t in enumerate(trees, 1):
        t["label"] = label_tree_agl(t, pre_grid, post_grid)
        if i % LABEL_PROGRESS_EVERY == 0 or i == n:
            rate = i / max(time.time() - t0, 1e-6)
            eta = (n - i) / max(rate, 1e-6)
            print(f"  {i}/{n} ({100 * i / n:.1f}%) {rate:.0f}/s ETA {eta:.0f}s", flush=True)
    print(f"Labeling wall {time.time() - t0:.1f}s", flush=True)
    pre_a = np.array([t["h_p95"] for t in trees], dtype=np.float64)
    post_a = np.array([t["post_p95"] for t in trees], dtype=np.float64)
    n_rem = sum(t["label"] == "removed" for t in trees)
    n_keep = sum(t["label"] == "kept" for t in trees)
    print(
        f"AGL DIAGNOSTIC [{pre_grid.name}/{post_grid.name}]: "
        f"median PRE AGL p95={np.median(pre_a):.2f} m  "
        f"median POST AGL p95={np.median(post_a):.2f} m  "
        f"median drop={np.median(pre_a - post_a):.2f} m  "
        f"PRE flyers={100.0 * pre_grid.flyer_frac:.3f}%  "
        f"POST flyers={100.0 * post_grid.flyer_frac:.3f}%  "
        f"kept={n_keep} removed={n_rem} "
        f"pct_removed={100.0 * n_rem / max(n, 1):.1f}%",
        flush=True,
    )
    return trees


def print_rx_label_sanity(trees, shp_path: Path, plot_id: str):
    """Print removed fraction by treatment polygon. Not stored, not a feature."""
    if str(plot_id).strip().lower() != "junction":
        return
    try:
        import geopandas as gpd
        from shapely.geometry import Point as ShpPoint

        g = gpd.read_file(shp_path)
        if g.empty:
            return
        if g.crs is None:
            g = g.set_crs(LIDAR_CRS)
        elif str(g.crs) != LIDAR_CRS:
            g = g.to_crs(LIDAR_CRS)
        rx_col = None
        for c in g.columns:
            if c == "geometry":
                continue
            if str(c).lower() in {
                "rx",
                "treatment",
                "treat",
                "rx_type",
                "type",
                "unit_rx",
                "silv",
                "silvicult",
            } or "rx" in str(c).lower() or "treat" in str(c).lower():
                rx_col = c
                break
        if rx_col is None:
            for c in g.columns:
                if c != "geometry" and g[c].nunique() <= 20:
                    rx_col = c
                    break
        if rx_col is None:
            print(f"RX sanity: no treatment field in {shp_path.name}", flush=True)
            return
        pts = gpd.GeoDataFrame(
            {
                "label": [t["label"] for t in trees],
                "geometry": [ShpPoint(float(t["stem_xy"][0]), float(t["stem_xy"][1])) for t in trees],
            },
            crs=LIDAR_CRS,
        )
        hit = gpd.sjoin(pts, g[[rx_col, "geometry"]], how="left", predicate="within")
        tab = (
            hit.groupby([rx_col, "label"], dropna=False)
            .size()
            .unstack(fill_value=0)
        )
        print(f"RX sanity (not a feature) by {rx_col}:", flush=True)
        print(tab.to_string(), flush=True)
        if "removed" in tab.columns:
            tot = tab.sum(axis=1).replace(0, np.nan)
            pct = 100.0 * tab["removed"] / tot
            print("RX % removed:", flush=True)
            print(pct.round(1).to_string(), flush=True)
    except Exception as exc:
        print(f"RX sanity skipped: {type(exc).__name__}: {exc}", flush=True)


def add_neighbor_features(trees, radius=10.0):
    xy = np.array([t["stem_xy"] for t in trees], dtype=np.float64)
    hp = np.array([t["h_p95"] for t in trees], dtype=np.float64)
    kd = cKDTree(xy)
    for i, t in enumerate(trees):
        nbrs = [j for j in kd.query_ball_point(xy[i], radius) if j != i]
        t["n_neighbors"] = len(nbrs)
        if nbrs:
            d = np.linalg.norm(xy[nbrs] - xy[i], axis=1)
            t["dist_nearest"] = float(d.min())
            t["n_taller_neighbors"] = int(np.sum(hp[nbrs] > hp[i]))
        else:
            t["dist_nearest"] = float(radius)
            t["n_taller_neighbors"] = 0
    return trees


def load_unit_polygon(shp: Path):
    """Treatment-unit polygon for clipping trees. Not a PRE-shp vs POST-shp match."""
    import geopandas as gpd
    from shapely.ops import unary_union

    p = Path(shp)
    if not p.exists():
        raise FileNotFoundError(f"Shapefile missing: {p}")
    g = gpd.read_file(p)
    if g.empty:
        raise RuntimeError(f"Empty shapefile: {p}")
    if g.crs is None:
        g = g.set_crs(LIDAR_CRS)
    elif str(g.crs) != LIDAR_CRS:
        g = g.to_crs(LIDAR_CRS)
    poly = unary_union(g.geometry)
    if poly is None or poly.is_empty or float(poly.area) <= 0:
        raise RuntimeError(f"Shapefile has no area: {p}")
    return poly


def _fmt_unit_token(v) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    s = str(v).strip()
    if s.endswith(".0"):
        try:
            return str(int(float(s)))
        except ValueError:
            pass
    return s


def jsb_unit_name(row, site_id: str) -> str:
    """Stable unit name from SHP fields (Junction Unit, Saddle Poly_Name, Beacon Treat_Type+id)."""
    sid = str(site_id).strip().lower()
    if sid == "junction":
        return _fmt_unit_token(row.get("Unit"))
    if sid == "saddle":
        name = _fmt_unit_token(row.get("Poly_Name"))
        if name:
            return name
        cu = _fmt_unit_token(row.get("Cut_Unit"))
        return f"Unit {int(cu):02d}" if cu.isdigit() else cu
    if sid == "beacon":
        uid = _fmt_unit_token(row.get("Unit__No"))
        rx = _fmt_unit_token(row.get("Treat_Type"))
        if rx and uid:
            return f"{rx}_{uid}"
        return uid or rx
    fields = JSB_UNIT_FIELDS.get(sid, ())
    parts = [_fmt_unit_token(row.get(c)) for c in fields if c in row.index]
    return "_".join(p for p in parts if p)


def n_jsb_test_units(n_units: int) -> int:
    """Few units → 2 TEST; many/big → 3–4. Always leave ≥1 TRAIN unit."""
    n = int(n_units)
    if n <= 1:
        return 0
    if n <= FEW_UNITS_MAX:
        k = 2
    elif n <= MANY_UNITS_FOR_4:
        k = 3
    else:
        k = 4
    return int(min(k, n - 1))


def choose_holdout_names(names, n_test: int, seed: int = HOLDOUT_SEED) -> list[str]:
    """Random names (Camp Navajo plots only — those plots are not adjacent units)."""
    names = sorted({str(x) for x in names if str(x).strip()})
    k = min(int(n_test), max(len(names) - 1, 0))
    if k <= 0:
        return []
    rng = np.random.RandomState(int(seed))
    pick = rng.choice(np.array(names, dtype=object), size=k, replace=False)
    return sorted(str(x) for x in pick.tolist())


def _jsb_unit_adjacency(g):
    """unit_name -> neighbors that share a boundary (JSB SHP only)."""
    from shapely.ops import unary_union

    d = g[g["unit_name"].astype(str).str.len() > 0].copy()
    parts = []
    for uname, sub in d.groupby(d["unit_name"].astype(str)):
        geom = unary_union(list(sub.geometry))
        if geom is None or geom.is_empty:
            continue
        parts.append((str(uname), geom.buffer(0)))
    adj = {n: set() for n, _ in parts}
    for i, (ni, gi) in enumerate(parts):
        for nj, gj in parts[i + 1 :]:
            if gi.touches(gj) or gi.intersects(gj):
                adj[ni].add(nj)
                adj[nj].add(ni)
    return adj


def choose_connected_jsb_units(g, n_test: int, seed: int = HOLDOUT_SEED) -> list[str]:
    """Hold a connected cluster of n_test JSB units (shared borders)."""
    adj = _jsb_unit_adjacency(g)
    names = sorted(adj)
    k = min(int(n_test), max(len(names) - 1, 0))
    if k <= 0:
        return []
    rng = np.random.RandomState(int(seed))
    starts = list(names)
    rng.shuffle(starts)
    best = None
    for start in starts:
        cluster = [start]
        seen = {start}
        while len(cluster) < k:
            frontier = sorted({n for u in cluster for n in adj[u] if n not in seen})
            if not frontier:
                break
            nxt = frontier[0]
            cluster.append(nxt)
            seen.add(nxt)
        if len(cluster) == k:
            best = sorted(cluster)
            break
    if best:
        return best
    return choose_holdout_names(names, k, seed)


def load_jsb_unit_gdf(shp: Path, site_id: str):
    import geopandas as gpd

    g = gpd.read_file(Path(shp))
    if g.empty:
        raise RuntimeError(f"Empty shapefile: {shp}")
    if g.crs is None:
        g = g.set_crs(LIDAR_CRS)
    elif str(g.crs) != LIDAR_CRS:
        g = g.to_crs(LIDAR_CRS)
    g = g[g.geometry.notna()].copy()
    g["unit_name"] = [jsb_unit_name(r, site_id) for _, r in g.iterrows()]
    return g


def assign_jsb_split(df: pd.DataFrame, site_id: str, shp: Path) -> pd.DataFrame:
    """TEST = held-out unit polygons (need not be adjacent); VAL leftover; rest TRAIN."""
    import geopandas as gpd
    from shapely.geometry import Point as ShpPoint
    from shapely.ops import unary_union

    out = df.copy()
    g = load_jsb_unit_gdf(shp, site_id)
    units = [u for u in g["unit_name"].astype(str).tolist() if u]
    n_test = n_jsb_test_units(len(set(units)))
    unit_names = sorted(set(units))
    listed = [str(x) for x in JSB_TEST_UNITS.get(str(site_id).lower(), ()) if str(x) in set(units)]
    if listed:
        hold = listed
        extra = [u for u in choose_holdout_names(unit_names, n_test, HOLDOUT_SEED) if u not in hold]
        if len(hold) < n_test:
            hold = (hold + extra)[:n_test]
    else:
        hold = choose_holdout_names(unit_names, n_test, HOLDOUT_SEED)
    hold_set = set(hold)
    print(
        f"JSB HOLDOUT [{site_id}] TEST units={hold} (adjacency NOT required) "
        f"unit_field={JSB_UNIT_FIELDS.get(str(site_id).lower())} "
        f"n_units={len(set(units))} hold={n_test}",
        flush=True,
    )
    print(f"  all units: {sorted(set(units))}", flush=True)
    test_poly = unary_union(g.loc[g["unit_name"].astype(str).isin(hold_set), "geometry"])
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
        crs=LIDAR_CRS,
    )
    rx_keep = ["unit_name", "geometry"]
    for c in ("Treat_Type", "Intensity", "BAT"):
        if c in g.columns:
            rx_keep.append(c)
    hit = gpd.sjoin(pts, g[rx_keep], how="left", predicate="within")
    if hit.index.duplicated().any():
        hit = hit[~hit.index.duplicated(keep="first")]
    hit = hit.reindex(pts.index)
    out["unit_name"] = hit["unit_name"].astype(str).fillna("").to_numpy()
    if "Treat_Type" in hit.columns:
        out["treat_type"] = [normalize_treat_type(v) for v in hit["Treat_Type"].to_numpy()]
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
    print(
        f"  Treat_Type/Intensity/BAT from SHP onto trees: "
        + ", ".join(
            f"{t} n={int((np.asarray(out['treat_type'])==t).sum())}"
            for t in sorted(set(out["treat_type"]))
        ),
        flush=True,
    )
    xy = np.column_stack(
        [
            pd.to_numeric(out["stem_x"], errors="coerce").to_numpy(dtype=np.float64),
            pd.to_numeric(out["stem_y"], errors="coerce").to_numpy(dtype=np.float64),
        ]
    )
    in_test = np.zeros(len(out), dtype=bool)
    if test_poly is not None and not getattr(test_poly, "is_empty", True):
        in_test = points_in_poly_mask(xy, test_poly)
    val_listed = [
        str(x)
        for x in JSB_VAL_UNITS.get(str(site_id).lower(), ())
        if str(x) in set(units) and str(x) not in hold_set
    ]
    g_rest = g.loc[~g["unit_name"].astype(str).isin(hold_set)].copy()
    n_val_want = max(1, int(round(float(VAL_FRAC) * len(set(units)))))
    if val_listed:
        val_hold = val_listed[:n_val_want]
    elif len(g_rest) and g_rest["unit_name"].nunique() >= 2:
        n_rest_u = int(g_rest["unit_name"].nunique())
        n_val = max(1, int(round(float(VAL_FRAC) * len(set(units)))))
        n_val = min(n_val, max(1, n_rest_u - 1))
        rest_names = sorted(g_rest["unit_name"].astype(str).unique().tolist())
        val_hold = choose_holdout_names(rest_names, n_val, HOLDOUT_SEED + 1)
    else:
        val_hold = []
    val_set = set(val_hold)
    val_poly = unary_union(g.loc[g["unit_name"].astype(str).isin(val_set), "geometry"]) if val_set else None
    in_val = np.zeros(len(out), dtype=bool)
    if val_poly is not None and not getattr(val_poly, "is_empty", True):
        in_val = points_in_poly_mask(xy, val_poly) & ~in_test
    split = np.full(len(out), "train", dtype=object)
    split[in_val] = "val"
    split[in_test] = "test"
    out["split"] = split
    n_te = int(in_test.sum())
    n_va = int(in_val.sum())
    print(
        f"  VAL units={val_hold} (not TEST; adjacency not required)",
        flush=True,
    )
    print(
        f"  trees TEST={n_te} VAL={n_va} TRAIN={len(out) - n_te - n_va}  "
        f"(TEST polygons held out; VAL for stopping/cutoff only)",
        flush=True,
    )
    return out


def n_cn_test_plots(n_plots: int) -> int:
    n = int(n_plots)
    if n <= 1:
        return 0
    k = max(int(MIN_TEST_PLOTS), int(round(float(TEST_FRAC) * n)))
    return int(min(k, n - 1))


def choose_cn_test_plots(stems: list[str]) -> list[str]:
    stems = sorted({str(s) for s in stems})
    k = n_cn_test_plots(len(stems))
    listed = [s for s in CAMP_NAVAJO_TEST_PLOTS if s in set(stems)]
    if len(listed) >= k:
        return listed[:k]
    extra = [s for s in choose_holdout_names(stems, k, HOLDOUT_SEED) if s not in listed]
    return sorted(set(listed + extra))[:k]


def n_cn_val_plots(n_plots: int, n_test: int) -> int:
    n = int(n_plots)
    n_rest = n - int(n_test)
    if n_rest <= 1:
        return 0
    k = max(int(MIN_VAL_PLOTS), int(round(float(VAL_FRAC) * n)))
    return int(min(k, n_rest - 1))


def choose_cn_val_plots(stems: list[str], test_plots: list[str]) -> list[str]:
    """10% of all CN plot files for VAL (70/10/20). Not a connected-border rule."""
    rest = sorted({str(s) for s in stems if str(s) not in set(test_plots)})
    k = n_cn_val_plots(len(stems), len(test_plots))
    if k <= 0:
        return []
    return choose_holdout_names(rest, k, HOLDOUT_SEED + 1)


def _crs_equal(a, b) -> bool:
    if a is None or b is None:
        return a is b
    try:
        from pyproj import CRS

        return CRS.from_user_input(a) == CRS.from_user_input(b)
    except Exception:
        return str(a) == str(b)


def reproject_geom(geom, src_crs, dst_crs):
    if src_crs is None or dst_crs is None or _crs_equal(src_crs, dst_crs):
        return geom
    from pyproj import CRS, Transformer
    from shapely.ops import transform as shp_transform

    t = Transformer.from_crs(CRS.from_user_input(src_crs), CRS.from_user_input(dst_crs), always_xy=True)
    return shp_transform(lambda x, y, z=None: t.transform(x, y) if z is None else (*t.transform(x, y), z), geom)


def load_cn_boundary_pre_crs(shp: Path):
    """Camp Navajo Boundary in PRE EPSG:26912. No buffer. SHP is AZ Central ft."""
    import geopandas as gpd
    from pyproj import CRS
    from shapely.ops import unary_union

    g = gpd.read_file(Path(shp))
    if g.empty:
        raise RuntimeError(f"Empty Camp Navajo boundary: {shp}")
    shp_crs = g.crs
    poly = unary_union(g.geometry)
    if poly is None or poly.is_empty:
        raise RuntimeError(f"Camp Navajo boundary has no area: {shp}")
    pre_crs = CRS.from_epsg(26912)
    poly_pre = reproject_geom(poly, shp_crs, pre_crs)
    print(
        f"Camp Navajo SHP crs={shp_crs} -> PRE {CN_PRE_CRS}  "
        f"bounds={poly_pre.bounds}  (NO buffer)",
        flush=True,
    )
    return poly_pre, shp_crs, pre_crs


def transform_xyz_to_pre(xyz: np.ndarray, src_crs, pre_crs):
    """Reproject XY to PRE CRS. Scale Z if src linear unit is a foot."""
    from pyproj import CRS, Transformer

    out = np.array(xyz, dtype=np.float64, copy=True)
    if src_crs is None:
        xmin, ymin = float(out[:, 0].min()), float(out[:, 1].min())
        if 200_000.0 < xmin < 1_200_000.0 and 1_000_000.0 < ymin < 2_000_000.0:
            src_crs = CRS.from_user_input(
                'PROJCS["NAD83_2011_Arizona_Central_ft",'
                'GEOGCS["GCS_NAD_1983_2011",DATUM["D_NAD83_NATIONAL_SPATIAL_REFERENCE_SYSTEM_2011",'
                'SPHEROID["GRS_1980",6378137,298.257222101]],PRIMEM["Greenwich",0],'
                'UNIT["Degree",0.017453292519943295]],PROJECTION["Transverse_Mercator"],'
                'PARAMETER["scale_factor",0.9999],PARAMETER["central_meridian",-111.9166666666667],'
                'PARAMETER["latitude_of_origin",31],PARAMETER["false_easting",700000],'
                'PARAMETER["false_northing",0],UNIT["Foot (International)",0.3048]]'
            )
            print("  POST CRS missing; inferred AZ Central ft from bbox", flush=True)
        else:
            src_crs = pre_crs
    if not _crs_equal(src_crs, pre_crs):
        t = Transformer.from_crs(CRS.from_user_input(src_crs), CRS.from_user_input(pre_crs), always_xy=True)
        x2, y2 = t.transform(out[:, 0], out[:, 1])
        out[:, 0] = x2
        out[:, 1] = y2
        try:
            unit = CRS.from_user_input(src_crs).axis_info[0].unit_name.lower()
        except Exception:
            unit = ""
        if "foot" in unit or "ft" == unit:
            out[:, 2] *= 0.3048
            print("  scaled POST Z feet -> meters (*0.3048)", flush=True)
        print(f"  transformed XYZ {src_crs} -> {pre_crs}", flush=True)
    return out.astype(np.float32, copy=False)


def laz_header_crs(path: Path):
    try:
        with laspy.open(path) as r:
            return r.header.parse_crs()
    except Exception:
        return None


def is_cn_plot_laz(name: str) -> bool:
    u = name.upper()
    if not (u.endswith(".LAZ") or u.endswith(".LAS")):
        return False
    return u.startswith(tuple(p.upper() for p in CN_PLOT_PREFIXES))


def list_cn_pre_plots(pre_dir: Path) -> list[Path]:
    files = [p for p in list_laz_files(pre_dir) if is_cn_plot_laz(p.name)]
    return sorted(files, key=lambda p: p.name.lower())


def match_cn_post(pre_path: Path, post_dir: Path) -> Path | None:
    stem = pre_path.stem
    post_dir = Path(post_dir)
    for name in (f"{stem}_post.laz", f"{stem}_post.las", f"{stem}.laz", f"{stem}.las"):
        p = post_dir / name
        if p.is_file():
            return p
    return None


def _occupied_cell_keys(xy: np.ndarray, origin: np.ndarray, cell: float) -> np.ndarray:
    """Unique 2D occupancy keys at `cell` meters (chunked for large clouds)."""
    o0, o1 = float(origin[0]), float(origin[1])
    c = float(cell)
    parts = []
    n = len(xy)
    for s in range(0, n, OVERLAP_CHUNK):
        sl = xy[s : min(s + OVERLAP_CHUNK, n)]
        ix = np.floor((sl[:, 0] - o0) / c).astype(np.int64)
        iy = np.floor((sl[:, 1] - o1) / c).astype(np.int64)
        packed = (ix.astype(np.uint64) << np.uint64(32)) | iy.astype(np.uint64)
        parts.append(np.unique(packed))
    if not parts:
        return np.array([], dtype=np.uint64)
    if len(parts) == 1:
        return parts[0]
    return np.unique(np.concatenate(parts))


def _xy_in_cell_keys_mask(xy: np.ndarray, origin: np.ndarray, cell: float, keep_keys: np.ndarray) -> np.ndarray:
    """True where each xy lands in a keep-set occupancy cell (chunked)."""
    keep = np.asarray(keep_keys, dtype=np.uint64)
    n = len(xy)
    mask = np.zeros(n, dtype=bool)
    if n == 0 or len(keep) == 0:
        return mask
    o0, o1 = float(origin[0]), float(origin[1])
    c = float(cell)
    n_keep = int(len(keep))
    last = n_keep - 1
    for s in range(0, n, OVERLAP_CHUNK):
        e = min(s + OVERLAP_CHUNK, n)
        sl = xy[s:e]
        ix = np.floor((sl[:, 0] - o0) / c).astype(np.int64)
        iy = np.floor((sl[:, 1] - o1) / c).astype(np.int64)
        packed = (ix.astype(np.uint64) << np.uint64(32)) | iy.astype(np.uint64)
        idx = np.searchsorted(keep, packed)
        idx = np.minimum(idx, last)
        mask[s:e] = keep[idx] == packed
    return mask


def require_laz_coverage(
    pre_xyz: np.ndarray,
    post_xyz: np.ndarray,
    plot_id: str = "",
    pre_tid=None,
    strict_iou: bool = True,
):
    """PRE vs POST LAZ xy coverage (occupancy raster). Alignment check, not labels.

    Prints IoU/area_ratio. Always raises if the 2 m intersection is empty.
    Train (`strict_iou=True`) also raises when IoU < LAZ_COVERAGE_IOU_MIN
    (wrong plot). TEST callers must pass `strict_iou=False`: warn-and-clip both
    clouds to shared 2 m cells and never abort on partial overlap (e.g. Baker
    IoU=0.669). Truth and features then exist only where both clouds exist.
    """
    if pre_xyz is None or len(pre_xyz) == 0:
        raise LazCoverageMismatchError(f"PRE LAZ is empty{f' [{plot_id}]' if plot_id else ''}")
    if post_xyz is None or len(post_xyz) == 0:
        raise LazCoverageMismatchError(f"POST LAZ is empty{f' [{plot_id}]' if plot_id else ''}")
    cell = LAZ_COVERAGE_CELL_M
    origin = np.array(
        [
            min(float(pre_xyz[:, 0].min()), float(post_xyz[:, 0].min())),
            min(float(pre_xyz[:, 1].min()), float(post_xyz[:, 1].min())),
        ],
        dtype=np.float64,
    )
    pre_k = _occupied_cell_keys(pre_xyz[:, :2], origin, cell)
    post_k = _occupied_cell_keys(post_xyz[:, :2], origin, cell)
    n_pre, n_post = int(len(pre_k)), int(len(post_k))
    if n_pre == 0 or n_post == 0:
        raise LazCoverageMismatchError(
            f"PRE/POST occupancy is empty for {plot_id or 'plot'} "
            f"(PRE cells={n_pre}, POST cells={n_post}, cell={cell} m)."
        )
    inter_k = np.intersect1d(pre_k, post_k, assume_unique=True)
    inter = int(inter_k.size)
    union = n_pre + n_post - inter
    iou = inter / union if union > 0 else 0.0
    ratio = n_pre / n_post
    tag = f" [{plot_id}]" if plot_id else ""
    print(
        f"LAZ coverage{tag}  cell={cell:.1f} m  IoU={iou:.4f}  area_ratio={ratio:.4f}  "
        f"PRE_cells={n_pre} POST_cells={n_post} inter={inter}",
        flush=True,
    )
    if inter == 0:
        raise LazCoverageMismatchError(
            f"PRE and POST LAZ coverage do not match{tag} "
            f"(empty 2 m intersection; PRE_cells={n_pre} POST_cells={n_post})."
        )
    if strict_iou and iou < LAZ_COVERAGE_IOU_MIN:
        raise LazCoverageMismatchError(
            f"PRE and POST LAZ coverage do not match{tag} "
            f"(IoU={iou:.3f} need >={LAZ_COVERAGE_IOU_MIN}, empty_inter={inter == 0}; "
            f"wrong plot, not extra margin)."
        )
    if not strict_iou and iou < LAZ_COVERAGE_IOU_MIN:
        print(
            f"WARN LAZ coverage{tag}: IoU={iou:.4f} < {LAZ_COVERAGE_IOU_MIN} "
            f"(TEST clip-and-continue; 2 m truth only on {inter} shared cells).",
            flush=True,
        )
    ratio_ok = LAZ_COVERAGE_AREA_RATIO_LO <= ratio <= LAZ_COVERAGE_AREA_RATIO_HI
    need_clip = (inter < n_pre) or (inter < n_post)
    if iou < LAZ_COVERAGE_IOU_STRICT or not ratio_ok:
        print(
            f"WARN LAZ coverage{tag}: IoU={iou:.4f} area_ratio={ratio:.4f} "
            f"(strict IoU>={LAZ_COVERAGE_IOU_STRICT}, area_ratio "
            f"{LAZ_COVERAGE_AREA_RATIO_LO:.2f}-{LAZ_COVERAGE_AREA_RATIO_HI:.2f}). "
            f"Same-site extra footprint; clipping PRE/POST to {inter} shared "
            f"{cell:.0f} m cells (not skipping).",
            flush=True,
        )
    if need_clip:
        pre_m = _xy_in_cell_keys_mask(pre_xyz[:, :2], origin, cell, inter_k)
        post_m = _xy_in_cell_keys_mask(post_xyz[:, :2], origin, cell, inter_k)
        n_pre_pt, n_post_pt = int(len(pre_xyz)), int(len(post_xyz))
        pre_xyz = pre_xyz[pre_m]
        if pre_tid is not None:
            pre_tid = pre_tid[pre_m]
        post_xyz = post_xyz[post_m]
        del pre_m, post_m
        gc.collect()
        print(
            f"LAZ coverage clip{tag}: PRE {n_pre_pt:,} -> {len(pre_xyz):,}  "
            f"POST {n_post_pt:,} -> {len(post_xyz):,}",
            flush=True,
        )
        if len(pre_xyz) == 0 or len(post_xyz) == 0:
            raise LazCoverageMismatchError(
                f"PRE/POST empty after intersection clip{tag}"
            )
    return pre_xyz, pre_tid, post_xyz, iou, ratio


def _local_percentile_rank(xy_f, idx_f, values, radius: float, n: int) -> np.ndarray:
    """Empirical percentile of each tree's value among ~radius-m neighbors (incl. self).

    Midrank for ties. Isolated / non-finite trees stay 0.5. This is who is
    extreme *here*, not a plot-wide quota and not raw stand density.
    """
    pct = np.full(n, 0.5, dtype=np.float64)
    if len(xy_f) < 2:
        return pct
    kd = cKDTree(xy_f)
    balls = kd.query_ball_point(xy_f, r=float(radius))
    for j, neigh in enumerate(balls):
        gi = int(idx_f[j])
        local_idx = idx_f[np.asarray(neigh, dtype=np.int64)]
        lv = values[local_idx]
        vi = values[gi]
        ok = np.isfinite(lv)
        if (not np.isfinite(vi)) or int(ok.sum()) < 2:
            continue
        lv = lv[ok]
        nloc = float(len(lv))
        n_lt = float(np.sum(lv < vi))
        n_eq = float(np.sum(lv == vi))
        pct[gi] = (n_lt + 0.5 * n_eq) / nloc
    return pct


def add_pattern_functions(df: pd.DataFrame) -> pd.DataFrame:
    """PRE-only neighbor geometry with LOCAL competition ranks (~20 m).

    Raw Hegyi / neighbor counts copy stand density (Baker then looks 'all
    crowded'). TREE_FUNCTIONS store local percentile or z vs the 20 m
    neighborhood. Extra columns (hegyi_raw, tree_ht_m, fn_*) are diagnostics
    only — not in X unless listed in TREE_FUNCTIONS.
    """
    out = df.copy()
    n = len(out)
    xy = np.column_stack(
        [
            pd.to_numeric(out["stem_x"], errors="coerce").to_numpy(dtype=np.float64),
            pd.to_numeric(out["stem_y"], errors="coerce").to_numpy(dtype=np.float64),
        ]
    )
    ht = pd.to_numeric(out["h_p95"], errors="coerce").to_numpy(dtype=np.float64)
    # AGL p95 as-is. Do not subtract a plot-wide p5 (that copies harvest RATE).
    tree_ht = np.where(np.isfinite(ht), np.maximum(ht, 0.0), 0.0)
    out["tree_ht_m"] = tree_ht
    finite = np.isfinite(xy).all(axis=1)
    knn_d = np.full((n, 5), np.nan)
    n_r5 = np.zeros(n)
    n_r8 = np.zeros(n)
    n_r12 = np.zeros(n)
    n_r20 = np.zeros(n)
    bundle_n = np.ones(n)
    dist_c = np.full(n, np.nan)
    local_rank = np.ones(n)
    mean_sp = np.full(n, np.nan)
    hegyi_raw = np.zeros(n)
    rel_local = np.full(n, np.nan)
    rel_max = np.full(n, np.nan)
    crown_rel = np.full(n, np.nan)
    n_nbr = np.zeros(n)
    d_near = np.full(n, np.nan)
    n_taller_frac = np.full(n, np.nan)
    ca = (
        pd.to_numeric(out["crown_area"], errors="coerce").to_numpy(dtype=np.float64)
        if "crown_area" in out.columns
        else np.full(n, np.nan)
    )
    nsec = N_ANGLE_SECTORS
    sec_n = np.zeros((n, nsec))
    sec_dmin = np.full((n, nsec), np.nan)
    sec_htmax = np.full((n, nsec), np.nan)

    if int(finite.sum()) >= 8:
        xy_f = xy[finite]
        idx_f = np.flatnonzero(finite)
        kd = cKDTree(xy_f)
        k = min(9, len(xy_f))
        d_knn, _ = kd.query(xy_f, k=k)
        if d_knn.ndim == 1:
            d_knn = d_knn[:, None]
        take = min(5, d_knn.shape[1] - 1)
        knn_d[idx_f, :take] = d_knn[:, 1 : 1 + take]
        for arr, rad in ((n_r5, 5.0), (n_r8, 8.0), (n_r12, 12.0), (n_r20, 20.0)):
            counts = np.asarray(kd.query_ball_point(xy_f, r=rad, return_length=True), dtype=float)
            arr[idx_f] = np.maximum(counts - 1.0, 0.0)
        cl = DBSCAN(eps=BUNDLE_EPS_M, min_samples=BUNDLE_MIN_TREES).fit(xy_f)
        lab = cl.labels_.astype(np.int64)
        vc = pd.Series(lab).value_counts()
        bundle_n[idx_f] = np.array(
            [1 if int(a) < 0 else int(vc.get(int(a), 1)) for a in lab], dtype=float
        )
        for a in np.unique(lab):
            if int(a) < 0:
                continue
            m = lab == a
            ctr = xy_f[m].mean(axis=0)
            dist_c[idx_f[m]] = np.linalg.norm(xy_f[m] - ctr, axis=1)
        balls = kd.query_ball_point(xy_f, r=LEAVE_NEIGHBOR_M)
        for j, neigh in enumerate(balls):
            neigh = np.asarray(neigh, dtype=np.int64)
            if len(neigh) == 0:
                continue
            h = tree_ht[idx_f[neigh]]
            local_rank[idx_f[j]] = 1.0 + float(np.sum(h > tree_ht[idx_f[j]] + 1e-9))
            dloc = d_knn[j, 1:] if d_knn.shape[1] > 1 else np.array([np.nan])
            mean_sp[idx_f[j]] = float(np.nanmean(dloc[:3])) if len(dloc) else np.nan
        balls_c = kd.query_ball_point(xy_f, r=LOCAL_COMP_M)
        for j, neigh in enumerate(balls_c):
            gi = idx_f[j]
            neigh = np.asarray(neigh, dtype=np.int64)
            neigh = neigh[neigh != j]
            if len(neigh) == 0:
                continue
            dxy = xy_f[neigh] - xy_f[j]
            dist = np.maximum(np.linalg.norm(dxy, axis=1), 0.15)
            ang = (np.arctan2(dxy[:, 1], dxy[:, 0]) + 2.0 * np.pi) % (2.0 * np.pi)
            sid = np.minimum((ang * nsec / (2.0 * np.pi)).astype(np.int64), nsec - 1)
            htn = tree_ht[idx_f[neigh]]
            hi = tree_ht[gi]
            hloc = np.concatenate((np.array([hi], dtype=np.float64), htn))
            mu = float(np.mean(hloc))
            sd = float(np.std(hloc))
            # Local z / rank of height — not plot-wide, not raw Hegyi.
            rel_local[gi] = 0.0 if sd < 1e-6 else (hi - mu) / sd
            hmx = float(np.max(hloc))
            rel_max[gi] = hi / hmx if hmx > 1e-6 else np.nan
            hegyi_raw[gi] = float(np.sum((htn / max(hi, 0.5)) / dist))
            cai = float(ca[gi])
            can = ca[idx_f[neigh]]
            can = can[np.isfinite(can)]
            if np.isfinite(cai) and len(can):
                mca = float(np.mean(can))
                crown_rel[gi] = cai / mca if mca > 1e-6 else np.nan
            n_nbr[gi] = float(len(neigh))
            d_near[gi] = float(np.min(dist))
            n_taller_frac[gi] = float(np.mean(htn > hi + 1e-9))
            nloc = max(float(len(neigh)), 1.0)
            for s in range(nsec):
                m = sid == s
                if not np.any(m):
                    continue
                sec_n[gi, s] = float(m.sum()) / nloc
                sec_dmin[gi, s] = float(np.min(dist[m]))
                sec_htmax[gi, s] = float(np.max(htn[m]))

        hegyi = _local_percentile_rank(xy_f, idx_f, hegyi_raw, LOCAL_COMP_M, n)
        n_r5 = _local_percentile_rank(xy_f, idx_f, n_r5, LOCAL_COMP_M, n)
        n_r8 = _local_percentile_rank(xy_f, idx_f, n_r8, LOCAL_COMP_M, n)
        n_r12 = _local_percentile_rank(xy_f, idx_f, n_r12, LOCAL_COMP_M, n)
        n_nbr = _local_percentile_rank(xy_f, idx_f, n_nbr, LOCAL_COMP_M, n)
        d_near = _local_percentile_rank(xy_f, idx_f, d_near, LOCAL_COMP_M, n)
        mean_sp = _local_percentile_rank(xy_f, idx_f, mean_sp, LOCAL_COMP_M, n)
        knn_d_pct = np.full_like(knn_d, np.nan)
        for kcol in range(knn_d.shape[1]):
            knn_d_pct[:, kcol] = _local_percentile_rank(
                xy_f, idx_f, knn_d[:, kcol], LOCAL_COMP_M, n
            )
        knn_d = knn_d_pct
        n_r8_pct = n_r8
    else:
        hegyi = np.full(n, 0.5)
        n_r8_pct = np.full(n, 0.5)

    out["knn_d1"] = knn_d[:, 0]
    out["knn_d2"] = knn_d[:, 1]
    out["knn_d3"] = knn_d[:, 2]
    out["knn_d5"] = knn_d[:, 4]
    out["n_r5"] = n_r5
    out["n_r8"] = n_r8
    out["n_r12"] = n_r12
    out["n_r20"] = n_r20
    out["bundle_n"] = bundle_n
    out["dist_bundle_center"] = dist_c
    out["bundle_interior"] = ((n_r8_pct >= 0.70) & (bundle_n >= BUNDLE_MIN_TREES)).astype(float)
    out["bundle_edge"] = ((bundle_n >= BUNDLE_MIN_TREES) & (n_r8_pct <= 0.30)).astype(float)
    out["local_ht_rank"] = local_rank
    in_clump = (bundle_n >= BUNDLE_MIN_TREES) & (bundle_n <= 40.0)
    leave = (
        (n_r8_pct <= 0.30) | (out["bundle_edge"] >= 0.5) | (in_clump & (local_rank <= 2.0))
    ).astype(float)
    out["leave_around_bundle"] = leave
    out["mean_local_spacing"] = mean_sp
    out["fn_crowded"] = (knn_d[:, 0] <= 0.30).astype(float)
    out["fn_cut_bundle"] = ((out["bundle_interior"].to_numpy() >= 0.5) & (leave < 0.5)).astype(float)
    out["hegyi_raw"] = hegyi_raw
    out["hegyi"] = hegyi
    out["rel_ht_local"] = rel_local
    out["rel_ht_to_max"] = rel_max
    out["crown_area_rel"] = crown_rel
    out["n_neighbors"] = n_nbr
    out["dist_nearest"] = d_near
    out["n_taller_neighbors"] = n_taller_frac
    out["sector_n_std"] = np.nanstd(sec_n, axis=1)
    out["sector_empty_frac"] = np.mean(sec_n == 0.0, axis=1)
    out["sector_gap_max"] = np.nanmax(np.where(np.isfinite(sec_dmin), sec_dmin, 0.0), axis=1)
    for s in range(nsec):
        out[f"sec{s}_n"] = sec_n[:, s]
        out[f"sec{s}_dmin"] = sec_dmin[:, s]
        out[f"sec{s}_htmax"] = sec_htmax[:, s]
    return out


def apply_pre_agl_heights(trees, pre_xyz):
    """Set h_p95 / h_max to PRE stem-disk AGL (p95 and max of tree pts). No POST."""
    pre_grid = AglCanopyGrid(pre_xyz, name="PRE")
    r = CANOPY_WIN_M
    ell_p95 = np.array([float(tr["h_p95"]) for tr in trees], dtype=np.float64)
    ell_max = np.array([float(tr["h_max"]) for tr in trees], dtype=np.float64)
    agl_p95 = np.empty(len(trees), dtype=np.float64)
    agl_max = np.empty(len(trees), dtype=np.float64)
    for i, tr in enumerate(trees):
        stem = tr["stem_xy"]
        _, _, pre_agl, pre_max = pre_grid.stats_disk(stem, r, 0.0)
        h_split = H_SPLIT_FRAC * float(pre_agl)
        _, pre_upper, pre_agl, pre_max = pre_grid.stats_disk(stem, r, h_split)
        tr["h_p95"] = float(pre_agl)
        tr["h_max"] = float(pre_max)
        tr["h_split"] = float(h_split)
        tr["upper_n"] = int(pre_upper)
        agl_p95[i] = float(pre_agl)
        agl_max[i] = float(pre_max)
    print(
        f"PRE height units: ellipsoid h_p95 median={np.median(ell_p95):.1f} m "
        f"h_max median={np.median(ell_max):.1f} m -> AGL h_p95 median="
        f"{np.median(agl_p95):.2f} m (p5={np.percentile(agl_p95, 5):.2f} "
        f"p95={np.percentile(agl_p95, 95):.2f})  AGL h_max median="
        f"{np.median(agl_max):.2f} m (max={agl_max.max():.2f})",
        flush=True,
    )
    if np.median(ell_max) > ELLIPSOID_Z_MIN_M:
        print(
            "  using AGL h_p95 for neighbor-relative X (never ellipsoid ~2000 m Z).",
            flush=True,
        )
    return trees


def prepare_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute PRE neighbor-selection features in memory. Keep 2 m disk labels.

    plot_id is a group key only (never a column in X). Ellipsoid h_max and
    within-plot height rank/z-score are not features.
    """
    out = df.copy()
    if "h_p95" not in out.columns:
        raise KeyError("h_p95 missing; cannot build AGL neighbor features from store")
    hp = pd.to_numeric(out["h_p95"], errors="coerce")
    if float(np.nanmedian(hp.to_numpy(dtype=np.float64))) > ELLIPSOID_Z_MIN_M:
        raise RuntimeError(
            "h_p95 looks like ellipsoid Z (median>200 m). Rebuild AGL from PRE, "
            "do not train on ellipsoid height."
        )
    if "h_max" in out.columns:
        hm = pd.to_numeric(out["h_max"], errors="coerce")
        n_ell = int((hm > ELLIPSOID_Z_MIN_M).sum())
        if n_ell:
            print(
                f"  h_max ellipsoid on {n_ell}/{len(out)} rows "
                f"(median={float(np.nanmedian(hm)):.1f} m); NOT a feature. "
                f"h_p95 stays AGL (median={float(np.nanmedian(hp)):.2f} m).",
                flush=True,
            )
    drop_leaks = [c for c in ("h_p95_z", "h_p95_rank", "n_points_z", "n_points_rank") if c in out.columns]
    if drop_leaks:
        out = out.drop(columns=drop_leaks)
        print(f"  dropped plot-wide rank/z from X path: {drop_leaks}", flush=True)
    out = add_rx_feature_columns(out)
    if "plot_id" not in out.columns:
        out["plot_id"] = "_"
    parts = []
    for pid, g in out.groupby(out["plot_id"].astype(str), sort=False):
        print(f"  recompute neighbor-selection features in-memory plot={pid} n={len(g)}", flush=True)
        parts.append(add_pattern_functions(g))
    out = pd.concat(parts, ignore_index=True) if parts else out
    missing = [c for c in TREE_FUNCTIONS if c not in out.columns]
    if missing:
        raise KeyError(f"selection features missing after recompute: {missing}")
    print(
        "  X = local ~20 m selection (Hegyi/n_r/knn = local percentile; "
        "rel_ht = local z; n_taller = local taller-frac). "
        "X = local ~20 m selection PLUS unit Treat_Type, Intensity, and BAT. "
        "No plot_id, ellipsoid Z, plot-wide rank/z. "
        "Class weight is scale_pos_weight=n_kept/n_removed at fit.",
        flush=True,
    )
    return out


def nvidia_smi_line() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,utilization.gpu",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=20,
        )
        return " | ".join(ln.strip() for ln in out.splitlines() if ln.strip())
    except Exception as exc:
        return f"nvidia-smi failed: {exc}"


def xgb_booster_device(clf) -> str:
    try:
        import json

        cfg = json.loads(clf.get_booster().save_config())
        gp = cfg.get("learner", {}).get("generic_param", {})
        return str(gp.get("device") or gp.get("gpu_id") or gp.get("tree_method") or "unknown")
    except Exception as exc:
        return f"unreadable ({exc})"


def make_gpu_xgb_classifier():
    """XGBoost GPU classifier. Raises if CUDA is not actually used.

    binary:logistic predict_proba[:,1] = P(removed). Default 0.5 means
    P(removed)>=0.5 → class removed (reference only; LOSO max-F1 is the
    operating cut). Thin-from-below is encoded in X (local shorter/crowded
    vs ~20 m neighbors) and in scale_pos_weight (removed class not ignored).
    """
    try:
        import xgboost as xgb
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise RuntimeError(
            "xgboost is not installed. Install the CUDA wheel: py -3 -m pip install xgboost"
        ) from exc

    common = dict(
        n_estimators=400,
        max_depth=10,
        max_leaves=127,
        grow_policy="lossguide",
        learning_rate=0.06,
        min_child_weight=25,
        subsample=0.9,
        colsample_bytree=0.85,
        reg_lambda=0.1,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=0,
        n_jobs=1,
        verbosity=1,
    )
    attempts = (
        dict(tree_method="hist", device="cuda"),
        dict(tree_method="gpu_hist", device="cuda"),
        dict(tree_method="gpu_hist"),
    )
    last_err = None
    rng = np.random.default_rng(0)
    Xprobe = rng.normal(size=(64, 8)).astype(np.float32)
    yprobe = rng.integers(0, 2, size=64)
    for extra in attempts:
        params = {**common, **extra}
        print(
            f"GPU classifier try: xgboost={xgb.__version__} {extra}  nvidia-smi=[{nvidia_smi_line()}]",
            flush=True,
        )
        try:
            clf = XGBClassifier(**params)
            clf.fit(Xprobe, yprobe)
        except TypeError as exc:
            last_err = exc
            print(f"  param reject: {exc}", flush=True)
            continue
        except Exception as exc:
            last_err = exc
            print(f"  GPU fit failed: {exc}", flush=True)
            continue
        device = xgb_booster_device(clf)
        print(f"  booster device={device}  nvidia-smi after probe=[{nvidia_smi_line()}]", flush=True)
        if "cpu" in device.lower():
            last_err = RuntimeError(f"xgboost stayed on CPU (device={device})")
            print(f"  {last_err}", flush=True)
            continue
        print(f"Using GPU XGBoost {xgb.__version__} device={device} params={extra}", flush=True)
        return XGBClassifier(**params), f"xgboost {xgb.__version__} {extra} device={device}"
    raise RuntimeError(
        "XGBoost GPU path unavailable (sklearn HistGBM is CPU-only and will not be used). "
        f"Last error: {last_err}"
    )


class CutModel:
    def __init__(self):
        self.xgb = None
        self.device_desc_ = None
        self.medians_ = None
        self.threshold_ = 0.5  # P(removed)>=0.5 → removed; reference only
        self.loso_threshold_ = 0.5
        self.scale_pos_weight_ = 1.0
        self.n_kept_ = 0
        self.n_removed_ = 0
        self.feature_names = list(TREE_FUNCTIONS)
        self.classes_ = np.array(LABELS)

    def _fill(self, X):
        Xf = np.array(X, dtype=np.float64, copy=True)
        med = self.medians_
        for j in range(Xf.shape[1]):
            nan = ~np.isfinite(Xf[:, j])
            if nan.any():
                fill = 0.0 if med is None or not np.isfinite(med[j]) else float(med[j])
                Xf[nan, j] = fill
        return Xf

    def _p_removed(self, X):
        X = self._fill(X)
        proba = self.xgb.predict_proba(X)
        return proba[:, 1]

    def fit(self, X, y, eval_X=None, eval_y=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.medians_ = np.nanmedian(X, axis=0)
        self.medians_ = np.where(np.isfinite(self.medians_), self.medians_, 0.0)
        Xf = self._fill(X)
        y01 = (y == "removed").astype(np.int32)
        n_kept = int((y01 == 0).sum())
        n_removed = int((y01 == 1).sum())
        # XGBoost scale_pos_weight = n_neg/n_pos = n_kept/n_removed so the
        # removed (positive) class is not ignored. Not an 80% accuracy hack.
        spw = float(n_kept) / float(max(n_removed, 1))
        self.n_kept_ = n_kept
        self.n_removed_ = n_removed
        self.scale_pos_weight_ = spw
        self.xgb, self.device_desc_ = make_gpu_xgb_classifier()
        self.xgb.set_params(scale_pos_weight=spw)
        fit_kw = {}
        has_val = eval_X is not None and eval_y is not None and len(np.asarray(eval_y)) > 0
        if has_val:
            Xv = self._fill(np.asarray(eval_X, dtype=np.float64))
            yv = (np.asarray(eval_y) == "removed").astype(np.int32)
            fit_kw["eval_set"] = [(Xf, y01), (Xv, yv)]
            try:
                self.xgb.set_params(early_stopping_rounds=int(EARLY_STOPPING_ROUNDS))
            except Exception:
                pass
            print(
                f"  VAL n={len(yv)} for early stopping ({EARLY_STOPPING_ROUNDS} rounds) "
                f"and cutoff; TEST is not in eval_set",
                flush=True,
            )
        print(
            f"Fitting GPU classifier on n={len(y01)}  kept={n_kept} removed={n_removed}  "
            f"scale_pos_weight={spw:.6g} (=n_kept/n_removed)  {self.device_desc_}  "
            f"nvidia-smi=[{nvidia_smi_line()}]",
            flush=True,
        )
        try:
            self.xgb.fit(Xf, y01, **fit_kw)
        except TypeError:
            self.xgb.fit(Xf, y01)
        print(
            f"Fit done  booster_device={xgb_booster_device(self.xgb)}  "
            f"scale_pos_weight={spw:.6g}  nvidia-smi=[{nvidia_smi_line()}]",
            flush=True,
        )
        best = getattr(self.xgb, "best_iteration", None)
        if best is not None:
            print(f"  early stopping best_iteration={best}", flush=True)
        print(
            "  class weight=scale_pos_weight; cutoff from VAL (else TRAIN) max-F1; "
            "TEST unused for stopping or the cut",
            flush=True,
        )
        print_feature_importance(self, title="fit-fold feature importance")
        return self

    def predict(self, X):
        # threshold_ is LOSO max-F1 after train_from_store; 0.5 means P(removed)>=0.5.
        pr = self._p_removed(X)
        return np.where(pr >= self.threshold_, "removed", "kept").astype(object)


def print_feature_importance(model, title: str = "FEATURE IMPORTANCE (learned selection way)"):
    """Gain importances: which neighbor cues the booster used as the cut 'way'."""
    names = list(getattr(model, "feature_names", None) or TREE_FUNCTIONS)
    xgb = getattr(model, "xgb", None)
    if xgb is None:
        print(f"\n=== {title} ===\n  (no xgb booster)", flush=True)
        return []
    imp = np.asarray(xgb.feature_importances_, dtype=np.float64)
    if imp.size != len(names):
        names = [f"f{i}" for i in range(imp.size)] if imp.size else names
        names = names[: imp.size]
    order = np.argsort(-imp)
    print(f"\n=== {title} ===", flush=True)
    ranked = []
    for rank, j in enumerate(order, 1):
        name = names[j] if j < len(names) else f"f{j}"
        val = float(imp[j])
        ranked.append((name, val))
        print(f"  {rank:02d} {name:<22} {val:.6f}", flush=True)
    return ranked


def matrix_X(df: pd.DataFrame) -> np.ndarray:
    cols = []
    for c in TREE_FUNCTIONS:
        if c in df.columns:
            cols.append(pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64))
        else:
            cols.append(np.full(len(df), np.nan))
    return np.column_stack(cols)


def print_scores(y, pred, title: str):
    y, pred = np.asarray(y), np.asarray(pred)
    acc = float(accuracy_score(y, pred))
    f1m = float(f1_score(y, pred, labels=LABELS, average="macro", zero_division=0))
    print(f"\n=== {title} ===", flush=True)
    print(f"n={len(y)}  accuracy={acc:.4f}  macro_F1={f1m:.4f}", flush=True)
    print(classification_report(y, pred, labels=LABELS, zero_division=0), flush=True)
    print(confusion_matrix(y, pred, labels=LABELS), flush=True)
    return acc, f1m


def print_rx_slice_scores(df, y, pred, mask, title: str):
    """Per Treat_Type kept/removed — shows where the Rx-aware model is wrong."""
    y = np.asarray(y)
    pred = np.asarray(pred)
    mask = np.asarray(mask)
    print(f"\n=== {title} BY TREAT_TYPE ===", flush=True)
    if "treat_type" not in df.columns:
        print("  (no treat_type column)", flush=True)
        return
    tt = df["treat_type"].astype(str).to_numpy()
    inten = pd.to_numeric(df["intensity"], errors="coerce").to_numpy(dtype=np.float64) if "intensity" in df.columns else None
    bats = pd.to_numeric(df["bat"], errors="coerce").to_numpy(dtype=np.float64) if "bat" in df.columns else None
    n_mask = int(mask.sum())
    if pred.shape[0] == n_mask and y.shape[0] != n_mask:
        y = y[mask]
        tt = tt[mask]
        if inten is not None:
            inten = inten[mask]
        if bats is not None:
            bats = bats[mask]
        idx = np.ones(n_mask, dtype=bool)
    elif pred.shape[0] == y.shape[0] == tt.shape[0]:
        y = y[mask]
        pred = pred[mask]
        tt = tt[mask]
        if inten is not None:
            inten = inten[mask]
        if bats is not None:
            bats = bats[mask]
        idx = np.ones(n_mask, dtype=bool)
    else:
        print(
            f"  skip (length mismatch y={y.shape[0]} pred={pred.shape[0]} "
            f"mask_n={n_mask} rows={len(df)})",
            flush=True,
        )
        return
    for code in sorted(pd.unique(tt[idx]).tolist()):
        m = tt == code
        n = int(m.sum())
        if n == 0:
            continue
        n_rem = int((y[m] == "removed").sum())
        n_pr = int((pred[m] == "removed").sum())
        f1m = float(f1_score(y[m], pred[m], labels=LABELS, average="macro", zero_division=0))
        med_i = float(np.nanmedian(inten[m])) if inten is not None else float("nan")
        med_b = float(np.nanmedian(bats[m])) if bats is not None else float("nan")
        print(
            f"  {code}: n={n} labeled_removed={n_rem}/{n} ({100.0*n_rem/max(n,1):.1f}%)  "
            f"pred_removed={n_pr}/{n} ({100.0*n_pr/max(n,1):.1f}%)  "
            f"intensity~{med_i:.0f} BAT~{med_b:.0f}  macro_F1={f1m:.4f}",
            flush=True,
        )
        print(confusion_matrix(y[m], pred[m], labels=LABELS), flush=True)


def load_store() -> pd.DataFrame:
    if not DATA_STORE.exists():
        return pd.DataFrame()
    obj = joblib.load(DATA_STORE)
    return obj if isinstance(obj, pd.DataFrame) else pd.DataFrame(obj)


def save_store(df: pd.DataFrame):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(df, DATA_STORE)
    print(f"Wrote {DATA_STORE}  rows={len(df)}  plots={sorted(df['plot_id'].astype(str).unique())}", flush=True)


TRAIN_SITE_IDS = frozenset({"junction", "saddle", "beacon"})


def site_id_of_row(plot_id) -> str:
    s = str(plot_id).strip().lower()
    if s.startswith("campnavajo"):
        return "campnavajo"
    if ":" in s:
        return s.split(":", 1)[0]
    return s


def drop_non_train_plots(df: pd.DataFrame) -> pd.DataFrame:
    """Keep Junction/Saddle/Beacon only. Never Baker, never Camp Navajo."""
    if df is None or df.empty or "plot_id" not in df.columns:
        return df
    site = df["plot_id"].map(site_id_of_row)
    if "site_id" in df.columns:
        site = df["site_id"].astype(str).str.strip().str.lower().where(
            df["site_id"].astype(str).str.strip() != "", site
        )
    drop = ~site.isin(TRAIN_SITE_IDS) | site.eq("baker")
    n_drop = int(drop.sum())
    if n_drop:
        gone = sorted(site[drop].unique().tolist())
        print(f"Dropping {n_drop} rows site_ids={gone} (Baker never used)", flush=True)
        df = df.loc[~drop].copy()
    return df


def append_plot_rows(df_new: pd.DataFrame, plot_id: str):
    """Replace this plot_id if it already exists; otherwise append."""
    plot_id = normalize_plot_id(plot_id)
    if site_id_of_row(plot_id) == "baker" or plot_id.lower() == "baker":
        raise RuntimeError(f"Refusing to append plot_id={plot_id} (Baker never used)")
    df_new = df_new.copy()
    df_new["plot_id"] = plot_id
    old = load_store()
    if not old.empty:
        n_drop = int((old["plot_id"].astype(str) == plot_id).sum())
        if n_drop:
            print(f"Replacing {n_drop} existing rows for plot_id={plot_id}", flush=True)
            old = old[old["plot_id"].astype(str) != plot_id]
        store = pd.concat([old, df_new], ignore_index=True) if not old.empty else df_new
    else:
        store = df_new
    save_store(store)


def trees_to_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return add_pattern_functions(df)


def clip_pre_post_to_unit(pre_xyz, pre_tid, post_xyz, poly, plot_id: str):
    overlap = cloud_footprint(pre_xyz).intersection(cloud_footprint(post_xyz))
    overlap = overlap.intersection(poly)
    if overlap.is_empty:
        raise RuntimeError(f"No PRE/POST/SHP overlap for plot {plot_id}")
    print("Overlap m^2:", float(overlap.area), flush=True)
    pre_m = points_in_poly_mask(pre_xyz[:, :2], overlap)
    pre_xyz = pre_xyz[pre_m]
    pre_tid = pre_tid[pre_m] if pre_tid is not None else None
    post_m = points_in_poly_mask(post_xyz[:, :2], overlap)
    post_xyz = post_xyz[post_m]
    del pre_m, post_m
    gc.collect()
    print(f"PRE in unit: {len(pre_xyz):,}   POST in unit: {len(post_xyz):,}", flush=True)
    return pre_xyz, pre_tid, post_xyz, overlap


def labeled_trees_from_clouds(
    pre_xyz, pre_tid, post_xyz, overlap, plot_id: str, shp_pre: Path | None = None
):
    t = stage(f"CORE TREES [{plot_id}]")
    trees = build_trees_from_global_ids(pre_xyz, pre_tid)
    trees = filter_trees_in_overlap(trees, overlap)
    print(f"Trees in overlap: {len(trees)}", flush=True)
    stage(f"CORE TREES [{plot_id}]", t)

    t = stage(f"AGL GRIDS + LABEL [{plot_id}]")
    print(
        f"2 m ground-stem disk labels (stem=global_tree_id median XY, "
        f"buffer={CANOPY_WIN_M:.1f} m, POST tree pts AGL>={TREE_PT_MIN_M:.0f} m; "
        f"1 m p5 DTM, p95 AGL never max-z; "
        f"frac={POST_P95_FRAC_MAX}, drop>={POST_AGL_DROP_M} m, "
        f"tall residual<{UPPER_RESIDUAL_MAX})...",
        flush=True,
    )
    gc.collect()
    pre_grid = AglCanopyGrid(pre_xyz, name="PRE")
    del pre_xyz
    gc.collect()
    post_grid = AglCanopyGrid(post_xyz, name="POST")
    del post_xyz
    gc.collect()
    trees = label_all(trees, pre_grid, post_grid)
    del pre_grid, post_grid
    gc.collect()
    stage(f"AGL GRIDS + LABEL [{plot_id}]", t)

    n_rem = sum(tr["label"] == "removed" for tr in trees)
    n_keep = sum(tr["label"] == "kept" for tr in trees)
    n_gid = len({int(tr["global_tree_id"]) for tr in trees})
    print(
        f"COUNTS [{plot_id}] kept={n_keep} removed={n_rem} total={len(trees)} "
        f"unique_global_tree_id={n_gid}  pct_removed={100.0 * n_rem / max(len(trees), 1):.1f}%",
        flush=True,
    )
    if shp_pre is not None:
        print_rx_label_sanity(trees, shp_pre, plot_id)
    trees = add_neighbor_features(trees)
    rows = []
    for tr in trees:
        rows.append(
            {
                "plot_id": plot_id,
                "stem_id": int(tr["stem_id"]),
                "global_tree_id": int(tr["global_tree_id"]),
                "label": tr["label"],
                "stem_x": float(tr["stem_xy"][0]),
                "stem_y": float(tr["stem_xy"][1]),
                "h_p95": float(tr["h_p95"]),
                "h_max": float(tr["h_max"]),
                "n_points": int(tr["n"]),
                "crown_area": float(tr["crown_area"]),
                "n_neighbors": int(tr["n_neighbors"]),
                "dist_nearest": float(tr["dist_nearest"]),
                "n_taller_neighbors": int(tr["n_taller_neighbors"]),
                "h_split": float(tr.get("h_split", np.nan)),
                "upper_n": int(tr.get("upper_n", 0)),
                "post_n": int(tr.get("post_n", 0)),
                "post_n_upper": float(tr.get("post_n_upper", np.nan)),
                "post_p95": float(tr.get("post_p95", np.nan)),
                "site_id": plot_id,
                "split": "train",
                "unit_name": "",
            }
        )
    return trees_to_frame(rows)


def run_plot(pre_dir: Path, post_dir: Path, plot_id: str, shp_pre: Path, shp_post: Path) -> pd.DataFrame:
    plot_id = normalize_plot_id(plot_id)
    pre_dir = resolve_pre_core_dir(pre_dir)
    post_dir = laz_dir(post_dir)
    if not os.path.isdir(pre_dir):
        raise FileNotFoundError(f"PRE dir missing: {pre_dir}")
    if not os.path.isdir(post_dir):
        raise FileNotFoundError(f"POST dir missing: {post_dir}")
    print(f"\n######## PLOT {plot_id} ########", flush=True)
    print(f"  PRE={pre_dir}\n  POST={post_dir}", flush=True)
    print(
        "  identity=CORE global_tree_id; label=2 m ground-stem disk "
        f"(p95 AGL of tree pts, 1 m p5 DTM, never max-z; "
        f"removed if POST AGL < {POST_P95_FRAC_MAX:.2f}*PRE or drop>="
        f"{POST_AGL_DROP_M:.0f} m or inner residual < {UPPER_RESIDUAL_MAX:.2f})",
        flush=True,
    )
    poly = load_unit_polygon(shp_pre)

    t = stage(f"MERGE PRE [{plot_id}]")
    pre_xyz, pre_tid = merge_folder(pre_dir, True)
    if pre_tid is None or not np.any((pre_tid >= 0) & (pre_tid != NOISE_ID)):
        raise RuntimeError(f"Merged PRE has no global_tree_id: {pre_dir}")
    stage(f"MERGE PRE [{plot_id}]", t)
    t = stage(f"MERGE POST [{plot_id}]")
    post_xyz, _ = merge_folder(post_dir, False)
    stage(f"MERGE POST [{plot_id}]", t)

    t = stage(f"LAZ COVERAGE [{plot_id}]")
    pre_xyz, pre_tid, post_xyz, _, _ = require_laz_coverage(
        pre_xyz, post_xyz, plot_id, pre_tid=pre_tid
    )
    stage(f"LAZ COVERAGE [{plot_id}]", t)

    t = stage(f"SHP CLIP + OVERLAP [{plot_id}]")
    pre_xyz, pre_tid, post_xyz, overlap = clip_pre_post_to_unit(
        pre_xyz, pre_tid, post_xyz, poly, plot_id
    )
    stage(f"SHP + OVERLAP [{plot_id}]", t)
    df = labeled_trees_from_clouds(
        pre_xyz, pre_tid, post_xyz, overlap, plot_id, shp_pre
    )
    df = assign_jsb_split(df, plot_id, shp_pre)
    df["site_id"] = plot_id
    return df


def run_one_cn_plot(
    pre_path: Path, post_path: Path, boundary_pre, pre_crs, plot_stem: str
) -> pd.DataFrame:
    """One Camp Navajo PRE laz = one plot. Clip to boundary (no buffer). Skip if no POST."""
    plot_id = f"campnavajo:{plot_stem}"
    print(f"\n######## CAMP NAVAJO PLOT {plot_stem} ########", flush=True)
    print(f"  PRE={pre_path}\n  POST={post_path}", flush=True)
    pre_xyz, pre_tid = read_one_laz(pre_path)
    if pre_tid is None or not np.any((pre_tid >= 0) & (pre_tid != NOISE_ID)):
        raise RuntimeError(f"Camp Navajo PRE has no tree-id extra dim: {pre_path.name}")
    post_xyz, _ = read_one_laz(post_path)
    post_crs = laz_header_crs(post_path)
    post_xyz = transform_xyz_to_pre(post_xyz, post_crs, pre_crs)
    pre_xyz, pre_tid, post_xyz, overlap = clip_pre_post_to_unit(
        pre_xyz, pre_tid, post_xyz, boundary_pre, plot_id
    )
    df = labeled_trees_from_clouds(
        pre_xyz, pre_tid, post_xyz, overlap, plot_id, shp_pre=None
    )
    df["site_id"] = "campnavajo"
    df["unit_name"] = plot_stem
    df["split"] = "train"
    return df


def run_campnavajo_site(site) -> list[dict]:
    """Label each PRE plot file that has a matching POST. Hold out ~20% plots (min 4)."""
    pre_dir = Path(site["PRE_DIR"])
    post_dir = Path(site["POST_DIR"])
    shp = Path(site["SHP_PRE"])
    if not os.path.isdir(pre_dir):
        raise FileNotFoundError(f"Camp Navajo PRE dir missing: {pre_dir}")
    if not os.path.isdir(post_dir):
        raise FileNotFoundError(f"Camp Navajo POST dir missing: {post_dir}")
    if not shp.is_file():
        raise FileNotFoundError(f"Camp Navajo SHP missing: {shp}")
    from pyproj import CRS

    boundary_pre, _, pre_crs = load_cn_boundary_pre_crs(shp)
    pre_crs = pre_crs or CRS.from_epsg(26912)
    pres = list_cn_pre_plots(pre_dir)
    print(f"Camp Navajo PRE plot files: {len(pres)}", flush=True)
    labeled_stems = []
    summaries = []
    for pre_path in pres:
        stem = pre_path.stem
        post_path = match_cn_post(pre_path, post_dir)
        if post_path is None:
            print(f"  SKIP {stem}: no POST yet ({stem}_post.laz)", flush=True)
            continue
        try:
            df = run_one_cn_plot(pre_path, post_path, boundary_pre, pre_crs, stem)
            if df.empty:
                raise RuntimeError("No trees")
            labeled_stems.append(stem)
            summaries.append({"id": f"campnavajo:{stem}", "df": df})
        except Exception as exc:
            traceback.print_exc()
            msg = f"{type(exc).__name__}: {exc}"
            print(f"ERROR skip campnavajo:{stem}: {msg}", flush=True)
            summaries.append({"id": f"campnavajo:{stem}", "error": msg})
    ok_stems = [s["id"].split(":", 1)[-1] for s in summaries if "df" in s]
    hold = choose_cn_test_plots(ok_stems)
    hold_set = set(hold)
    val_plots = choose_cn_val_plots(ok_stems, hold)
    val_set = set(val_plots)
    print(
        f"Camp Navajo HOLDOUT 70/10/20 of plot files (NOT adjacent SHP units) "
        f"TRAIN={1.0 - TEST_FRAC - VAL_FRAC:.0%} VAL={VAL_FRAC:.0%} TEST={TEST_FRAC:.0%} "
        f"MIN_TEST_PLOTS={MIN_TEST_PLOTS} seed={HOLDOUT_SEED} labeled_plots={len(ok_stems)} "
        f"TEST plots={hold}",
        flush=True,
    )
    print(
        f"Camp Navajo VAL {VAL_FRAC:.0%} of all plots (not TEST) VAL plots={val_plots}",
        flush=True,
    )
    out_rows = []
    for s in summaries:
        if s.get("error"):
            out_rows.append({"id": s["id"], "error": s["error"]})
            continue
        df = s["df"]
        stem = s["id"].split(":", 1)[-1]
        df = df.copy()
        if stem in hold_set:
            df["split"] = "test"
        elif stem in val_set:
            df["split"] = "val"
        else:
            df["split"] = "train"
        df["site_id"] = "campnavajo"
        df["unit_name"] = stem
        append_plot_rows(df, s["id"])
        k, rem, n = counts_from_df(df)
        n_te = int((df["split"] == "test").sum())
        out_rows.append(
            {
                "id": s["id"],
                "kept": k,
                "removed": rem,
                "n": n,
                "n_test": n_te,
            }
        )
        gc.collect()
    return out_rows


def smoke_plot(pre_dir: Path, post_dir: Path, plot_id: str, shp_pre: Path, shp_post: Path):
    """1-2 PRE CORE tiles + overlapping POST files. No store write, no train."""
    plot_id = normalize_plot_id(plot_id)
    pre_dir = resolve_pre_core_dir(pre_dir)
    post_dir = laz_dir(post_dir)
    pre_files = list_laz_files(pre_dir)
    post_files = list_laz_files(post_dir)
    if not pre_files:
        raise FileNotFoundError(f"No PRE LAZ in {pre_dir}")
    if not post_files:
        raise FileNotFoundError(f"No POST LAZ in {post_dir}")
    take = pre_files[: min(SMOKE_PRE_TILES, len(pre_files))]
    print(f"\n######## SMOKE {plot_id} ({len(take)} PRE tiles, no train) ########", flush=True)
    for f in take:
        print(f"  PRE tile {f.name}", flush=True)
    poly = load_unit_polygon(shp_pre)

    pre_xyz, pre_tid = merge_laz_files(take, True)
    if pre_tid is None or not np.any((pre_tid >= 0) & (pre_tid != NOISE_ID)):
        raise RuntimeError("Smoke PRE tiles have no global_tree_id")
    n_gid = int(np.unique(pre_tid[(pre_tid >= 0) & (pre_tid != NOISE_ID)]).size)
    print(f"  smoke unique global_tree_id in PRE tiles (raw): {n_gid}", flush=True)

    pre_bb = (
        float(pre_xyz[:, 0].min()),
        float(pre_xyz[:, 1].min()),
        float(pre_xyz[:, 0].max()),
        float(pre_xyz[:, 1].max()),
    )
    post_take = []
    for f in post_files:
        try:
            bb = laz_xy_bounds(f)
        except Exception as exc:
            print(f"  skip POST bounds {f.name}: {exc}", flush=True)
            continue
        if aabb_overlap(pre_bb, bb, pad=10.0):
            post_take.append(f)
    if not post_take:
        post_take = post_files[: min(3, len(post_files))]
        print("  no POST AABB overlap; using first POST files", flush=True)
    print(f"  POST files overlapping PRE AABB: {len(post_take)}", flush=True)
    post_xyz, _ = merge_laz_files(post_take, False)
    pre_xyz, pre_tid, post_xyz, overlap = clip_pre_post_to_unit(
        pre_xyz, pre_tid, post_xyz, poly, plot_id
    )
    df = labeled_trees_from_clouds(
        pre_xyz, pre_tid, post_xyz, overlap, plot_id, shp_pre
    )
    if df.empty:
        raise RuntimeError("Smoke produced no trees")
    print("\nSMOKE label split:", flush=True)
    print(df.groupby("label").size().to_string(), flush=True)
    print(
        f"SMOKE n_trees={len(df)}  unique_gid={df['global_tree_id'].nunique()}  "
        f"(old stem-DBSCAN path was ~11k plot-wide; CORE IDs are per-tree objects)",
        flush=True,
    )
    print("Smoke finished. Did not write joblib or start a full train.", flush=True)
    return df


def choose_loso_threshold(pr: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float, float]:
    """Operating cut from pooled LOSO: max macro-F1 (Youden also scanned). Not 0.5 / not 80%."""
    y = np.asarray(y)
    pr = np.asarray(pr, dtype=np.float64)
    yb = y == "removed"
    best_t, best_f1, best_acc = 0.5, -1.0, -1.0
    youden_t, youden_j = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        pred = pr >= t
        pred_lbl = np.where(pred, "removed", "kept")
        acc = float(accuracy_score(y, pred_lbl))
        f1m = float(f1_score(y, pred_lbl, labels=LABELS, average="macro", zero_division=0))
        closer = abs(t - 0.5) < abs(best_t - 0.5) - 1e-15
        if f1m > best_f1 + 1e-12 or (abs(f1m - best_f1) <= 1e-12 and closer):
            best_t, best_f1, best_acc = float(t), f1m, acc
        tp = int(np.sum(pred & yb))
        fn = int(np.sum((~pred) & yb))
        tn = int(np.sum((~pred) & (~yb)))
        fp = int(np.sum(pred & (~yb)))
        tpr = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        j = tpr - fpr
        if j > youden_j + 1e-12 or (abs(j - youden_j) <= 1e-12 and abs(t - 0.5) < abs(youden_t - 0.5)):
            youden_t, youden_j = float(t), float(j)
    print(
        f"  LOSO threshold scan: max-macro-F1 t={best_t:.3f} F1={best_f1:.4f}  "
        f"Youden t={youden_t:.3f} J={youden_j:.4f} (operating=max-F1)",
        flush=True,
    )
    return best_t, best_acc, best_f1, youden_t, youden_j


def print_jsb_removed_rates(y, groups, pred=None, title="JSB PER-PLOT REMOVED RATES"):
    """Observed (and optional predicted) removed % by train plot. Expect labels ~32–45%."""
    y = np.asarray(y)
    groups = np.asarray(groups).astype(str)
    print(f"\n=== {title} ===", flush=True)
    for pid in sorted(pd.unique(groups).tolist()):
        m = groups == pid
        n = int(m.sum())
        n_rem = int((y[m] == "removed").sum())
        line = f"  {pid}: labeled removed={n_rem}/{n} ({100.0 * n_rem / max(n, 1):.1f}%)"
        if pred is not None:
            p = np.asarray(pred)[m]
            n_pr = int((p == "removed").sum())
            line += f"  pred removed={n_pr}/{n} ({100.0 * n_pr / max(n, 1):.1f}%)"
        print(line, flush=True)


def loso_eval(X, y, groups):
    """Train on all-but-one plot, test the held-out plot. Operating cut from OOF F1."""
    groups = np.asarray(groups).astype(str)
    y = np.asarray(y)
    plots = sorted(pd.unique(groups).tolist())
    oof_pr = np.full(len(y), np.nan, dtype=np.float64)
    print("\n=== LEAVE-ONE-PLOT-OUT (train two plots, test the third) ===", flush=True)
    print(f"  plots={plots}", flush=True)
    per = []
    if len(plots) < 2:
        print("  LOSO needs >=2 plots; skipped", flush=True)
        return 0.5, 0.0, per, oof_pr
    for held in plots:
        tr = groups != held
        te = groups == held
        print(f"\nLOSO hold-out={held}  train n={int(tr.sum())}  test n={int(te.sum())}", flush=True)
        m = CutModel()
        m.fit(X[tr], y[tr])
        pr = np.asarray(m._p_removed(X[te]), dtype=np.float64)
        oof_pr[te] = pr
        pred = np.where(pr >= 0.5, "removed", "kept")
        acc, f1m = print_scores(y[te], pred, f"LOSO test={held} @0.5 (reference only)")
        per.append({"held": held, "n": int(te.sum()), "acc_0.5": acc, "f1_0.5": f1m})
    ok = np.isfinite(oof_pr)
    print_scores(y[ok], np.where(oof_pr[ok] >= 0.5, "removed", "kept"), "LOSO pooled @0.5 (reference only)")
    t_loso, acc_t, f1_t, youden_t, youden_j = choose_loso_threshold(oof_pr[ok], y[ok])
    print_scores(
        y[ok],
        np.where(oof_pr[ok] >= t_loso, "removed", "kept"),
        f"LOSO pooled @t={t_loso:.3f} (max macro-F1 on OOF; Youden t={youden_t:.3f} J={youden_j:.4f})",
    )
    pred_t = np.where(oof_pr >= t_loso, "removed", "kept")
    print_jsb_removed_rates(y, groups, pred_t, title=f"JSB PER-PLOT REMOVED RATES (labels + LOSO-OOF @{t_loso:.3f})")
    for r in per:
        te = groups == r["held"]
        pred_h = np.where(oof_pr[te] >= t_loso, "removed", "kept")
        acc_h, f1_h = print_scores(y[te], pred_h, f"LOSO test={r['held']} @t={t_loso:.3f}")
        r["acc_t"] = acc_h
        r["f1_t"] = f1_h
        r["t"] = t_loso
        print(
            f"  hold {r['held']}: n={r['n']} acc@0.5={r['acc_0.5']:.4f} F1@0.5={r['f1_0.5']:.4f}  "
            f"acc@t={acc_h:.4f} F1@t={f1_h:.4f}",
            flush=True,
        )
    print(
        f"LOSO operating threshold t={t_loso:.3f}  pooled macro_F1={f1_t:.4f}  acc={acc_t:.4f}  "
        f"(Youden t={youden_t:.3f} J={youden_j:.4f}; 0.5 is not used for transfer)",
        flush=True,
    )
    return t_loso, f1_t, per, oof_pr


def train_from_store():
    df = drop_non_train_plots(load_store())
    if df.empty:
        raise RuntimeError(f"No training data in {DATA_STORE}")
    if "split" not in df.columns:
        raise RuntimeError("Store has no split column; re-run labeling with modeltreattype.py")
    split = df["split"].astype(str).str.strip().str.lower()
    if "site_id" not in df.columns:
        df = df.copy()
        df["site_id"] = df["plot_id"].map(site_id_of_row)
    print(
        f"Store rows={len(df)}  TRAIN={int((split=='train').sum())}  "
        f"VAL={int((split=='val').sum())}  TEST={int((split=='test').sum())}  "
        f"sites={sorted(df['site_id'].astype(str).unique())}",
        flush=True,
    )
    print(df.groupby(["site_id", "split", "label"]).size().unstack(fill_value=0), flush=True)
    if "h_p95" in df.columns:
        print("h_p95 (expect AGL ~15 m, not ellipsoid ~2000 m):", flush=True)
        print(df.groupby("site_id")["h_p95"].agg(["median", "mean", "min", "max"]), flush=True)
    df = prepare_feature_frame(df)
    print("Feature list (local selection + Treat_Type/Intensity):", flush=True)
    for i, c in enumerate(TREE_FUNCTIONS, 1):
        print(f"  {i:02d} {c}", flush=True)
    X = matrix_X(df)
    y = df["label"].to_numpy()
    split = df["split"].astype(str).str.strip().str.lower().to_numpy()
    tr = split == "train"
    va = split == "val"
    te = split == "test"
    if int(tr.sum()) == 0:
        raise RuntimeError("No TRAIN rows")
    if int(te.sum()) == 0:
        raise RuntimeError("No TEST rows (holdout empty)")
    print(
        f"\nFitting GPU XGBoost on TRAIN n={int(tr.sum())}  VAL n={int(va.sum())}  "
        f"honest TEST n={int(te.sum())}. JSB + Treat_Type/Intensity. No Camp Navajo, no Baker.",
        flush=True,
    )
    model = CutModel()
    if int(va.sum()) > 0:
        model.fit(X[tr], y[tr], eval_X=X[va], eval_y=y[va])
        t_cut, acc_v, f1_v, youden_t, youden_j = choose_loso_threshold(
            np.asarray(model._p_removed(X[va]), dtype=np.float64), y[va]
        )
        print(
            f"  cutoff from VAL max-macro-F1 t={t_cut:.3f} (Youden t={youden_t:.3f} J={youden_j:.4f}); "
            f"TEST unused for the cut",
            flush=True,
        )
        pred_va = np.where(model._p_removed(X[va]) >= t_cut, "removed", "kept")
        print_scores(y[va], pred_va, f"VAL @t={t_cut:.3f}")
        print_rx_slice_scores(df, y, pred_va, va, f"VAL @t={t_cut:.3f}")
    else:
        print("  no VAL rows; cutoff from TRAIN (weaker)", flush=True)
        model.fit(X[tr], y[tr])
        t_cut, acc_v, f1_v, youden_t, youden_j = choose_loso_threshold(
            np.asarray(model._p_removed(X[tr]), dtype=np.float64), y[tr]
        )
        print(
            f"  cutoff from TRAIN max-macro-F1 t={t_cut:.3f} (Youden t={youden_t:.3f} J={youden_j:.4f})",
            flush=True,
        )
    model.threshold_ = float(t_cut)
    model.loso_threshold_ = float(t_cut)
    print_feature_importance(model, title="TRAIN-FIT FEATURE IMPORTANCE")
    pred_tr = model.predict(X[tr])
    print_scores(y[tr], pred_tr, f"TRAIN @t={t_cut:.3f} (fit set, optimistic)")
    print_rx_slice_scores(df, y, pred_tr, tr, f"TRAIN @t={t_cut:.3f}")
    print_scores(y[te], np.where(model._p_removed(X[te]) >= 0.5, "removed", "kept"), "HONEST TEST @0.5 (reference)")
    pred_all = np.full(len(y), "kept", dtype=object)
    pred_all[te] = model.predict(X[te])
    acc_te, f1_te = print_scores(y[te], pred_all[te], f"HONEST TEST @t={t_cut:.3f} (held-out units)")
    print_rx_slice_scores(df, y, pred_all, te, f"HONEST TEST @t={t_cut:.3f}")
    if f1_te >= TARGET_MACRO_F1:
        print(f"TEST macro-F1 {f1_te:.4f} meets target {TARGET_MACRO_F1:.2f}", flush=True)
    else:
        print(
            f"TEST macro-F1 {f1_te:.4f} is below target {TARGET_MACRO_F1:.2f}. "
            f"Check BY TREAT_TYPE tables: savanna vs MSOR rate mix is the usual miss.",
            flush=True,
        )
    sites = df["site_id"].astype(str).to_numpy()
    print("\n=== PER-SITE TEST KEPT/REMOVED (labels + confusion) ===", flush=True)
    per = []
    for sid in sorted(pd.unique(sites[te]).tolist()):
        m = te & (sites == sid)
        n_k = int((y[m] == "kept").sum())
        n_r = int((y[m] == "removed").sum())
        print(f"\n  {sid} TEST labeled kept={n_k} removed={n_r} n={int(m.sum())}", flush=True)
        acc, f1m = print_scores(y[m], pred_all[m], f"TEST {sid} @t={t_cut:.3f}")
        per.append({"site": sid, "n": int(m.sum()), "kept": n_k, "removed": n_r, "acc": acc, "f1": f1m})
        if "unit_name" in df.columns:
            g = df.loc[m, ["unit_name", "label"]].copy()
            print(g.groupby(["unit_name", "label"]).size().unstack(fill_value=0), flush=True)
    joblib.dump(
        {
            "model": model,
            "feature_names": list(TREE_FUNCTIONS),
            "n_trees": int(len(df)),
            "n_train": int(tr.sum()),
            "n_val": int(va.sum()),
            "n_test": int(te.sum()),
            "plot_ids": sorted(df["plot_id"].astype(str).unique().tolist()),
            "site_ids": sorted(df["site_id"].astype(str).unique().tolist()),
            "threshold_0p5": 0.5,
            "operating_threshold": float(t_cut),
            "val_macro_f1_for_cut": float(f1_v),
            "holdout": {
                "seed": HOLDOUT_SEED,
                "jsb_test_units": {k: list(v) for k, v in JSB_TEST_UNITS.items()},
                "jsb_val_units": {k: list(v) for k, v in JSB_VAL_UNITS.items()},
                "campnavajo_test_plots": list(CAMP_NAVAJO_TEST_PLOTS),
                "test_frac": TEST_FRAC,
                "val_frac": VAL_FRAC,
                "min_test_plots": MIN_TEST_PLOTS,
            },
            "per_site_test": per,
            "scale_pos_weight": float(getattr(model, "scale_pos_weight_", np.nan)),
            "n_kept": int(getattr(model, "n_kept_", 0)),
            "n_removed": int(getattr(model, "n_removed_", 0)),
        },
        MODEL_PATH,
    )
    print(
        f"Saved {MODEL_PATH}  operating_t={t_cut:.3f} (VAL max-F1)  "
        f"scale_pos_weight={float(getattr(model, 'scale_pos_weight_', np.nan)):.6g}  "
        f"n_feat={len(TREE_FUNCTIONS)}  (did not write modeltrain_model.joblib)",
        flush=True,
    )


def cmd_status():
    print("SITES (JSB + Treat_Type/Intensity). Camp Navajo OFF. Never Baker.")
    print(f"  ENABLE_CAMP_NAVAJO={ENABLE_CAMP_NAVAJO}  HOLDOUT_SEED={HOLDOUT_SEED}")
    print(f"  split TRAIN/VAL/TEST = {1.0 - TEST_FRAC - VAL_FRAC:.0%}/{VAL_FRAC:.0%}/{TEST_FRAC:.0%}")
    print(f"  JSB_TEST_UNITS={ {k: list(v) for k, v in JSB_TEST_UNITS.items()} }")
    print(f"  JSB_VAL_UNITS={ {k: list(v) for k, v in JSB_VAL_UNITS.items()} }")
    print(f"  JSB_UNIT_FIELDS={JSB_UNIT_FIELDS}")
    print(f"  CAMP_NAVAJO TEST_FRAC={TEST_FRAC} VAL_FRAC={VAL_FRAC} MIN_TEST_PLOTS={MIN_TEST_PLOTS}")
    print(f"  CAMP_NAVAJO_TEST_PLOTS={list(CAMP_NAVAJO_TEST_PLOTS)}")
    for s in SITES:
        on = "ON" if s.get("enabled", True) else "OFF"
        print(f"  [{on}] {s['id']} kind={s.get('kind')}")
        print(f"    PRE ={s['PRE_DIR']}")
        print(f"    POST={s['POST_DIR']}")
        print(f"    SHP ={s['SHP_PRE']}")
        for p in site_path_problems(s):
            print(f"    ERROR {p}")
    print(
        "Identity: tree-id extra dim (global_tree_id / TreeID / PredInstance); "
        "labels: 2 m ground-stem disk "
        f"(p95 AGL of tree pts, separate PRE/POST 1 m p5 DTM; "
        f"removed if POST AGL < {POST_P95_FRAC_MAX:.2f}*PRE or drop>="
        f"{POST_AGL_DROP_M:.0f} m or inner residual < {UPPER_RESIDUAL_MAX:.2f})"
    )
    print("Classifier: XGBoost GPU; sklearn HistGBM not used")
    print("Holdout: JSB SHP units (not Baker). Camp Navajo = 70/10/20 of plot files.")
    print("Not in X: plot_id, Treat_Type, ellipsoid h_max, plot-wide rank/z (harvest RATE).")
    print(
        "Fit on TRAIN. Cutoff + early stop from VAL (10%). Honest TEST confusion. "
        "scale_pos_weight=n_kept/n_removed. No 80% accuracy hack."
    )
    print("Functions:", ", ".join(TREE_FUNCTIONS))
    df = load_store()
    print(f"Store: {DATA_STORE} exists={DATA_STORE.exists()} (not modeltrain_data.joblib)")
    if df.empty:
        print("  (empty)")
    else:
        print(f"  rows={len(df)}")
        cols = [c for c in ("site_id", "split", "label") if c in df.columns]
        if len(cols) >= 2:
            print(df.groupby(cols).size().unstack(fill_value=0))
        else:
            print(df.groupby(["plot_id", "label"]).size().unstack(fill_value=0))
    print(f"Model: {MODEL_PATH} exists={MODEL_PATH.exists()}")


def label_enabled_sites():
    """Process enabled sites one at a time. Same plot_id replaces rows."""
    summaries = []
    sites = enabled_sites()
    if not sites:
        raise RuntimeError("No enabled sites in SITES")
    print(
        "Sequential sites (one at a time; UNC cannot take parallel laspy copies): "
        + ", ".join(s["id"] for s in sites),
        flush=True,
    )
    for site in sites:
        plot_id = normalize_plot_id(site["id"])
        problems = site_path_problems(site)
        if problems:
            msg = "; ".join(problems)
            print(f"ERROR skip {plot_id}: {msg}", flush=True)
            summaries.append({"id": plot_id, "error": msg})
            continue
        try:
            if site.get("kind") == "campnavajo":
                summaries.extend(run_campnavajo_site(site))
                gc.collect()
                continue
            df = run_plot(
                site["PRE_DIR"],
                site["POST_DIR"],
                plot_id,
                site["SHP_PRE"],
                site["SHP_POST"],
            )
            if df.empty:
                raise RuntimeError(f"No trees for {plot_id}")
            append_plot_rows(df, plot_id)
            k, rem, n = counts_from_df(df)
            n_te = int((df["split"] == "test").sum()) if "split" in df.columns else 0
            summaries.append({"id": plot_id, "kept": k, "removed": rem, "n": n, "n_test": n_te})
            gc.collect()
        except Exception as exc:
            traceback.print_exc()
            msg = f"{type(exc).__name__}: {exc}"
            print(f"ERROR skip {plot_id}: {msg}", flush=True)
            summaries.append({"id": plot_id, "error": msg})
    print_label_summary(summaries)
    return summaries


def main():
    faulthandler.enable(all_threads=True)
    if len(sys.argv) >= 4 and sys.argv[1] == "--read-laz-worker":
        _worker_read_laz(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    if "--status" in flags:
        cmd_status()
        return
    if "--train-only" in flags:
        train_from_store()
        return
    if "--smoke" in flags:
        for site in enabled_sites():
            plot_id = normalize_plot_id(site["id"])
            problems = site_path_problems(site)
            if problems:
                print(f"ERROR skip smoke {plot_id}: {'; '.join(problems)}", flush=True)
                continue
            if site.get("kind") == "campnavajo":
                print(f"SMOKE skip {plot_id}: per-plot Camp Navajo (use a full run)", flush=True)
                continue
            smoke_plot(
                site["PRE_DIR"],
                site["POST_DIR"],
                plot_id,
                site["SHP_PRE"],
                site["SHP_POST"],
            )
        return
    if flags - {"--status", "--train-only", "--label-only", "--smoke"}:
        print("Unknown flags. Edit SITES in modeltreattype.py then: py -3 -u modeltreattype.py")
        print("Optional: --status | --train-only | --label-only | --smoke")
        sys.exit(1)

    wall0 = time.time()
    summaries = label_enabled_sites()
    n_ok = sum(1 for r in summaries if not r.get("error"))
    if "--label-only" not in flags:
        store = load_store()
        if n_ok == 0 and store.empty:
            raise RuntimeError("No sites labeled and store is empty; skipped GPU fit")
        print("\n=== GPU XGBoost fit on TRAIN rows; honest TEST (no Baker) ===", flush=True)
        train_from_store()
    else:
        print("label-only: store updated, skipped train", flush=True)
    print(f"\nTOTAL wall {time.time() - wall0:.1f}s", flush=True)
    cmd_status()


if __name__ == "__main__":
    main()
