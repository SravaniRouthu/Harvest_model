"""
modeltest.py — held-out TEST only (never train, never append to joblib).

Tree-level kept/removed scoring for one site: PRE CORE LAS/LAZ + POST LAS/LAZ
+ a **unit shapefile**. Designed for Baker-style testing with the **old**
cut-units polygons (`Baker_cutunits.shp`), not `Baker_cutunits_Rx.shp`.

Set your own LAS/LAZ/SHP/model paths in the CONFIG block. Defaults are
CHANGE_ME and will not run.

Pipeline (same as training helpers in modeltreattype):
  merge PRE CORE and POST → 2 m PRE∩POST occupancy clip (strict_iou=False)
  → clip to unit polygons → POST 2 m disk labels → predict kept/removed
  → overlap QC and confusion. Never writes the joblib store.

How to run (from this folder, after you replace CHANGE_ME):

    python modeltest.py --status
    python modeltest.py

Needs modeltreattype.py from the sibling modeltrain folder (added to
sys.path). Train the model first; this script only scores.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import joblib
import numpy as np

_HERE = Path(__file__).resolve().parent
_MODELTRAIN = _HERE.parent / "modeltrain"
if str(_MODELTRAIN) not in sys.path:
    sys.path.insert(0, str(_MODELTRAIN))

import modeltreattype as mt

# ---------------------------------------------------------------------------
# CHANGE THESE. PRE_DIR = CORE .laz with tree IDs (not buffered/).
# POST_DIR = post-harvest .laz (labels only).
# SHP = old unit polygons (e.g. Baker_cutunits.shp — not Baker_cutunits_Rx).
# ---------------------------------------------------------------------------
SITE_ID = "holdout"
PRE_DIR = Path(r"CHANGE_ME/path/to/pre_core_laz")
POST_DIR = Path(r"CHANGE_ME/path/to/post_cropped_laz")
SHP = Path(r"CHANGE_ME/path/to/units.shp")
MODEL_PATH = Path(r"CHANGE_ME/path/to/modeltreattype_model.joblib")
DATA_STORE = Path(r"CHANGE_ME/path/to/modeltreattype_data.joblib")


def _is_placeholder(p: Path) -> bool:
    return "CHANGE_ME" in str(p)


def require_configured(*paths: Path) -> None:
    bad = [str(p) for p in paths if _is_placeholder(p)]
    if bad:
        raise SystemExit(
            "Replace CHANGE_ME paths in modeltest.py before running:\n  "
            + "\n  ".join(bad)
        )


def _isdir(p: Path) -> bool:
    return (not _is_placeholder(p)) and os.path.isdir(p)


def _isfile(p: Path) -> bool:
    return (not _is_placeholder(p)) and p.is_file()


def load_cut_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing {MODEL_PATH}")
    # modeltreattype pickles CutModel as __main__.CutModel when run as a script.
    sys.modules["__main__"].CutModel = mt.CutModel
    obj = joblib.load(MODEL_PATH)
    if not isinstance(obj, dict) or "model" not in obj:
        raise RuntimeError(f"{MODEL_PATH} is not a model bundle (need key 'model')")
    model = obj["model"]
    plot_ids = [str(x) for x in obj.get("plot_ids") or []]
    feat = list(obj.get("feature_names") or mt.TREE_FUNCTIONS)
    return model, plot_ids, feat, obj


def load_train_store():
    if _is_placeholder(DATA_STORE) or not DATA_STORE.exists():
        return None
    obj = joblib.load(DATA_STORE)
    if isinstance(obj, dict) and "df" in obj:
        return obj["df"]
    return obj


def ensure_gpu_predict(model):
    xgb = getattr(model, "xgb", None)
    if xgb is None:
        print("WARN: CutModel has no .xgb; using model.predict as saved", flush=True)
        return
    try:
        xgb.set_params(device="cuda")
    except Exception as exc:
        print(f"WARN could not set device=cuda on booster: {exc}", flush=True)
    try:
        print(f"booster device={mt.xgb_booster_device(xgb)}", flush=True)
    except Exception as exc:
        print(f"WARN booster device unread: {exc}", flush=True)


def cmd_status():
    print("Held-out TEST predict (never fit, never append store)")
    print("  SHP = old unit polygons (not an Rx shapefile)")
    print(f"  SITE_ID={SITE_ID}")
    print(f"  PRE={PRE_DIR}  exists={_isdir(PRE_DIR)}")
    print(f"  POST={POST_DIR}  exists={_isdir(POST_DIR)}  (labels=answers only if True)")
    print(f"  SHP={SHP}  exists={_isfile(SHP)}")
    print(f"  MODEL={MODEL_PATH}  exists={_isfile(MODEL_PATH)}")
    print(f"  DATA_STORE={DATA_STORE}  exists={_isfile(DATA_STORE)}")
    df = load_train_store()
    if df is None:
        print("  store: (not set or missing)")
    elif getattr(df, "empty", True):
        print("  store: (empty)")
    else:
        print(f"  store rows={len(df)}")
        if "plot_id" in df.columns and "label" in df.columns:
            print(df.groupby(["plot_id", "label"]).size().unstack(fill_value=0))
    if _isfile(MODEL_PATH):
        _, plot_ids, feat, obj = load_cut_model()
        print(f"  plot_ids={plot_ids}  n_trees={obj.get('n_trees')}  n_feat={len(feat)}")
    print("Identity: CORE global_tree_id; X = local ~20 m percentile/z from PRE")
    print("Land: 2 m PRE∩POST occupancy (strict_iou=False). Confusion on that set only.")
    print("POST 2 m disk labels: answers only. Never append this site to joblib.")
    print("Operating threshold: LOSO/VAL max-F1. 0.5 = P(removed)>=0.5 → removed (reference).")
    print("Features:", ", ".join(mt.TREE_FUNCTIONS))


def print_overlap_qc(pre_xyz, post_xyz, poly, iou, ratio, n_gid_before, n_gid_after):
    pre_fp = mt.cloud_footprint(pre_xyz)
    post_fp = mt.cloud_footprint(post_xyz)
    shp_a = float(poly.area)
    pre_a = float(pre_fp.area)
    post_a = float(post_fp.area)
    pre_shp = float(pre_fp.intersection(poly).area)
    post_shp = float(post_fp.intersection(poly).area)
    pre_post = float(pre_fp.intersection(post_fp).area)
    print("\n=== OVERLAP QC (unit shapefile) ===", flush=True)
    print(f"  SHP area m^2={shp_a:.1f}", flush=True)
    print(f"  PRE footprint m^2={pre_a:.1f}  POST footprint m^2={post_a:.1f}", flush=True)
    print(f"  PRE∩SHP m^2={pre_shp:.1f}  POST∩SHP m^2={post_shp:.1f}", flush=True)
    print(f"  PRE∩POST hull m^2={pre_post:.1f}", flush=True)
    print(
        f"  2 m occupancy IoU={iou:.4f}  area_ratio={ratio:.4f}  "
        f"unique_gid before clip={n_gid_before:,} after={n_gid_after:,}",
        flush=True,
    )


def print_feature_shift(df):
    store = load_train_store()
    cols = list(mt.TREE_FUNCTIONS)
    print("\nFeature means holdout vs train store:", flush=True)
    print(
        f"  {'col':<22} {'test_med':>10} {'test_mean':>11} "
        f"{'train_med':>10} {'train_mean':>11}",
        flush=True,
    )
    extra = [c for c in ("hegyi_raw", "hegyi") if c in df.columns]
    show = list(dict.fromkeys(extra + cols))
    for c in show:
        if c not in df.columns:
            continue
        b = np.asarray(df[c], dtype=np.float64)
        line = f"  {c:<22} {np.nanmedian(b):10.2f} {np.nanmean(b):11.2f}"
        store_c = None
        if store is not None and not getattr(store, "empty", True) and c in store.columns:
            store_c = np.asarray(store[c], dtype=np.float64)
        if store_c is None:
            print(line + "   (no train col)", flush=True)
            continue
        print(
            line + f" {np.nanmedian(store_c):10.2f} {np.nanmean(store_c):11.2f}",
            flush=True,
        )


def print_p_removed_stats(pr, t_05, t_loso):
    pr = np.asarray(pr, dtype=np.float64)
    qs = np.array([0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100], dtype=np.float64)
    pct = np.nanpercentile(pr, qs)
    print("\nP(removed) stats:", flush=True)
    print(
        f"  n={len(pr)}  min={np.nanmin(pr):.6g}  max={np.nanmax(pr):.6g}  "
        f"mean={np.nanmean(pr):.6g}  median={np.nanmedian(pr):.6g}  "
        f"t_0.5={t_05:.3f}  t_loso={t_loso:.3f}",
        flush=True,
    )
    bits = "  ".join(f"p{int(q)}={v:.6g}" for q, v in zip(qs, pct))
    print(f"  percentiles: {bits}", flush=True)
    seen = set()
    for t in (0.10, 0.25, 0.50, t_05, t_loso, 0.75):
        t = float(t)
        key = round(t, 5)
        if key in seen:
            continue
        seen.add(key)
        n_ge = int(np.sum(pr >= t))
        print(
            f"  n P(removed)>={t:.3f}: {n_ge} ({100.0 * n_ge / max(len(pr), 1):.2f}%)",
            flush=True,
        )
    if not np.isfinite(pr).any() or float(np.nanmax(pr)) <= 0.0:
        print(
            "  WARN: max P(removed) is 0; GPU/CPU DMatrix mismatch may have zeroed probs.",
            flush=True,
        )


def print_kept_removed(pr, thr, tag):
    pr = np.asarray(pr, dtype=np.float64)
    pred = np.where(pr >= float(thr), "removed", "kept")
    n = len(pr)
    n_keep = int((pred == "kept").sum())
    n_rem = int((pred == "removed").sum())
    print(
        f"PREDICT {tag} n_trees={n}  predicted kept={n_keep} removed={n_rem}  "
        f"pct_removed={100.0 * n_rem / max(n, 1):.1f}%  (threshold={float(thr):.3f})",
        flush=True,
    )
    return n_keep, n_rem


def _n_valid_gids(pre_tid) -> int:
    if pre_tid is None:
        return 0
    tid = np.asarray(pre_tid)
    ok = (tid >= 0) & (tid != mt.NOISE_ID)
    if not np.any(ok):
        return 0
    return int(np.unique(tid[ok]).size)


def attach_unit_fields(df, shp: Path, plot_id: str):
    """Join unit polygons onto stems. Rx fields become UNK if the SHP has none."""
    if df is None or df.empty:
        return df
    try:
        out = mt.assign_jsb_split(df, plot_id, shp)
        n_u = 0
        if "unit_name" in out.columns:
            n_u = int(out["unit_name"].astype(str).replace("nan", "").ne("").sum())
        print(f"  unit join from SHP: stems_with_unit={n_u}/{len(out)}", flush=True)
        return out
    except Exception as exc:
        print(
            f"  WARN could not join unit fields ({type(exc).__name__}: {exc}); "
            f"clip used unary union only; Treat_Type=UNK",
            flush=True,
        )
        out = df.copy()
        if "treat_type" not in out.columns:
            out["treat_type"] = "UNK"
        return out


def pre_only_frame(pre_dir: Path, shp: Path, plot_id: str):
    """PRE∩SHP trees when POST is missing (predict-only; no confusion)."""
    pre_dir = mt.resolve_pre_core_dir(pre_dir)
    poly = mt.load_unit_polygon(shp)
    t = mt.stage(f"MERGE PRE [{plot_id}]")
    pre_xyz, pre_tid = mt.merge_folder(pre_dir, True)
    mt.stage(f"MERGE PRE [{plot_id}]", t)
    if pre_tid is None or not np.any((pre_tid >= 0) & (pre_tid != mt.NOISE_ID)):
        raise RuntimeError(f"Merged PRE has no global_tree_id: {pre_dir}")
    overlap = mt.cloud_footprint(pre_xyz).intersection(poly)
    if overlap.is_empty:
        raise RuntimeError(f"No PRE/SHP overlap for plot {plot_id}")
    print("PRE∩SHP m^2:", float(overlap.area), flush=True)
    pre_m = mt.points_in_poly_mask(pre_xyz[:, :2], overlap)
    pre_xyz = pre_xyz[pre_m]
    pre_tid = pre_tid[pre_m]
    print(f"PRE in unit: {len(pre_xyz):,}", flush=True)
    trees = mt.build_trees_from_global_ids(pre_xyz, pre_tid)
    n_before = len(trees)
    trees = mt.filter_trees_in_overlap(trees, overlap)
    print(
        f"Trees PRE∩SHP (no POST): before overlap filter={n_before} after={len(trees)}",
        flush=True,
    )
    trees = mt.apply_pre_agl_heights(trees, pre_xyz)
    trees = mt.add_neighbor_features(trees)
    rows = []
    for tr in trees:
        rows.append(
            {
                "plot_id": plot_id,
                "stem_id": int(tr["stem_id"]),
                "global_tree_id": int(tr["global_tree_id"]),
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
            }
        )
    df = mt.trees_to_frame(rows)
    df = attach_unit_fields(df, shp, plot_id)
    return mt.prepare_feature_frame(df)


def intersected_frame(pre_dir: Path, post_dir: Path, shp: Path, plot_id: str):
    """Merge PRE+POST, clip to 2 m occupancy ∩ unit polygons, trees + POST labels.

    Never fit / never store. strict_iou=False so a moderate IoU warn-and-clips.
    """
    pre_dir = mt.resolve_pre_core_dir(pre_dir)
    post_dir = mt.laz_dir(post_dir)
    poly = mt.load_unit_polygon(shp)

    t = mt.stage(f"MERGE PRE [{plot_id}]")
    pre_xyz, pre_tid = mt.merge_folder(pre_dir, True)
    mt.stage(f"MERGE PRE [{plot_id}]", t)
    if pre_tid is None or not np.any((pre_tid >= 0) & (pre_tid != mt.NOISE_ID)):
        raise RuntimeError(f"Merged PRE has no global_tree_id: {pre_dir}")

    t = mt.stage(f"MERGE POST [{plot_id}] (answers only)")
    post_xyz, _ = mt.merge_folder(post_dir, False)
    mt.stage(f"MERGE POST [{plot_id}]", t)

    n_gid_before = _n_valid_gids(pre_tid)
    print(
        f"unique global_tree_id before 2 m PRE∩POST clip: {n_gid_before:,}",
        flush=True,
    )
    t = mt.stage(f"LAZ COVERAGE PRE∩POST [{plot_id}]")
    pre_xyz, pre_tid, post_xyz, iou, ratio = mt.require_laz_coverage(
        pre_xyz, post_xyz, plot_id, pre_tid=pre_tid, strict_iou=False
    )
    mt.stage(f"LAZ COVERAGE PRE∩POST [{plot_id}]", t)
    n_gid_after = _n_valid_gids(pre_tid)
    print(
        f"unique global_tree_id after 2 m PRE∩POST clip: {n_gid_after:,}  "
        f"dropped={n_gid_before - n_gid_after:,}  IoU={iou:.4f}  area_ratio={ratio:.4f}",
        flush=True,
    )
    print_overlap_qc(pre_xyz, post_xyz, poly, iou, ratio, n_gid_before, n_gid_after)

    t = mt.stage(f"SHP CLIP + OVERLAP [{plot_id}]")
    pre_xyz, pre_tid, post_xyz, overlap = mt.clip_pre_post_to_unit(
        pre_xyz, pre_tid, post_xyz, poly, plot_id
    )
    mt.stage(f"SHP + OVERLAP [{plot_id}]", t)
    n_gid_unit = _n_valid_gids(pre_tid)

    t = mt.stage(f"CORE TREES [{plot_id}]")
    trees = mt.build_trees_from_global_ids(pre_xyz, pre_tid)
    n_built = len(trees)
    trees = mt.filter_trees_in_overlap(trees, overlap)
    n_crown = len(trees)
    stem_xy = np.array([tr["stem_xy"] for tr in trees], dtype=np.float64)
    in_ov = mt.points_in_poly_mask(stem_xy, overlap) if len(trees) else np.zeros(0, dtype=bool)
    trees = [tr for tr, keep in zip(trees, in_ov) if keep]
    print(
        f"Trees on intersected land: built={n_built}  "
        f"after crown PRE∩POST={n_crown}  stem XY in PRE∩POST={len(trees)}  "
        f"dropped_outside_POST={n_built - len(trees)}  "
        f"unique_gid after occupancy∩SHP={n_gid_unit:,}",
        flush=True,
    )
    mt.stage(f"CORE TREES [{plot_id}]", t)
    if not trees:
        raise RuntimeError(f"0 trees on PRE∩POST intersected land [{plot_id}]")

    t = mt.stage(f"POST 2 m DISK LABELS [{plot_id}]")
    pre_grid = mt.AglCanopyGrid(pre_xyz, name="PRE")
    post_grid = mt.AglCanopyGrid(post_xyz, name="POST")
    trees = mt.label_all(trees, pre_grid, post_grid)
    del pre_grid, post_grid
    mt.stage(f"POST 2 m DISK LABELS [{plot_id}]", t)

    trees = mt.add_neighbor_features(trees)
    rows = []
    y_true = []
    for tr in trees:
        y_true.append(tr["label"])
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
            }
        )
    df = mt.trees_to_frame(rows)
    df = attach_unit_fields(df, shp, plot_id)
    df = mt.prepare_feature_frame(df)
    y_true = np.asarray(y_true, dtype=object)
    n_keep = int((y_true == "kept").sum())
    n_rem = int((y_true == "removed").sum())
    print(
        f"POST LABELS (answers, PRE∩POST only) scored={n_keep + n_rem} "
        f"kept={n_keep} removed={n_rem} "
        f"pct_removed={100.0 * n_rem / max(n_keep + n_rem, 1):.1f}%  IoU={iou:.4f}",
        flush=True,
    )
    return df, y_true, float(iou)


def run_test():
    require_configured(PRE_DIR, SHP, MODEL_PATH)
    plot_id = mt.normalize_plot_id(SITE_ID)
    if not _isdir(PRE_DIR):
        raise FileNotFoundError(f"PRE CORE missing: {PRE_DIR}")
    if not _isfile(SHP):
        raise FileNotFoundError(f"SHP missing: {SHP}")
    if "rx" in SHP.name.lower():
        print(
            "WARN: SHP name looks like an Rx file. This tester is for the old "
            "unit polygons (e.g. Baker_cutunits.shp, not Baker_cutunits_Rx).",
            flush=True,
        )

    model, plot_ids, feat, obj = load_cut_model()
    print(f"Loaded {MODEL_PATH}", flush=True)
    print(f"  trained on plot_ids={plot_ids}  n_trees={obj.get('n_trees')}", flush=True)
    print(f"  features={len(feat)} (expect {len(mt.TREE_FUNCTIONS)})", flush=True)
    t_05 = 0.5
    t_loso = float(
        getattr(model, "threshold_", None)
        or getattr(model, "loso_threshold_", None)
        or obj.get("operating_threshold")
        or obj.get("loso_threshold")
        or 0.5
    )
    f1_loso = obj.get("loso_macro_f1")
    spw = obj.get("scale_pos_weight", getattr(model, "scale_pos_weight_", None))
    print(
        f"  classes_={getattr(model, 'classes_', None)}  "
        f"threshold_0.5={t_05:.3f} (P(removed)>=0.5 → removed; reference only)  "
        f"operating_t={t_loso:.3f} (LOSO/VAL max macro-F1"
        f"{'' if f1_loso is None else f'={float(f1_loso):.4f}'})  "
        f"scale_pos_weight={spw}  "
        f"(P(removed)=proba[:,1]; y01=removed; this site never in fit)",
        flush=True,
    )
    print(f"  feature_names={feat}", flush=True)
    mt.print_feature_importance(model, title="TRAINED MODEL IMPORTANCE (learned selection way)")
    if plot_id in {str(p).lower() for p in plot_ids}:
        print(
            f"WARN: {plot_id} is in the training plot_ids; this is not a held-out test.",
            flush=True,
        )
    ensure_gpu_predict(model)

    print(f"\n######## TEST {plot_id} PRE∩POST 2 m land only ########", flush=True)
    print(f"  PRE={PRE_DIR}", flush=True)
    print(f"  POST={POST_DIR} exists={_isdir(POST_DIR)}", flush=True)
    print(f"  SHP={SHP}  (old unit polygons, not Rx)", flush=True)
    print(
        "  predict+confusion=stems on 2 m PRE∩POST occupancy "
        "(strict_iou=False; no fit, no joblib append)",
        flush=True,
    )

    y_true = None
    iou = None
    if POST_DIR is not None and not _is_placeholder(POST_DIR) and _isdir(POST_DIR):
        df, y_true, iou = intersected_frame(PRE_DIR, POST_DIR, SHP, plot_id)
    else:
        print(
            f"POST_DIR missing or CHANGE_ME: {POST_DIR} — PRE∩SHP predict-only, no confusion",
            flush=True,
        )
        df = pre_only_frame(PRE_DIR, SHP, plot_id)
    if df.empty:
        raise RuntimeError("Test produced 0 trees")
    missing = [c for c in feat if c not in df.columns]
    if missing:
        raise KeyError(f"Missing features {missing}")

    print_feature_shift(df)
    X = mt.matrix_X(df)
    pr = np.asarray(model._p_removed(X), dtype=np.float64)
    if (not np.isfinite(pr).any()) or float(np.nanmax(pr)) <= 0.0:
        xgb = getattr(model, "xgb", None)
        if xgb is not None:
            print("WARN max P(removed)=0 on GPU; retrying device=cpu", flush=True)
            try:
                xgb.set_params(device="cpu")
            except Exception as exc:
                print(f"WARN cpu device set failed: {exc}", flush=True)
            pr = np.asarray(model._p_removed(X), dtype=np.float64)
    print_p_removed_stats(pr, t_05, t_loso)
    print("", flush=True)
    print_kept_removed(pr, t_05, "@0.5 (P(removed)>=0.5 → removed; reference only)")
    n_keep, n_rem = print_kept_removed(pr, t_loso, f"@LOSO t={t_loso:.3f} (operating)")
    pct = 100.0 * n_rem / max(n_keep + n_rem, 1)
    used_t = t_loso
    used_tag = f"LOSO t={t_loso:.3f}"
    med = float(np.nanmedian(pr))
    iou_bit = "" if iou is None else f"  IoU={float(iou):.4f} PRE∩POST"
    print(
        f"\n=== PREDICT SUMMARY === threshold={used_t:.3f} ({used_tag})  "
        f"kept={n_keep} removed={n_rem} pct_removed={pct:.1f}%  "
        f"P(removed) median={med:.6g}{iou_bit}  "
        f"(old unit shapefile; intersected land only)",
        flush=True,
    )

    store0 = load_train_store()
    n_store_before = 0 if store0 is None or getattr(store0, "empty", True) else int(len(store0))
    if store0 is not None and not getattr(store0, "empty", True) and "plot_id" in store0.columns:
        if plot_id in set(store0["plot_id"].astype(str).str.lower()):
            print(
                f"WARN: {plot_id} rows already in train store (this script did not append)",
                flush=True,
            )

    if y_true is not None:
        scored = np.array([x in mt.LABELS for x in y_true], dtype=bool)
        if not np.any(scored):
            print("POST: no stems in PRE∩POST; skipped confusion", flush=True)
        else:
            yt = y_true[scored]
            for thr, tag in ((t_05, "@0.5 reference"), (t_loso, f"@LOSO t={t_loso:.3f}")):
                yp = np.where(pr[scored] >= float(thr), "removed", "kept")
                mt.print_scores(yt, yp, f"predicted vs POST 2 m disk labels {tag}")
            n_tk = int((yt == "kept").sum())
            n_tr = int((yt == "removed").sum())
            iou_s = "" if iou is None else f"  IoU={float(iou):.4f}"
            print(
                f"POST confusion n={int(scored.sum())}  true kept={n_tk} removed={n_tr}  "
                f"true pct_removed={100.0 * n_tr / max(int(scored.sum()), 1):.1f}%{iou_s}  "
                f"(intersected land only)",
                flush=True,
            )

    store1 = load_train_store()
    n_store_after = 0 if store1 is None or getattr(store1, "empty", True) else int(len(store1))
    if n_store_after != n_store_before:
        raise RuntimeError(
            f"Train store row count changed {n_store_before} -> {n_store_after}; "
            "holdout site must not be appended"
        )


def main():
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    if flags - {"--status"}:
        print("Unknown flags. Edit PRE_DIR / POST_DIR / SHP in modeltest.py")
        print("Usage: python modeltest.py")
        print("Optional: --status")
        sys.exit(1)
    if "--status" in flags:
        cmd_status()
        return
    run_test()


if __name__ == "__main__":
    main()
