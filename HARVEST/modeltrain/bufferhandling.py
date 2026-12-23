"""
bufferhandling.py
=================
Resolve overlap buffers and assign a stable global_tree_id across tiled,
instance-segmented LiDAR (typically SegmentAnyTree PredInstance labels).

Inputs
------
- Folder of tiled .las/.laz files after SAT (or similar) segmentation.
  Each file is one grid tile; overlap tiles share identical raw points.
- Required extra dimension: PredInstance (tree instance id; 0 = noise).

Outputs
-------
- OUT_DIR/core/*.laz : one file per output tile with PredInstance rewritten
  as a mosaic-wide global_tree_id. Trees that straddled tile edges are
  moved entirely onto the tile that owns their centroid.

How to run
----------
    python bufferhandling.py --raw PATH/TO/SEGMENTED_TILES --out PATH/TO/GLOBAL_ID
    python bufferhandling.py --cpu --raw ... --out ...
    python bufferhandling.py --smoke 3 --raw ... --out ...
    python bufferhandling.py --test-buffer

Set RAW_DIR / OUT_DIR in the CONFIG section if you prefer not to pass --raw/--out.
Defaults are CHANGE_ME and will not point at any network share.
Optional: BUFFER_RAW_DIR, BUFFER_OUT_DIR, BUFFER_QC_DIR environment variables.
"""
import gc
import os
import shutil
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import laspy
import numpy as np
from scipy.spatial import cKDTree

# ---- optional GPU (CuPy) ----
try:
    import cupy as cp
    cp.cuda.runtime.getDeviceCount()
    cp.zeros(1)                       # force context creation
    USE_GPU = True
except Exception:
    cp = None
    USE_GPU = False
GPU_MIN_N = 200_000                   # below this, CPU is faster than the transfer

# MUST set these paths to YOUR LAS/LAZ/shapefile folders before running.
# Defaults are the placeholder CHANGE_ME on purpose — nothing will run until you replace them
# or pass CLI flags / environment variables. Do not commit real machine paths.

# ============================== CONFIG ====================================
RAW_DIR = os.environ.get("BUFFER_RAW_DIR", "CHANGE_ME")  # segmented tile folder
OUT_DIR = os.environ.get("BUFFER_OUT_DIR", "CHANGE_ME")  # global_tree_id output folder
TESTING_DIR = os.environ.get("BUFFER_QC_DIR", "")  # optional extra folder for QC PNG; empty = skip
LAZ_EXTENSIONS = (".laz", ".las")

TREE_ID_FIELD = "PredInstance"
NOISE_ID = 0
OUT_PRED_AS_GLOBAL = True        # write PredInstance = global id (local ids collide after moves)

MATCH_RADIUS_M = 3.5             # treetop XY, cross-file only
MATCH_RADIUS_CENTROID_M = 5.0    # centroid XY, cross-file only
MIN_SHARED_POINTS = 5            # shared raw points needed to call two instances the same tree

COVER_RES_M = 2.0                # coverage cell size
DEDUP_RES_M = 0.001              # 1 mm: only EXACT same-coordinate copies count as duplicates
MIN_TILE_AXIS_M = 100.0
SCAN_WORKERS = 2                 # parallel file reads (lower = more reliable on slow storage)
CACHE_TILES = 12                 # tiles kept in memory while assembling

# ---- building detection ----
BUILDING_METHOD = "heuristic"    # "heuristic" | "semantic_field"
BUILDING_MIN_POINTS = 30
BUILDING_HEIGHT_MIN_M = 2.0
BUILDING_HEIGHT_MAX_M = 40.0
BUILDING_PLANARITY_MAX = 0.02
BUILDING_NORMAL_Z_MIN = 0.85
BUILDING_FLAT_TOP_BAND_M = 0.3
BUILDING_FLAT_TOP_FRAC_MIN = 0.5
BUILDING_RECTANGULARITY_MIN = 0.6
BUILDING_HULL_MAX_POINTS = 1500
BUILDING_HULL_MIN_POINTS = 4
SEMANTIC_FIELD = "PredSemantic"
SEMANTIC_BUILDING_VALUES = {6}
SEMANTIC_VOTE_THRESHOLD = 0.5

_KEY_SHIFT = 1 << 24
_KEY_MUL = 1 << 25

import io


def read_las(path, tries=5):
    """Read the whole file into RAM in one sequential network read, then decode
    from memory. Retries on transient network/IO errors (SMB drops)."""
    last = None
    for k in range(tries):
        try:
            with open(path, "rb") as fh:
                data = fh.read()
            return laspy.read(io.BytesIO(data))
        except Exception as e:
            last = e
            print(f"    read retry {k + 1}/{tries} for {os.path.basename(path)}: {e}", flush=True)
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"Failed to read {path} after {tries} tries: {last}")



# ============================== GPU-aware primitives ======================
def _lexsort(keys):
    """np.lexsort semantics (last key = primary). Runs on GPU when worthwhile."""
    keys = [np.asarray(k).astype(np.int64, copy=False) for k in keys]
    if USE_GPU and len(keys[0]) >= GPU_MIN_N:
        try:
            d = cp.lexsort(cp.asarray(np.stack(keys)))
            out = cp.asnumpy(d)
            del d
            cp.get_default_memory_pool().free_all_blocks()
            return out
        except Exception as e:
            print(f"    GPU lexsort failed ({type(e).__name__}); using CPU", flush=True)
            try:
                cp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass
    return np.lexsort(keys)


def _in_sorted(sorted_arr, vals):
    vals = np.asarray(vals)
    if sorted_arr.size == 0:
        return np.zeros(len(vals), bool)
    if USE_GPU and len(vals) >= GPU_MIN_N:
        try:
            s = cp.asarray(sorted_arr)
            v = cp.asarray(vals)
            pos = cp.minimum(cp.searchsorted(s, v), s.size - 1)
            out = cp.asnumpy(s[pos] == v)
            del s, v, pos
            return out
        except Exception as e:
            print(f"    GPU searchsorted failed ({type(e).__name__}); using CPU", flush=True)
    pos = np.searchsorted(sorted_arr, vals)
    pos[pos >= sorted_arr.size] = sorted_arr.size - 1
    return sorted_arr[pos] == vals


# ============================== geometry helpers ==========================
def _cell_keys(xs, ys, res=None):
    res = COVER_RES_M if res is None else res
    ix = np.floor(np.asarray(xs, np.float64) / res).astype(np.int64)
    iy = np.floor(np.asarray(ys, np.float64) / res).astype(np.int64) + _KEY_SHIFT
    return ix * _KEY_MUL + iy


def _points_in_extent(xs, ys, e):
    return (xs >= e[0]) & (xs <= e[2]) & (ys >= e[1]) & (ys <= e[3])


def _overlap(a, b):
    return min(a[2], b[2]) - max(a[0], b[0]) >= 0 and min(a[3], b[3]) - max(a[1], b[1]) >= 0


def _q(a):
    return np.rint(np.asarray(a, np.float64) / DEDUP_RES_M).astype(np.int64)


def point_owners(xs, ys, extents, cov, names):
    """Index into `names` of the owning tile for each point (-1 if none).

    Candidates = tiles whose AABB contains the point AND have data in that
    2 m cell. Winner = largest distance to its own AABB edge (feathering);
    ties go to the lexicographically first tile (deterministic)."""
    xs = np.asarray(xs, np.float64)
    ys = np.asarray(ys, np.float64)
    keys = _cell_keys(xs, ys)
    best = np.full(len(xs), -1.0)
    owner = np.full(len(xs), -1, dtype=np.int32)
    for k, f in enumerate(names):
        x0, y0, x1, y1 = extents[f]
        idx = np.flatnonzero((xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1))
        if idx.size == 0:
            continue
        idx = idx[_in_sorted(cov[f], keys[idx])]
        if idx.size == 0:
            continue
        d = np.minimum.reduce([xs[idx] - x0, x1 - xs[idx], ys[idx] - y0, y1 - ys[idx]])
        win = d > best[idx]
        best[idx[win]] = d[win]
        owner[idx[win]] = k
    return owner


# ============================== discovery =================================
def discover_tile_files(raw_dir):
    files = {f: os.path.join(raw_dir, f) for f in sorted(os.listdir(raw_dir))
             if f.lower().endswith(LAZ_EXTENSIONS)}
    if not files:
        raise FileNotFoundError(f"No .laz/.las in {raw_dir}")
    print(f"Discovered {len(files)} tile(s)", flush=True)
    return files


def read_extent_header(path):
    try:
        with laspy.open(path) as r:
            h = r.header
            if h.point_count == 0:
                return None
            return (float(h.mins[0]), float(h.mins[1]), float(h.maxs[0]), float(h.maxs[1]))
    except Exception as e:
        print(f"  SKIP unreadable {os.path.basename(path)}: {e}", flush=True)
        return None


def validate_input_extents(extents):
    bad = []
    for f, (x0, y0, x1, y1) in sorted(extents.items()):
        if not all(np.isfinite([x0, y0, x1, y1])) or x1 <= x0 or y1 <= y0:
            raise ValueError(f"Invalid extent for {f}: {(x0, y0, x1, y1)}")
        if (x1 - x0) < MIN_TILE_AXIS_M or (y1 - y0) < MIN_TILE_AXIS_M:
            bad.append(f"{f}={x1 - x0:.1f}x{y1 - y0:.1f}m")
    if bad:
        raise ValueError(f"Tiles below {MIN_TILE_AXIS_M:.0f} m: {', '.join(bad)}. Fix upstream.")
    print(f"  INPUT SHAPE OK: {len(extents)} tile(s)", flush=True)


# ============================== building detection ========================
def _subsample(a, max_n=BUILDING_HULL_MAX_POINTS, seed=0):
    if len(a) <= max_n:
        return a
    return a[np.random.default_rng(seed).choice(len(a), max_n, replace=False)]


def _xy_rectangularity(xy):
    if len(xy) < BUILDING_HULL_MIN_POINTS:
        return 0.0
    xy = _subsample(xy, seed=1)
    c = xy - xy.mean(axis=0)
    cov = np.cov(c.T)
    if not np.isfinite(cov).all():
        return 0.0
    _, vecs = np.linalg.eigh(cov)
    al = c @ vecs
    if np.unique(np.round(al, 4), axis=0).shape[0] < BUILDING_HULL_MIN_POINTS:
        return 0.0
    w, h = float(np.ptp(al[:, 0])), float(np.ptp(al[:, 1]))     # np.ptp: ndarray.ptp removed in NumPy 2
    try:
        from scipy.spatial import ConvexHull
        return float(ConvexHull(al).volume) / max(w * h, 1e-6)
    except Exception:
        return 0.0


def detect_buildings_heuristic(xyz):
    if len(xyz) < BUILDING_MIN_POINTS:
        return False
    z = xyz[:, 2]
    height = float(z.max() - z.min())
    if not (BUILDING_HEIGHT_MIN_M <= height <= BUILDING_HEIGHT_MAX_M):
        return False
    if float(np.mean(z >= z.max() - BUILDING_FLAT_TOP_BAND_M)) < BUILDING_FLAT_TOP_FRAC_MIN:
        return False
    xs = _subsample(xyz)
    vals, vecs = np.linalg.eigh(np.cov(xs.T))
    o = np.argsort(vals)
    vals, vecs = vals[o], vecs[:, o]
    if vals.sum() <= 0 or vals[0] / vals.sum() >= BUILDING_PLANARITY_MAX:
        return False
    if abs(float(vecs[2, 0])) < BUILDING_NORMAL_Z_MIN:
        return False
    return _xy_rectangularity(xs[:, :2]) >= BUILDING_RECTANGULARITY_MIN


def is_building(xyz, sem_values=None):
    if BUILDING_METHOD == "heuristic":
        return detect_buildings_heuristic(xyz)
    if BUILDING_METHOD == "semantic_field":
        return len(sem_values) > 0 and float(
            np.isin(sem_values, list(SEMANTIC_BUILDING_VALUES)).mean()) >= SEMANTIC_VOTE_THRESHOLD
    raise ValueError(f"Unknown BUILDING_METHOD {BUILDING_METHOD}")


# ============================== scan one tile =============================
def scan_tile(fname, path, neighbor_exts):
    """One read per tile: true extent, coverage cells, instance records and the
    quantized coordinates of tree points inside any neighbour overlap."""
    las = read_las(path)
    xs = np.asarray(las.x, np.float64)
    ys = np.asarray(las.y, np.float64)
    zs = np.asarray(las.z, np.float64)
    if len(xs) == 0:
        return fname, None
    ids = np.asarray(las[TREE_ID_FIELD])
    sem = np.asarray(las[SEMANTIC_FIELD]) if BUILDING_METHOD == "semantic_field" else None
    ext = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
    cov = np.unique(_cell_keys(xs, ys))

    order = np.argsort(ids, kind="mergesort")
    ids_s = ids[order]
    ch = np.flatnonzero(ids_s[1:] != ids_s[:-1]) + 1
    starts = np.concatenate(([0], ch))
    ends = np.concatenate((ch, [len(ids_s)]))
    records, bldg_tids = [], []
    for s, e in zip(starts, ends):
        tid = int(ids_s[s])
        if tid == NOISE_ID:
            continue
        idx = order[s:e]
        pts = np.stack([xs[idx], ys[idx], zs[idx]], 1)
        b = bool(is_building(pts, sem[idx] if sem is not None else None))
        if b:
            bldg_tids.append(tid)
        records.append({
            "fname": fname, "local_tid": tid,
            "treetop_xyz": pts[np.argmax(pts[:, 2])], "centroid_xyz": pts.mean(axis=0),
            "n_points": int(e - s), "is_building": b,
        })

    in_ov = np.zeros(len(xs), bool)
    for e in neighbor_exts:
        in_ov |= _points_in_extent(xs, ys, e)
    sel = in_ov & (ids != NOISE_ID)
    if bldg_tids:
        sel &= ~np.isin(ids, bldg_tids)
    shared = (_q(xs[sel]), _q(ys[sel]), _q(zs[sel]), ids[sel].astype(np.int64))
    return fname, {"extent": ext, "cov": cov, "records": records,
                   "shared": shared, "n_points": len(xs)}


# ============================== matching ==================================
def shared_point_pairs(a, b):
    """(tid_a, tid_b, count) for instances that share identical raw points."""
    if len(a[3]) == 0 or len(b[3]) == 0:
        return []
    qx = np.concatenate([a[0], b[0]])
    qy = np.concatenate([a[1], b[1]])
    qz = np.concatenate([a[2], b[2]])
    tid = np.concatenate([a[3], b[3]])
    side = np.concatenate([np.zeros(len(a[3]), np.int8), np.ones(len(b[3]), np.int8)])
    o = _lexsort((qz, qy, qx))
    qx, qy, qz, tid, side = qx[o], qy[o], qz[o], tid[o], side[o]
    same = (qx[1:] == qx[:-1]) & (qy[1:] == qy[:-1]) & (qz[1:] == qz[:-1]) & (side[1:] != side[:-1])
    i = np.flatnonzero(same)
    if i.size == 0:
        return []
    ta = np.where(side[i] == 0, tid[i], tid[i + 1])
    tb = np.where(side[i] == 0, tid[i + 1], tid[i])
    uniq, cnt = np.unique(np.stack([ta, tb], 1), axis=0, return_counts=True)
    return [(int(u[0]), int(u[1]), int(c)) for u, c in zip(uniq, cnt) if c >= MIN_SHARED_POINTS]


def cluster_instances(insts, shared):
    """Union-find. `shared` = [(fa, ta, fb, tb, count)]. Same-file never merged."""
    n = len(insts)
    if n == 0:
        return []
    index = {(r["fname"], r["local_tid"]): i for i, r in enumerate(insts)}
    parent = list(range(n))
    files = [{r["fname"]} for r in insts]

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri == rj or (files[ri] & files[rj]):
            return 0
        parent[ri] = rj
        files[rj] |= files[ri]
        return 1

    m_sh = 0
    for fa, ta, fb, tb, _c in sorted(shared, key=lambda t: -t[4]):
        i, j = index.get((fa, ta)), index.get((fb, tb))
        if i is not None and j is not None:
            m_sh += union(i, j)
    print(f"    cluster: shared-point merges={m_sh}", flush=True)

    codes = {f: k for k, f in enumerate(sorted({r["fname"] for r in insts}))}
    fid = np.array([codes[r["fname"]] for r in insts])
    for label, key, rad in (("treetop", "treetop_xyz", MATCH_RADIUS_M),
                            ("centroid", "centroid_xyz", MATCH_RADIUS_CENTROID_M)):
        if not rad or rad <= 0:
            continue
        xy = np.array([r[key][:2] for r in insts], np.float64)
        pairs = cKDTree(xy).query_pairs(rad, output_type="ndarray")
        if len(pairs) == 0:
            continue
        pairs = pairs[fid[pairs[:, 0]] != fid[pairs[:, 1]]]
        d = np.hypot(*(xy[pairs[:, 0]] - xy[pairs[:, 1]]).T)
        m = 0
        for k in np.argsort(d, kind="mergesort"):
            m += union(int(pairs[k, 0]), int(pairs[k, 1]))
        print(f"    cluster: {label} merges={m}", flush=True)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def group_centroid_xy(members):
    n = sum(m["n_points"] for m in members)
    sx = sum(float(m["centroid_xyz"][0]) * m["n_points"] for m in members)
    sy = sum(float(m["centroid_xyz"][1]) * m["n_points"] for m in members)
    return sx / n, sy / n


def assign_ids(instances, shared, extents, cov, names):
    """-> id_lookup, building_keys, owner_lookup, gid_owner, n_groups.
    Owner = tile owning the combined point centroid (point_owners), else the
    member tile holding most points."""
    non_b = [r for r in instances if not r["is_building"]]
    building_keys = {(r["fname"], r["local_tid"]) for r in instances if r["is_building"]}
    groups = cluster_instances(non_b, shared)
    cents = np.array([group_centroid_xy([non_b[i] for i in g]) for g in groups]).reshape(-1, 2)
    oi = point_owners(cents[:, 0], cents[:, 1], extents, cov, names) if len(groups) else []
    owned = []
    for g, o, (cx, cy) in zip(groups, oi, cents):
        members = [non_b[i] for i in g]
        owner = names[o] if o >= 0 else max(members, key=lambda m: m["n_points"])["fname"]
        owned.append((owner, float(cx), float(cy), members))
    owned.sort(key=lambda t: (t[0], t[1], t[2]))

    id_lookup, owner_lookup, gid_owner = {}, {}, {}
    for gid, (owner, _cx, _cy, members) in enumerate(owned, 1):
        gid_owner[gid] = owner
        for m in members:
            k = (m["fname"], m["local_tid"])
            id_lookup[k] = gid
            owner_lookup[k] = owner
    n_multi = sum(1 for _o, _x, _y, ms in owned if len({m["fname"] for m in ms}) > 1)
    print(f"  assign_ids: {len(owned)} trees ({n_multi} span >1 tile), "
          f"{len(building_keys)} building instance(s)", flush=True)
    return id_lookup, building_keys, owner_lookup, gid_owner, len(owned)


# ============================== assemble + write ==========================
class TileCache:
    def __init__(self, files, maxn=CACHE_TILES):
        self.files, self.maxn, self.d = files, maxn, OrderedDict()

    def get(self, f):
        if f in self.d:
            self.d.move_to_end(f)
            return self.d[f]
        las = read_las(self.files[f])
        self.d[f] = las
        while len(self.d) > self.maxn:
            self.d.popitem(last=False)
        return las


def tag_tile(las, fname, id_lookup, building_keys):
    """Per-point global id: >0 tree, -1 building, 0 noise."""
    ids = np.asarray(las[TREE_ID_FIELD])
    uniq, inv = np.unique(ids, return_inverse=True)
    g = np.zeros(len(uniq), np.int32)
    for k, t in enumerate(uniq):
        t = int(t)
        if t == NOISE_ID:
            continue
        key = (fname, t)
        if key in building_keys:
            g[k] = -1
        elif key in id_lookup:
            g[k] = id_lookup[key]
        else:
            raise RuntimeError(f"{fname}: PredInstance {t} missing from id_lookup")
    return g[inv.reshape(-1)]


def assemble_tile(o, names, name_idx, extents, cov, adj, owner_srcs, cache,
                  id_lookup, building_keys, gid_owner_arr):
    """All points whose final destination is tile `o`, de-duplicated."""
    o_i = name_idx[o]
    srcs = sorted({o} | adj[o] | owner_srcs.get(o, set()))
    QX, QY, QZ, GID, DEST, SRC, LOC, EDGE = [], [], [], [], [], [], [], []
    gids = {}
    for si, s in enumerate(srcs):
        las = cache.get(s)
        xs = np.asarray(las.x, np.float64)
        ys = np.asarray(las.y, np.float64)
        zs = np.asarray(las.z, np.float64)
        gid = tag_tile(las, s, id_lookup, building_keys)
        gids[s] = gid
        # Non-tree points stay in a tile that REALLY contains them; trees go to their owner.
        dest = np.full(len(xs), name_idx[s], np.int32)
        t = gid > 0
        if t.any():
            dest[t] = gid_owner_arr[gid[t]]
        x0, y0, x1, y1 = extents[s]
        edge = np.minimum.reduce([xs - x0, x1 - xs, ys - y0, y1 - ys])
        EDGE.append(np.rint(edge * 1e6).astype(np.int64))      # integer so it can be GPU-sorted
        QX.append(_q(xs)); QY.append(_q(ys)); QZ.append(_q(zs))
        GID.append(gid); DEST.append(dest)
        SRC.append(np.full(len(xs), si, np.int32)); LOC.append(np.arange(len(xs), dtype=np.int64))
    qx, qy, qz = map(np.concatenate, (QX, QY, QZ))
    gid, dest, src, loc, edge = map(np.concatenate, (GID, DEST, SRC, LOC, EDGE))
    del QX, QY, QZ

    # One physical point = one winner. Tree copies beat noise, then the copy
    # deepest inside its own tile wins. The winner always exists in a real file.
    order = _lexsort((src, -edge, gid, gid <= 0, qz, qy, qx))
    qx, qy, qz, gid_s, dest_s, src_s, loc_s = (a[order] for a in (qx, qy, qz, gid, dest, src, loc))
    same = (qx[1:] == qx[:-1]) & (qy[1:] == qy[:-1]) & (qz[1:] == qz[:-1])
    first = np.concatenate(([True], ~same))
    grp = np.cumsum(first) - 1
    win_src = src_s[first][grp]
    keep = (src_s == win_src) & (dest_s == o_i)
    sel_src, sel_loc = src_s[keep], loc_s[keep]
    del qx, qy, qz, order
    if sel_src.size == 0:
        return None, None, srcs

    tmpl = cache.get(o)
    dims = [d for d in tmpl.point_format.dimension_names if d not in ("X", "Y", "Z")]
    if "global_tree_id" not in dims:
        dims.append("global_tree_id")
    pred_dtype = np.asarray(tmpl[TREE_ID_FIELD]).dtype
    out = {k: [] for k in ["X", "Y", "Z"] + dims}
    for si, s in enumerate(srcs):
        idx = np.sort(sel_loc[sel_src == si])
        if idx.size == 0:
            continue
        las = cache.get(s)
        g = gids[s][idx]
        out["X"].append(np.asarray(las.x, np.float64)[idx])
        out["Y"].append(np.asarray(las.y, np.float64)[idx])
        out["Z"].append(np.asarray(las.z, np.float64)[idx])
        for d in dims:
            if d == "global_tree_id":
                out[d].append(g.astype(np.int32))
            elif d == TREE_ID_FIELD:
                lab = np.asarray(las[d])[idx]
                if OUT_PRED_AS_GLOBAL and (g.size == 0 or int(g.max()) <= np.iinfo(pred_dtype).max):
                    lab = np.where(g > 0, g, 0)
                else:
                    lab = np.where(g == -1, NOISE_ID, lab)
                out[d].append(lab.astype(pred_dtype))
            elif d in las.point_format.dimension_names:
                out[d].append(np.asarray(las[d])[idx])
            else:
                out[d].append(np.zeros(idx.size, np.asarray(tmpl[d]).dtype
                                       if d in tmpl.point_format.dimension_names else np.int32))
    arrays = {k: np.concatenate(v) for k, v in out.items()}
    return tmpl, arrays, srcs


def write_las(template, arrays, out_path):
    n = len(arrays["X"])
    out = laspy.create(point_format=template.header.point_format,
                       file_version=template.header.version)
    out.header.scales = np.array(template.header.scales, np.float64)
    out.header.offsets = np.array([arrays["X"].min(), arrays["Y"].min(), arrays["Z"].min()], np.float64)
    if "global_tree_id" not in out.point_format.dimension_names:
        out.add_extra_dim(laspy.ExtraBytesParams(name="global_tree_id", type=np.int32))
    try:
        crs = template.header.parse_crs()
        if crs is not None:
            out.header.add_crs(crs)
    except Exception:
        pass
    out.points = laspy.ScaleAwarePointRecord.zeros(n, header=out.header)
    out.x, out.y, out.z = arrays["X"], arrays["Y"], arrays["Z"]
    for k, v in arrays.items():
        if k not in ("X", "Y", "Z"):
            out[k] = v
    out.write(out_path)
    return n


# ============================== QC ========================================
def _mix(qx, qy, qz):
    u = np.uint64
    return (qx.astype(u) * u(0x9E3779B97F4A7C15)) ^ (qy.astype(u) * u(0xC2B2AE3D27D4EB4F)) \
        ^ (qz.astype(u) * u(0x165667B19E3779F9))


def verify_no_loss(files, core_dir, per_tile=50000, seed=0):
    """Sample input points from every tile; each one must exist in some output file."""
    rng = np.random.default_rng(seed)
    samp, tot = [], 0
    for f, p in sorted(files.items()):
        las = read_las(p)
        n = len(las.x)
        idx = rng.choice(n, min(per_tile, n), replace=False)
        samp.append(_mix(_q(np.asarray(las.x)[idx]), _q(np.asarray(las.y)[idx]),
                         _q(np.asarray(las.z)[idx])))
        tot += idx.size
    S = np.unique(np.concatenate(samp))
    found = np.zeros(len(S), bool)
    for f in sorted(os.listdir(core_dir)):
        if f.lower().endswith(LAZ_EXTENSIONS):
            las = read_las(os.path.join(core_dir, f))
            h = np.unique(_mix(_q(las.x), _q(las.y), _q(las.z)))
            found |= _in_sorted(h, S)
    lost = int((~found).sum())
    print(f"  NO-LOSS CHECK: {len(S):,} sampled input points, missing from output: {lost}", flush=True)
    if lost:
        raise SystemExit(f"QC FAIL: {lost} sampled input point(s) are not in any output file")


def qc_outputs(core_dir, written, cov, n_in_total):
    print("\n" + "=" * 70 + "\nQC\n" + "=" * 70, flush=True)
    gid_files, n_out, out_cells = {}, 0, []
    for f in written:
        las = read_las(os.path.join(core_dir, f))
        n_out += len(las.x)
        out_cells.append(np.unique(_cell_keys(las.x, las.y)))
        for g in np.unique(np.asarray(las.global_tree_id)):
            if g > 0:
                gid_files.setdefault(int(g), set()).add(f)
    split = {g: sorted(fs) for g, fs in gid_files.items() if len(fs) > 1}
    if split:
        raise SystemExit(f"QC FAIL: {len(split)} global_tree_id(s) in several cores: "
                         f"{list(split.items())[:5]}")
    if n_out > n_in_total:
        raise SystemExit(f"QC FAIL: output {n_out:,} > input {n_in_total:,} points")
    in_u = np.unique(np.concatenate(list(cov.values())))
    out_u = np.unique(np.concatenate(out_cells)) if out_cells else np.empty(0, np.int64)
    missing = int((~_in_sorted(out_u, in_u)).sum())
    print(f"  points in={n_in_total:,} out={n_out:,} (difference = removed overlap duplicates)")
    print(f"  global_tree_id splits across cores: 0")
    print(f"  occupied {COVER_RES_M:.0f} m cells: input={len(in_u):,}, missing in output={missing}")
    if missing:
        print("  WARNING: some input cells have no output points (holes).", flush=True)
    return {"n_out": n_out, "missing_cells": missing, "out_cells": out_cells}


def ownership_png(names, out_cells, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(figsize=(12, 12))
    cmap = plt.get_cmap("tab20")
    for k, (f, c) in enumerate(zip(names, out_cells)):
        ix = c // _KEY_MUL
        iy = c % _KEY_MUL - _KEY_SHIFT
        ax.scatter(ix * COVER_RES_M, iy * COVER_RES_M, s=1, color=cmap(k % 20), label=f)
    ax.set_aspect("equal")
    ax.set_title("Output footprint per tile (holes would show as gaps)")
    png_paths = [os.path.join(out_dir, "ownership_qc.png")]
    if TESTING_DIR and TESTING_DIR not in ("CHANGE_ME", ""):
        png_paths.append(os.path.join(TESTING_DIR, "ownership_qc.png"))
    for p in png_paths:
        try:
            parent = os.path.dirname(p)
            if parent:
                os.makedirs(parent, exist_ok=True)
            fig.savefig(p, dpi=130)
            print(f"  QC PNG -> {p}", flush=True)
            break
        except OSError as e:
            print(f"  PNG write failed ({e}); trying fallback", flush=True)
    plt.close(fig)


# ============================== pipeline ==================================
def process(raw_dir, out_dir, smoke_n=0, make_png=True):
    t0 = time.time()
    core_dir = os.path.join(out_dir, "core")
    os.makedirs(core_dir, exist_ok=True)

    if USE_GPU:
        try:
            name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
        except Exception:
            name = "CUDA device"
        print(f"GPU acceleration ON ({name})", flush=True)
    else:
        print("GPU acceleration OFF (CuPy/GPU not available or --cpu given)", flush=True)

    files = discover_tile_files(raw_dir)
    hdr = {}
    for f, p in list(files.items()):
        e = read_extent_header(p)
        if e is None:
            files.pop(f)
        else:
            hdr[f] = e
    if smoke_n:
        keep = sorted(files)[:smoke_n]
        files = {f: files[f] for f in keep}
        hdr = {f: hdr[f] for f in keep}
        print(f"SMOKE: first {len(keep)} tile(s) only", flush=True)

    pad = 1.0
    nb = {f: [(hdr[g][0] - pad, hdr[g][1] - pad, hdr[g][2] + pad, hdr[g][3] + pad)
              for g in hdr if g != f and _overlap(hdr[f], hdr[g])] for f in hdr}

    print("\nScanning tiles (extent, coverage, instances)...", flush=True)
    scans = {}
    with ThreadPoolExecutor(max_workers=SCAN_WORKERS if len(files) > 1 else 1) as ex:
        futs = [ex.submit(scan_tile, f, files[f], nb[f]) for f in sorted(files)]
        for i, fu in enumerate(futs, 1):
            f, r = fu.result()
            if r is None:
                print(f"  [{i}/{len(futs)}] {f}: empty, skipped", flush=True)
                files.pop(f, None)
                continue
            scans[f] = r
            print(f"  [{i}/{len(futs)}] {f}: {r['n_points']:,} pts, "
                  f"{len(r['records'])} instances", flush=True)
    names = sorted(scans)
    name_idx = {f: i for i, f in enumerate(names)}
    extents = {f: scans[f]["extent"] for f in names}
    cov = {f: scans[f]["cov"] for f in names}
    n_in_total = sum(scans[f]["n_points"] for f in names)
    validate_input_extents(extents)

    adj = {f: {g for g in names if g != f and _overlap(extents[f], extents[g])} for f in names}
    print(f"  overlapping tile pairs: {sum(len(v) for v in adj.values()) // 2}", flush=True)

    shared = []
    for i, f in enumerate(names):
        for g in names[i + 1:]:
            if g in adj[f]:
                for ta, tb, c in shared_point_pairs(scans[f]["shared"], scans[g]["shared"]):
                    shared.append((f, ta, g, tb, c))
    instances = [r for f in names for r in scans[f]["records"]]
    for f in names:
        scans[f]["shared"] = None
    print(f"  {len(instances)} instances, {len(shared)} shared-point links", flush=True)

    print("\nResolving global IDs...", flush=True)
    id_lookup, building_keys, owner_lookup, gid_owner, n_trees = assign_ids(
        instances, shared, extents, cov, names)
    gid_owner_arr = np.full(n_trees + 1, -1, np.int32)
    for g, o in gid_owner.items():
        gid_owner_arr[g] = name_idx[o]
    owner_srcs = {}
    for (src, _tid), o in owner_lookup.items():
        if src != o:
            owner_srcs.setdefault(o, set()).add(src)
    del instances, scans
    gc.collect()

    print("\nWriting tiles...", flush=True)
    cache = TileCache(files)
    written = []
    for i, o in enumerate(names, 1):
        t1 = time.time()
        tmpl, arrays, srcs = assemble_tile(
            o, names, name_idx, extents, cov, adj, owner_srcs, cache,
            id_lookup, building_keys, gid_owner_arr)
        if arrays is None:
            print(f"  [{i}/{len(names)}] {o}: no points owned - not written", flush=True)
            continue
        n = write_las(tmpl, arrays, os.path.join(core_dir, o))
        written.append(o)
        print(f"  [{i}/{len(names)}] {o}: {n:,} pts from {len(srcs)} source tile(s) "
              f"({time.time() - t1:.1f}s)", flush=True)
    cache.d.clear()

    qc = qc_outputs(core_dir, written, cov, n_in_total)
    verify_no_loss(files, core_dir)
    if make_png:
        ownership_png(written, qc["out_cells"], out_dir)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min -> {core_dir}", flush=True)
    return {"id_lookup": id_lookup, "owner_lookup": owner_lookup, "written": written, **qc}


# ============================== self-test =================================
def _selftest():
    import tempfile
    global is_building
    orig = is_building
    is_building = lambda xyz, sem_values=None: False
    tmp = tempfile.mkdtemp(prefix="bh_test_")
    try:
        rng = np.random.default_rng(0)
        gx = rng.uniform(0, 550, 30000)
        gy = rng.uniform(0, 200, 30000)
        keep = ~((gx > 400) & (gy > 100))                 # notch: E tile irregular
        gx, gy = gx[keep], gy[keep]
        gz = rng.uniform(0, 0.3, len(gx))
        trees = [(275.0, 100.0), (100.0, 100.0), (500.0, 50.0)]   # seam, W-only, E-only
        tx, ty, tz, tt = [], [], [], []
        for k, (cx, cy) in enumerate(trees, 1):
            tx.append(cx + rng.normal(0, 1.0, 200)); ty.append(cy + rng.normal(0, 1.0, 200))
            tz.append(rng.uniform(5, 20, 200)); tt.append(np.full(200, k))
        X = np.round(np.concatenate([gx] + tx), 2)
        Y = np.round(np.concatenate([gy] + ty), 2)
        Z = np.round(np.concatenate([gz] + tz), 2)
        T = np.concatenate([np.zeros(len(gx), int)] + tt)

        def write(name, x0, x1, tid_off):
            m = (X >= x0) & (X <= x1)
            x = np.concatenate([X[m], [x0, x1, x0, x1]]); y = np.concatenate([Y[m], [0, 0, 200, 200]])
            z = np.concatenate([Z[m], [0] * 4]); t = np.concatenate([T[m], [0] * 4])
            t = np.where(t > 0, t + tid_off, 0).astype(np.int32)
            h = laspy.LasHeader(point_format=6, version="1.4")
            h.offsets = [np.floor(x.min()), np.floor(y.min()), 0.0]
            h.scales = [0.01, 0.01, 0.01]
            las = laspy.LasData(h)
            las.x, las.y, las.z = x, y, z
            las.add_extra_dim(laspy.ExtraBytesParams(name=TREE_ID_FIELD, type=np.int32))
            las[TREE_ID_FIELD] = t
            las.write(os.path.join(tmp, "raw", name))

        os.makedirs(os.path.join(tmp, "raw"))
        write("W.laz", 0.0, 300.0, 0)
        write("E.laz", 250.0, 550.0, 10)
        r = process(os.path.join(tmp, "raw"), os.path.join(tmp, "out"), make_png=False)

        il = r["id_lookup"]
        las = {f: laspy.read(os.path.join(tmp, "out", "core", f)) for f in ("W.laz", "E.laz")}
        allq = np.concatenate([np.stack([_q(l.x), _q(l.y), _q(l.z)], 1) for l in las.values()])
        n_dup = len(allq) - len(np.unique(allq, axis=0))
        seam_gid = il[("W.laz", 1)]
        checks = [
            ("seam tree W/E -> same global id", il[("W.laz", 1)] == il[("E.laz", 11)]),
            ("W-only and E-only trees distinct", len({il[("W.laz", 2)], il[("E.laz", 13)], seam_gid}) == 3),
            ("seam tree in exactly one core",
             sum(int((l.global_tree_id == seam_gid).any()) for l in las.values()) == 1),
            ("no duplicate points across outputs", n_dup == 0),
            ("no holes (all input cells present)", r["missing_cells"] == 0),
            ("seam tree complete (>= 200 pts)",
             sum(int((l.global_tree_id == seam_gid).sum()) for l in las.values()) >= 200),
        ]
        ok = True
        for d, p in checks:
            print(f"  [{'PASS' if p else 'FAIL'}] {d}")
            ok &= bool(p)
        print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
        return ok
    finally:
        is_building = orig
        shutil.rmtree(tmp, ignore_errors=True)


# ============================== CLI =======================================
def _argv(flag):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if i + 1 >= len(sys.argv):
            raise SystemExit(f"Usage: {flag} <value>")
        return sys.argv[i + 1]
    return None


if __name__ == "__main__":
    if "--cpu" in sys.argv:
        USE_GPU = False
    if "--test-buffer" in sys.argv:
        sys.exit(0 if _selftest() else 1)
    RAW_DIR = _argv("--raw") or RAW_DIR
    OUT_DIR = _argv("--out") or OUT_DIR
    smoke = int(_argv("--smoke") or 0)
    if not RAW_DIR or RAW_DIR == "CHANGE_ME" or not os.path.isdir(RAW_DIR):
        raise SystemExit(
            "Set RAW_DIR (or BUFFER_RAW_DIR) to your segmented LAS/LAZ folder, "
            "or pass --raw PATH. Defaults are CHANGE_ME on purpose."
        )
    if not OUT_DIR or OUT_DIR == "CHANGE_ME":
        raise SystemExit("Set OUT_DIR (or BUFFER_OUT_DIR) or pass --out PATH.")
    process(RAW_DIR, OUT_DIR, smoke_n=smoke)