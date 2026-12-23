"""
makinggrids.py
==============
Clip an AOI shapefile into irregular ~500–600 m CORE tiles with a mandatory
40 m buffer, then cut matching LAS/LAZ from a source folder.

Inputs
------
- SHP_PATH : AOI / treatment-unit polygons
- IN_DIR   : folder of .las/.laz covering the AOI

Outputs (under OUT_DIR)
-----------------------
- One buffered tile .laz per CORE (written at OUT_DIR root)
- qc_preview.png

How to run
----------
    python makinggrids.py --shp AOI.shp --in PATH/TO/CROPPED_OR_INTERSECTING --out PATH/TO/GRIDS
    python makinggrids.py   # uses SHP_PATH / IN_DIR / OUT_DIR in CONFIG

You MUST set those three paths. CHANGE_ME will not run.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from pyproj import CRS
from shapely.geometry import LineString, MultiPolygon, Polygon, box
from shapely.ops import split, unary_union
from shapely.validation import make_valid

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# MUST set these paths to YOUR LAS/LAZ/shapefile folders before running.
# Defaults are the placeholder CHANGE_ME on purpose — nothing will run until you replace them
# or pass CLI flags / environment variables. Do not commit real machine paths.

# ================= USER CONFIG (set these three only) =================
SHP_PATH = os.environ.get("SHP_PATH", "CHANGE_ME")  # AOI shapefile (.shp)
IN_DIR = os.environ.get("RAW_DIR", os.environ.get("IN_DIR", "CHANGE_ME"))  # input LAS/LAZ folder
OUT_DIR = os.environ.get("OUT_DIR", "CHANGE_ME")  # output folder (created if missing)

# ================= DERIVED PATHS (filled by setup_paths()) =================
LAZ_IN = ""
LAZ_OUT = ""
MERGED_LAZ = ""
MERGED_LAZ_FALLBACK = ""
PNG_PATH = ""
GPKG_PATH = ""
CORE_SHP_PATH = ""
BUFFER_SHP_PATH = ""
QC_JSON_PATH = ""
TILE_LIST_PATH = ""
PREFERRED_CRS = "EPSG:6341"  # used only if LAZ/SHP do not yield a meter CRS

# CORE size target: prefer ~500–600 m bbox width & height.
TARGET_MIN = 500.0
TARGET_MAX = 600.0
TARGET = 0.5 * (TARGET_MIN + TARGET_MAX)  # 550 m preferred mid
# Hard-ish cut threshold: split whenever either bbox axis exceeds TARGET_MAX.
CUT_IF_LONGER_THAN = TARGET_MAX
BUF = 40.0  # NON-NEGOTIABLE buffer on all sides before LAZ extract
MIN_TILE_AREA_FRAC = 0.08  # scraps below this area may merge into neighbors
MIN_TILE_AREA = MIN_TILE_AREA_FRAC * TARGET_MIN * TARGET_MIN
# Disconnected / island parts: floor only when oversized (fits-in-one-CORE -> 1 tile).
MIN_ISLAND_TILES = 3
MIN_TILE_AXIS_M = 100.0  # no CORE/LAZ with width OR height below this (absorb strips)
# Isolated dissolve specks (holes/slivers), not real units — drop, do not tile or abort.
MIN_KEEP_PART_AREA = 1000.0  # m2; drop tiny dissolve specks, not real units
# Also absorb high-aspect leftover strips (western slivers / thin upper bands)
# even when both axes are >= MIN_TILE_AXIS_M.
SKINNY_ASPECT = 0.30  # min_axis/max_axis below this => skinny strip
SKINNY_THIN_MAX_M = 250.0  # only treat as skinny if the short axis is below this

# Full end-to-end — outputs are QC PNG + tile LAZ only (no SHP/GPKG/merged).
PNG_ONLY = False
DO_LAZ_CUT = True
DO_MERGE = False  # do not write merged.laz; tile cuts stream from source LAZ
WRITE_VECTORS = False  # skip GPKG / CORE SHP / BUFFER SHP / tile list
WRITE_QC_JSON = False  # skip tile_coverage_qc.json


def setup_paths() -> None:
    """Validate user paths; derive all outputs under OUT_DIR (merged.laz inside OUT)."""
    global LAZ_IN, LAZ_OUT, MERGED_LAZ, MERGED_LAZ_FALLBACK
    global PNG_PATH, GPKG_PATH, CORE_SHP_PATH, BUFFER_SHP_PATH, QC_JSON_PATH, TILE_LIST_PATH

    missing = []
    if not str(SHP_PATH).strip():
        missing.append("SHP_PATH")
    if not str(IN_DIR).strip():
        missing.append("IN_DIR")
    if not str(OUT_DIR).strip():
        missing.append("OUT_DIR")
    if missing:
        raise SystemExit(
            "Set SHP_PATH, IN_DIR, OUT_DIR only. Missing: " + ", ".join(missing)
        )

    out = Path(OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    LAZ_IN = str(IN_DIR)
    # Cut LAZ go directly under OUT_DIR (lazintogrids) — not a tiles/ subfolder
    LAZ_OUT = str(out)
    MERGED_LAZ = str(out / "merged.laz")
    MERGED_LAZ_FALLBACK = ""  # no separate merged path; only OUT/merged.laz
    PNG_PATH = str(out / "qc_preview.png")
    GPKG_PATH = str(out / "grid.gpkg")
    CORE_SHP_PATH = str(out / "grid_core.shp")
    BUFFER_SHP_PATH = str(out / "grid_buffer40.shp")
    QC_JSON_PATH = str(out / "tile_coverage_qc.json")
    TILE_LIST_PATH = str(out / "tile_core_list.txt")

    # Drop leftover vector/sidecar outputs so OUT_DIR stays *.laz + *.png
    if not WRITE_VECTORS:
        for name in (
            "grid.gpkg",
            "grid_core.shp",
            "grid_core.shx",
            "grid_core.dbf",
            "grid_core.prj",
            "grid_core.cpg",
            "grid_buffer40.shp",
            "grid_buffer40.shx",
            "grid_buffer40.dbf",
            "grid_buffer40.prj",
            "grid_buffer40.cpg",
            "tile_core_list.txt",
            "tile_coverage_qc.json",
            "qc_preview.png",  # refreshed below
        ):
            fp = out / name
            if fp.exists() and name != "qc_preview.png":
                try:
                    fp.unlink()
                except OSError:
                    pass
    if not DO_MERGE:
        for name in ("merged.laz", "merged.las"):
            fp = out / name
            if fp.exists():
                try:
                    fp.unlink()
                except OSError:
                    pass


@dataclass
class Tile:
    tile_id: str
    geom: Polygon
    part_id: int = 0
    area_m2: float = 0.0
    meta: dict = field(default_factory=dict)

    @property
    def core_geom(self) -> Polygon:
        return self.geom

    @property
    def buffer_geom(self):
        """Processing geometry: ALWAYS core.buffer(BUF)."""
        return make_valid(self.geom.buffer(BUF))

    @property
    def x0(self) -> float:
        return float(self.geom.bounds[0])

    @property
    def y0(self) -> float:
        return float(self.geom.bounds[1])


def _as_polygons(geom) -> list[Polygon]:
    """Explode any geometry into valid Polygon pieces (holes preserved per poly)."""
    if geom is None or geom.is_empty:
        return []
    g = make_valid(geom)
    if g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g] if not g.is_empty else []
    if isinstance(g, MultiPolygon):
        return [p for p in g.geoms if not p.is_empty and isinstance(p, Polygon)]
    out: list[Polygon] = []
    if hasattr(g, "geoms"):
        for sub in g.geoms:
            out.extend(_as_polygons(sub))
    return out


def _crs_is_projected_meters(crs: CRS) -> tuple[bool, str]:
    if crs is None or crs.is_geographic:
        return False, "geographic (lat/lon) - cannot do meter math"
    try:
        ax = crs.axis_info[0] if crs.axis_info else None
        unit = (ax.unit_name or "").lower() if ax else ""
        if "metr" in unit or unit in ("m", "metre", "meter", "metres", "meters"):
            return True, f"projected, units={unit or 'metre'}"
        return False, f"projected but units are not meters ({unit or 'unknown'})"
    except Exception as e:
        return False, f"could not inspect units: {e}"


def _laz_files(folder: str) -> list[Path]:
    """List .las/.laz via os.listdir (Path.glob/exists is unreliable on UNC)."""
    p = Path(folder)
    try:
        names = os.listdir(folder)
    except OSError:
        if not p.exists():
            return []
        try:
            names = [x.name for x in p.iterdir()]
        except OSError:
            return []
    seen: set[str] = set()
    out: list[Path] = []
    for name in names:
        name_l = name.lower()
        if not name_l.endswith((".laz", ".las")):
            continue
        if name_l.startswith("merged_") or name_l in ("merged.laz", "merged.las"):
            continue
        fp = p / name
        key = str(fp).lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(fp)
    return sorted(out, key=lambda x: x.name.lower())


def _is_unc_path(path: Path | str) -> bool:
    s = str(path)
    return s.startswith("\\\\") or s.startswith("//")


def _copy_unc_to_temp(fp: Path) -> tuple[Path, Path | None]:
    """
    laspy.read of LAS/LAZ on UNC often fails (short reads / readinto).
    croplazfiles.py copies locally first; do the same here.
    Returns (path_to_read, temp_to_delete_or_None).
    """
    import shutil
    import tempfile

    if not _is_unc_path(fp):
        return fp, None
    suffix = fp.suffix if fp.suffix else ".las"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.close()
    dest = Path(tmp.name)
    shutil.copy2(fp, dest)
    return dest, dest


def peek_laz_crs(laz_dir: str) -> str | None:
    try:
        import laspy
    except ImportError:
        print("  (laspy not available - cannot peek LAZ CRS)")
        return None

    files = _laz_files(laz_dir)
    if not files:
        print(f"  (no LAZ files in {laz_dir})")
        return None

    fp = files[0]
    try:
        with laspy.open(fp) as reader:
            hdr = reader.header
            crs = None
            if hasattr(hdr, "parse_crs"):
                crs = hdr.parse_crs()
            if crs is None and hasattr(hdr, "crs"):
                crs = hdr.crs
            if crs is not None:
                c = CRS.from_user_input(crs)
                epsg = c.to_epsg()
                label = f"EPSG:{epsg}" if epsg else c.to_string()
                print(f"  LAZ sample: {fp.name}")
                print(f"  LAZ CRS: {label}")
                return f"EPSG:{epsg}" if epsg else c.to_wkt()
            print(f"  LAZ sample {fp.name}: no CRS in header")
            return None
    except Exception as e:
        print(f"  LAZ CRS peek failed on {fp.name}: {e}")
        return None


def resolve_working_crs(shp_crs: CRS, laz_crs_str: str | None) -> CRS:
    ok_shp, reason_shp = _crs_is_projected_meters(shp_crs)
    print(f"  SHP CRS: {shp_crs.to_string()}")
    print(f"  SHP CRS check: {'OK' if ok_shp else 'NEED REPROJECT'} - {reason_shp}")

    candidates: list[tuple[str, CRS]] = []
    if laz_crs_str:
        try:
            c = CRS.from_user_input(laz_crs_str)
            ok, reason = _crs_is_projected_meters(c)
            print(f"  LAZ CRS check: {'OK' if ok else 'REJECT'} - {reason}")
            if ok:
                candidates.append(("LAZ", c))
        except Exception as e:
            print(f"  LAZ CRS parse failed: {e}")

    pref = CRS.from_user_input(PREFERRED_CRS)
    ok_p, reason_p = _crs_is_projected_meters(pref)
    print(f"  Preferred {PREFERRED_CRS}: {'OK' if ok_p else 'REJECT'} - {reason_p}")
    if ok_p:
        candidates.append((PREFERRED_CRS, pref))

    if ok_shp:
        candidates.append(("SHP", shp_crs))

    if not candidates:
        raise RuntimeError(
            "No projected meter CRS available. Reproject SHP to a UTM/meter CRS before tiling."
        )

    name, chosen = candidates[0]
    print(f"  Working CRS selected: {name} -> {chosen.to_string()}")
    return chosen


def _count_holes(geom) -> int:
    n = 0
    for p in _as_polygons(geom):
        n += len(p.interiors)
    return n


def load_project_geometry(shp_path: str, working_crs: CRS):
    """
    Load ANY SHP: multipart, islands, holes, C-shapes.
    Dissolve to project footprint while preserving holes / gap-separated parts.
    """
    gdf = gpd.read_file(shp_path)
    if gdf.crs is None:
        raise RuntimeError(f"Shapefile has no CRS: {shp_path}")
    src = CRS.from_user_input(gdf.crs)
    src_epsg = src.to_epsg()
    work_epsg = working_crs.to_epsg()
    if src_epsg is not None and work_epsg is not None:
        same = src_epsg == work_epsg
    else:
        same = src == working_crs
    if not same:
        print(f"  Reprojecting SHP {src.to_string()} -> {working_crs.to_string()}")
        gdf = gdf.to_crs(working_crs)
    else:
        gdf = gdf.set_crs(working_crs, allow_override=True)
        print("  SHP already in working CRS (no reprojection)")

    parts = [make_valid(g) for g in gdf.geometry if g is not None and not g.is_empty]
    project_land = make_valid(unary_union(parts))
    if project_land.is_empty:
        raise RuntimeError("Project geometry is empty after dissolve")
    n_holes = _count_holes(project_land)
    n_parts = len(_as_polygons(project_land))
    print(f"  project_land type={project_land.geom_type}  area={project_land.area:.3f} m2")
    print(f"  project_land parts={n_parts}  holes={n_holes}")
    return project_land, gdf.crs


def _split_by_hline(geom, y: float):
    minx, miny, maxx, maxy = geom.bounds
    if not (miny < y < maxy):
        return [geom]
    pad = max(maxx - minx, 10.0) + 100.0
    cutter = LineString([(minx - pad, y), (maxx + pad, y)])
    try:
        pieces = split(geom, cutter)
        out = [make_valid(p) for p in pieces.geoms if not p.is_empty]
        return out if out else [geom]
    except Exception:
        top = make_valid(geom.intersection(box(minx - 1, y, maxx + 1, maxy + 1)))
        bot = make_valid(geom.intersection(box(minx - 1, miny - 1, maxx + 1, y)))
        return [g for g in (bot, top) if g is not None and not g.is_empty]


def _split_by_vline(geom, x: float):
    minx, miny, maxx, maxy = geom.bounds
    if not (minx < x < maxx):
        return [geom]
    pad = max(maxy - miny, 10.0) + 100.0
    cutter = LineString([(x, miny - pad), (x, maxy + pad)])
    try:
        pieces = split(geom, cutter)
        out = [make_valid(p) for p in pieces.geoms if not p.is_empty]
        return out if out else [geom]
    except Exception:
        left = make_valid(geom.intersection(box(minx - 1, miny - 1, x, maxy + 1)))
        right = make_valid(geom.intersection(box(x, miny - 1, maxx + 1, maxy + 1)))
        return [g for g in (left, right) if g is not None and not g.is_empty]


def _explode_polys(geom) -> list[Polygon]:
    return [p for p in _as_polygons(geom) if p.area > 1.0]


def _bbox_wh(poly: Polygon) -> tuple[float, float]:
    minx, miny, maxx, maxy = poly.bounds
    return float(maxx - minx), float(maxy - miny)


def _n_slices_for_length(length: float) -> int:
    """
    Choose how many bands along an axis so each piece is ~TARGET_MIN–TARGET_MAX.
    Always >=2 when length > TARGET_MAX.
    """
    if length <= TARGET_MAX:
        return 1
    # Minimum slices so no piece exceeds TARGET_MAX
    n_ceil = max(2, int(math.ceil(length / TARGET_MAX)))
    # Prefer mid-target (~550 m) when that still stays <= TARGET_MAX
    n_mid = max(2, int(round(length / max(TARGET, 1.0))))
    best = n_ceil
    best_score = None
    for n in sorted({n_ceil, n_mid, n_ceil + 1, max(2, n_mid - 1)}):
        if n < 2:
            continue
        piece = length / n
        # Prefer piece size inside [TARGET_MIN, TARGET_MAX]; penalize oversize hard
        if piece > TARGET_MAX + 1e-6:
            continue
        if TARGET_MIN <= piece <= TARGET_MAX:
            score = abs(piece - TARGET)
        elif piece < TARGET_MIN:
            score = 1000.0 + (TARGET_MIN - piece)  # thinner leftover OK but less preferred
        else:
            score = 5000.0 + piece
        if best_score is None or score < best_score:
            best_score = score
            best = n
    return best


def _choose_band_ys(part: Polygon, target: float) -> list[float]:
    """Horizontal cut Ys aiming for ~500–600 m bands."""
    minx, miny, maxx, maxy = part.bounds
    h = maxy - miny
    n = _n_slices_for_length(h)
    if n <= 1:
        return []
    step = h / n
    ys = []
    for i in range(1, n):
        y = miny + i * step
        probe = LineString([(minx - 10, y), (maxx + 10, y)])
        if part.intersects(probe):
            ys.append(y)
    return ys


def _choose_vert_xs(piece: Polygon, target: float) -> list[float]:
    """Vertical cut Xs aiming for ~500–600 m bands."""
    minx, miny, maxx, maxy = piece.bounds
    w = maxx - minx
    n = _n_slices_for_length(w)
    if n <= 1:
        return []
    step = w / n
    xs = []
    for i in range(1, n):
        x = minx + i * step
        probe = LineString([(x, miny - 10), (x, maxy + 10)])
        if piece.intersects(probe):
            xs.append(x)
    return xs


def _recursive_cut(geom, target: float, depth: int = 0) -> list[Polygon]:
    """
    Recursively cut land with H/V strokes aiming for CORE bbox ~500–600 m.
    Hard-ish stop only when max(w, h) <= TARGET_MAX.
    Result pieces are land-clipped irregular polygons (any shape).
    """
    polys = _explode_polys(geom)
    out: list[Polygon] = []
    for poly in polys:
        if poly.area < MIN_TILE_AREA * 0.35:
            out.append(poly)
            continue
        w, h = _bbox_wh(poly)
        if depth > 18:
            out.append(poly)
            continue
        # Hard-ish cap: keep cutting while either axis exceeds TARGET_MAX
        if max(w, h) <= TARGET_MAX + 1e-6:
            out.append(poly)
            continue

        # Prefer vertical cuts when axes are similar so we keep column continuity
        # and avoid skinny horizontal leftover bands ("upper cut" scraps).
        cut_horizontal = h > TARGET_MAX and h > w * 1.15
        if cut_horizontal:
            ys = _choose_band_ys(poly, target)
            if not ys:
                # Fallback: single mid cut
                ys = [0.5 * (poly.bounds[1] + poly.bounds[3])]
            pieces = [poly]
            for y in ys:
                nxt: list[Polygon] = []
                for p in pieces:
                    for g in _split_by_hline(p, y):
                        nxt.extend(_explode_polys(g))
                pieces = nxt or pieces
            if len(pieces) <= 1:
                # Try the other axis as fallback
                xs = _choose_vert_xs(poly, target)
                if xs:
                    pieces = [poly]
                    for x in xs:
                        nxt = []
                        for p in pieces:
                            for g in _split_by_vline(p, x):
                                nxt.extend(_explode_polys(g))
                        pieces = nxt or pieces
            if len(pieces) <= 1:
                out.append(poly)
                continue
            for p in pieces:
                out.extend(_recursive_cut(p, target, depth + 1))
        else:
            xs = _choose_vert_xs(poly, target)
            if not xs:
                xs = [0.5 * (poly.bounds[0] + poly.bounds[2])]
            pieces = [poly]
            for x in xs:
                nxt: list[Polygon] = []
                for p in pieces:
                    for g in _split_by_vline(p, x):
                        nxt.extend(_explode_polys(g))
                pieces = nxt or pieces
            if len(pieces) <= 1:
                ys = _choose_band_ys(poly, target)
                if ys:
                    pieces = [poly]
                    for y in ys:
                        nxt = []
                        for p in pieces:
                            for g in _split_by_hline(p, y):
                                nxt.extend(_explode_polys(g))
                        pieces = nxt or pieces
            if len(pieces) <= 1:
                out.append(poly)
                continue
            for p in pieces:
                out.extend(_recursive_cut(p, target, depth + 1))
    return out


def _merge_ok(a: Polygon, b: Polygon, max_side: float = TARGET_MAX) -> bool:
    """Allow merge only if union bbox stays within max_side on both axes."""
    merged = make_valid(unary_union([a, b]))
    if merged is None or merged.is_empty:
        return False
    # If merge reconnects gap-separated pieces into MultiPolygon, reject
    polys = _explode_polys(merged)
    if len(polys) != 1:
        # Still allow if largest piece absorbs most area and stays in cap
        polys.sort(key=lambda p: -p.area)
        w, h = _bbox_wh(polys[0])
        return max(w, h) <= max_side + 1e-6 and polys[0].area >= 0.85 * (a.area + b.area)
    w, h = _bbox_wh(polys[0])
    return max(w, h) <= max_side + 1e-6


def _merge_scraps(
    pieces: list[Polygon],
    min_area: float,
    max_side: float = TARGET_MAX,
) -> list[Polygon]:
    """
    Merge undersized scraps into nearest neighbor ONLY if result stays <= max_side.
    Otherwise keep thinner leftovers as their own tip tiles.
    """
    if not pieces:
        return []
    pieces = [make_valid(p) for p in pieces if p is not None and not p.is_empty]
    big = [p for p in pieces if p.area >= min_area]
    small = [p for p in pieces if p.area < min_area]
    leftovers: list[Polygon] = []
    if not big:
        return pieces
    for s in small:
        candidates = []
        for i, b in enumerate(big):
            shared = s.boundary.intersection(b.boundary).length
            dist = s.centroid.distance(b.centroid)
            candidates.append(((-shared, dist), i))
        candidates.sort(key=lambda t: t[0])
        merged_ok = False
        for _, best_i in candidates:
            if not _merge_ok(big[best_i], s, max_side=max_side):
                continue
            merged = make_valid(unary_union([big[best_i], s]))
            polys = _explode_polys(merged)
            if not polys:
                continue
            polys.sort(key=lambda p: -p.area)
            w, h = _bbox_wh(polys[0])
            if max(w, h) > max_side + 1e-6:
                continue
            big[best_i] = polys[0]
            for extra in polys[1:]:
                if extra.area >= min_area:
                    big.append(extra)
                else:
                    leftovers.append(extra)
            merged_ok = True
            break
        if not merged_ok:
            # Tip leftover: keep as its own piece (may be < TARGET_MIN)
            leftovers.append(s)
    return big + leftovers


def _axis_too_small(poly: Polygon, min_axis: float = MIN_TILE_AXIS_M) -> bool:
    w, h = _bbox_wh(poly)
    return w < min_axis or h < min_axis


def _is_skinny_strip(
    poly: Polygon,
    min_axis: float = MIN_TILE_AXIS_M,
    skinny_aspect: float = SKINNY_ASPECT,
    skinny_thin_max: float = SKINNY_THIN_MAX_M,
) -> bool:
    """
    True for absolute thin strips (<min_axis) OR high-aspect leftovers
    (e.g. western sliver / thin upper band) even when both axes >= min_axis.
    Also catches small tip scraps (short axis < 200 m and modest area).
    """
    w, h = _bbox_wh(poly)
    if w < min_axis or h < min_axis:
        return True
    short, long = min(w, h), max(w, h)
    if long <= 0:
        return True
    if (short / long) < skinny_aspect and short < skinny_thin_max:
        return True
    # Small leftover coastal/corner tip (thin scrap polygons)
    if short < 200.0 and float(poly.area) < 1.25 * MIN_TILE_AREA:
        return True
    return False


def _force_absorb_thin(
    pieces: list[Polygon],
    min_axis: float = MIN_TILE_AXIS_M,
) -> list[Polygon]:
    """
    MERGE/ABSORB thin or skinny leftover strips into nearest/largest adjacent
    neighbor. Catches W/H < min_axis and high-aspect scraps (western slivers,
    thin upper bands). Ignores TARGET_MAX so strips never ship as CORE/LAZ.
    Same-part call site only; hard-fail later if a thin piece has no neighbor.
    """
    pieces = [make_valid(p) for p in pieces if p is not None and not p.is_empty]
    pieces = [p for p in pieces if not p.is_empty]
    if len(pieces) <= 1:
        return pieces

    n_before = len(pieces)
    n_thin_before = sum(1 for p in pieces if _is_skinny_strip(p, min_axis))
    guard = 0
    while guard < 200:
        guard += 1
        thin_idxs = [i for i, p in enumerate(pieces) if _is_skinny_strip(p, min_axis)]
        if not thin_idxs:
            break
        # Thinnest / smallest first
        thin_idxs.sort(key=lambda i: (min(_bbox_wh(pieces[i])), pieces[i].area))
        merged_any = False
        for i in thin_idxs:
            scrap = pieces[i]
            others = [j for j in range(len(pieces)) if j != i]
            if not others:
                break
            # Prefer shared edge, then nearer centroid, then larger neighbor
            others.sort(
                key=lambda j: (
                    -scrap.boundary.intersection(pieces[j].boundary).length,
                    scrap.centroid.distance(pieces[j].centroid),
                    -pieces[j].area,
                )
            )
            for j in others:
                merged = make_valid(unary_union([pieces[j], scrap]))
                polys = _explode_polys(merged)
                if not polys:
                    continue
                polys.sort(key=lambda p: -p.area)
                new_pieces: list[Polygon] = []
                for k, p in enumerate(pieces):
                    if k == i:
                        continue
                    if k == j:
                        new_pieces.append(polys[0])
                    else:
                        new_pieces.append(p)
                for extra in polys[1:]:
                    if extra is not None and not extra.is_empty:
                        new_pieces.append(extra)
                pieces = [p for p in new_pieces if p is not None and not p.is_empty]
                merged_any = True
                break
            if merged_any:
                break
        if not merged_any:
            break

    n_thin_after = sum(1 for p in pieces if _is_skinny_strip(p, min_axis))
    if n_thin_before or len(pieces) != n_before:
        print(
            f"    absorb_thin/skinny(<{min_axis:.0f}m or aspect<{SKINNY_ASPECT}): "
            f"{n_before} -> {len(pieces)} tiles  "
            f"(thin {n_thin_before} -> {n_thin_after})"
        )
    return pieces


def _min_tiles_for_island(part: Polygon) -> int:
    """
    1 if island can reasonably be one CORE tile; else MIN_ISLAND_TILES floor.
    Fits both axes under TARGET_MAX, OR only moderately long on one axis
    (small elongated leftover islands — do not force 3).
    """
    bw, bh = _bbox_wh(part)
    if max(bw, bh) <= TARGET_MAX + 1e-6:
        return 1
    # One axis already <= TARGET_MAX and the other is at most ~2 tiles long:
    # keep as a single island tile rather than forcing MIN_ISLAND_TILES.
    if min(bw, bh) <= TARGET_MAX + 1e-6 and max(bw, bh) <= 2.0 * TARGET_MAX + 1e-6:
        return 1
    return MIN_ISLAND_TILES


def _force_min_tiles(part: Polygon, pieces: list[Polygon], n_min: int) -> list[Polygon]:
    """
    Ensure an island / disconnected part yields at least n_min irregular pieces.
    Repeatedly bisect the largest remaining piece (prefer longer bbox axis).
    """
    pieces = [make_valid(p) for p in pieces if p is not None and not p.is_empty]
    if not pieces:
        pieces = [part]
    guard = 0
    while len(pieces) < n_min and guard < 40:
        guard += 1
        pieces.sort(key=lambda p: -p.area)
        target = pieces[0]
        w, h = _bbox_wh(target)
        if max(w, h) < 5.0 or target.area < 50.0:
            break
        new_pieces: list[Polygon] = []
        # Prefer cutting the longer axis; try both if needed
        attempts = []
        if h >= w:
            attempts = ["h", "v"]
        else:
            attempts = ["v", "h"]
        for axis in attempts:
            if axis == "h":
                # Prefer ~equal area / mid; also try 1/3 and 2/3 for 3-way feel
                ys = [
                    target.bounds[1] + h / 3.0,
                    0.5 * (target.bounds[1] + target.bounds[3]),
                    target.bounds[1] + 2.0 * h / 3.0,
                ]
                # Pick first cut that actually splits
                for y in ys:
                    trial: list[Polygon] = []
                    for g in _split_by_hline(target, y):
                        trial.extend(_explode_polys(g))
                    if len(trial) >= 2:
                        new_pieces = trial
                        break
            else:
                xs = [
                    target.bounds[0] + w / 3.0,
                    0.5 * (target.bounds[0] + target.bounds[2]),
                    target.bounds[0] + 2.0 * w / 3.0,
                ]
                for x in xs:
                    trial = []
                    for g in _split_by_vline(target, x):
                        trial.extend(_explode_polys(g))
                    if len(trial) >= 2:
                        new_pieces = trial
                        break
            if len(new_pieces) >= 2:
                break
        if len(new_pieces) < 2:
            break
        pieces = new_pieces + pieces[1:]
    # Clip back to part and drop empties
    cleaned: list[Polygon] = []
    for g in pieces:
        g2 = make_valid(g.intersection(part))
        cleaned.extend(_explode_polys(g2))
    return cleaned if cleaned else [part]


def _size_reason(w: float, h: float) -> str | None:
    """Return reason string if tile is outside [TARGET_MIN, TARGET_MAX] on either axis."""
    reasons = []
    if w > TARGET_MAX + 1e-6 or h > TARGET_MAX + 1e-6:
        reasons.append(f"OVERSIZE max_axis={max(w, h):.1f}>{TARGET_MAX:.0f}")
    if w < TARGET_MIN - 1e-6 or h < TARGET_MIN - 1e-6:
        # Distinguish tip leftover vs land-limited thin strip
        if min(w, h) < TARGET_MIN:
            reasons.append(f"TIP/thin leftover min_axis={min(w, h):.1f}<{TARGET_MIN:.0f}")
        else:
            reasons.append(f"under TARGET_MIN on one axis W={w:.1f} H={h:.1f}")
    return "; ".join(reasons) if reasons else None


def partition_like_drawings(project_land) -> tuple[list[Tile], dict]:
    """
    Partition ANY project land into irregular polygonal tiles:
      - explode gap-separated / island parts
      - H/V cuts targeting CORE bbox ~500–600 m (split if either axis > 600)
      - merge tiny scraps only if result stays <= 600 m
      - disconnected islands: 1 tile if they fit in one CORE; else >= MIN_ISLAND_TILES
      - tile = land polygon piece (not a forced square)
    """
    parts_all = sorted(_as_polygons(project_land), key=lambda p: -p.area)
    parts: list[Polygon] = []
    for p in parts_all:
        bw, bh = _bbox_wh(p)
        if float(p.area) < MIN_KEEP_PART_AREA or max(bw, bh) < MIN_TILE_AXIS_M:
            print(
                f"  drop speck island area={p.area:.0f} m2  "
                f"W={bw:.1f} H={bh:.1f}  (not a unit)"
            )
            continue
        parts.append(p)
    print(f"  land parts (gap-separated / islands): {len(parts)}  "
          f"(dropped {len(parts_all) - len(parts)} specks)")
    print(
        f"  TARGET_MIN={TARGET_MIN:.0f}  TARGET={TARGET:.0f}  "
        f"TARGET_MAX={TARGET_MAX:.0f}  cut_if_longer_than={CUT_IF_LONGER_THAN:.0f} m"
    )
    print(f"  BUF={BUF:.0f} m (mandatory on every tile)")
    print(f"  MIN_ISLAND_TILES={MIN_ISLAND_TILES} (only when island oversized)")
    raw: list[tuple[int, Polygon]] = []
    part_tile_counts: dict[int, int] = {}
    part_island_mins: dict[int, int] = {}
    for pi, part in enumerate(parts):
        bw, bh = _bbox_wh(part)
        is_island = pi > 0  # non-main gap-separated parts
        island_min = _min_tiles_for_island(part) if is_island else 1
        if is_island:
            part_island_mins[pi] = island_min
        print(
            f"  part {pi}: area={part.area:.0f}  "
            f"w={bw:.0f}  h={bh:.0f}  holes={len(part.interiors)}"
            f"{'  [ISLAND]' if is_island else '  [MAIN]'}"
            + (f"  min_tiles={island_min}" if is_island else "")
        )
        # Fits in one CORE: keep as single tile (main or small island).
        # Small islands with island_min==1 stay whole even if one axis is mildly over.
        if max(bw, bh) <= TARGET_MAX + 1e-6 and part.area >= MIN_TILE_AREA * 0.25:
            cleaned = [part]
        elif is_island and island_min == 1:
            cleaned = [part]
            print("    island treated as single piece — keeping as 1 tile (not forcing 3)")
        else:
            cut = _recursive_cut(part, TARGET)
            cut = _merge_scraps(cut, MIN_TILE_AREA, max_side=TARGET_MAX)
            cleaned = []
            for g in cut:
                g2 = make_valid(g.intersection(part))
                for p in _explode_polys(g2):
                    if p.area >= MIN_TILE_AREA * 0.15:
                        cleaned.append(p)
            cleaned = _merge_scraps(cleaned, MIN_TILE_AREA, max_side=TARGET_MAX)
            if not cleaned and part.area > 1.0:
                cleaned = [part]

        if is_island and island_min > 1 and len(cleaned) < island_min:
            print(
                f"    island has {len(cleaned)} tile(s) — forcing >= {island_min}"
            )
            cleaned = _force_min_tiles(part, cleaned, island_min)
            # Re-apply size cuts on any piece that is still > TARGET_MAX
            forced: list[Polygon] = []
            for g in cleaned:
                w, h = _bbox_wh(g)
                if max(w, h) > TARGET_MAX + 1e-6:
                    forced.extend(_recursive_cut(g, TARGET))
                else:
                    forced.append(g)
            cleaned = []
            for g in forced:
                g2 = make_valid(g.intersection(part))
                cleaned.extend(_explode_polys(g2))
            if len(cleaned) < island_min:
                cleaned = _force_min_tiles(part, cleaned, island_min)

        # Final pass: split any remaining oversize on main land too
        # (skip for single-tile islands we intentionally kept whole)
        if not (is_island and island_min == 1 and len(cleaned) == 1):
            final: list[Polygon] = []
            for g in cleaned:
                w, h = _bbox_wh(g)
                if max(w, h) > TARGET_MAX + 1e-6:
                    more = _recursive_cut(g, TARGET)
                    more = _merge_scraps(more, MIN_TILE_AREA, max_side=TARGET_MAX)
                    for m in more:
                        m2 = make_valid(m.intersection(part))
                        final.extend(_explode_polys(m2))
                else:
                    final.append(g)
            cleaned = final if final else cleaned

            if is_island and island_min > 1 and len(cleaned) < island_min:
                cleaned = _force_min_tiles(part, cleaned, island_min)

        # No CORE axis < 100 m / no skinny leftover strips: absorb into neighbor
        cleaned = _force_absorb_thin(cleaned, min_axis=MIN_TILE_AXIS_M)

        print(f"    -> {len(cleaned)} tiles")
        part_tile_counts[pi] = len(cleaned)
        for g in cleaned:
            raw.append((pi, g))

    raw.sort(key=lambda t: (t[1].bounds[1], t[1].bounds[0]))
    tiles: list[Tile] = []
    outside: list[dict] = []
    for i, (pi, g) in enumerate(raw, start=1):
        bx = g.bounds
        w = float(bx[2] - bx[0])
        h = float(bx[3] - bx[1])
        reason = _size_reason(w, h)
        meta = {
            "width_m": w,
            "height_m": h,
            "buffer_m": BUF,
            "in_target": reason is None,
            "size_note": reason or "OK 500-600",
        }
        if reason:
            outside.append({"tile_id": f"TILE_{i:04d}", "part_id": pi, "w": w, "h": h, "reason": reason})
        tiles.append(
            Tile(
                tile_id=f"TILE_{i:04d}",
                geom=g,
                part_id=pi,
                area_m2=float(g.area),
                meta=meta,
            )
        )

    areas = [t.area_m2 for t in tiles]
    widths = [t.meta["width_m"] for t in tiles]
    heights = [t.meta["height_m"] for t in tiles]
    n_main = sum(1 for t in tiles if t.part_id == 0)
    n_island = sum(1 for t in tiles if t.part_id != 0)
    n_in = sum(1 for t in tiles if t.meta.get("in_target"))
    info = {
        "n_parts": len(parts),
        "n_tiles": len(tiles),
        "n_main_tiles": n_main,
        "n_island_tiles": n_island,
        "part_tile_counts": part_tile_counts,
        "target_min_m": TARGET_MIN,
        "target_m": TARGET,
        "target_max_m": TARGET_MAX,
        "cut_if_longer_than_m": CUT_IF_LONGER_THAN,
        "buffer_m": BUF,
        "min_tile_area": MIN_TILE_AREA,
        "min_island_tiles": MIN_ISLAND_TILES,
        "area_min": min(areas) if areas else None,
        "area_max": max(areas) if areas else None,
        "width_min": min(widths) if widths else None,
        "width_max": max(widths) if widths else None,
        "height_min": min(heights) if heights else None,
        "height_max": max(heights) if heights else None,
        "n_in_500_600": n_in,
        "n_outside_500_600": len(outside),
        "outside_tiles": outside,
    }
    print(f"  total tiles: {len(tiles)}  (main={n_main}  island/other={n_island})")
    if areas:
        print(
            f"  tile area m2: min={min(areas):.0f} max={max(areas):.0f} "
            f"median={sorted(areas)[len(areas)//2]:.0f}"
        )
        print(
            f"  tile bbox W/H: "
            f"W[{min(widths):.0f},{max(widths):.0f}] "
            f"H[{min(heights):.0f},{max(heights):.0f}]"
        )
        print(
            f"  tiles in [{TARGET_MIN:.0f},{TARGET_MAX:.0f}] both axes: "
            f"{n_in}/{len(tiles)}"
        )
        n_over = sum(1 for w, h in zip(widths, heights) if max(w, h) > TARGET_MAX + 1e-6)
        n_under = sum(1 for w, h in zip(widths, heights) if min(w, h) < TARGET_MIN - 1e-6)
        print(f"  oversize (axis>{TARGET_MAX:.0f}): {n_over}  tip/thin (axis<{TARGET_MIN:.0f}): {n_under}")
        if outside:
            print("  tiles outside 500-600:")
            for o in outside:
                print(
                    f"    {o['tile_id']} part={o['part_id']} "
                    f"W={o['w']:.1f} H={o['h']:.1f}  {o['reason']}"
                )
    for pi, cnt in part_tile_counts.items():
        if pi > 0:
            need = part_island_mins.get(pi, MIN_ISLAND_TILES)
            if cnt < need:
                print(
                    f"  WARNING: island part {pi} has only {cnt} tiles "
                    f"(need >= {need})"
                )
    # Isolated specks have no neighbor to absorb — drop them, do not abort.
    kept: list[Tile] = []
    dropped_small: list[str] = []
    for t in tiles:
        if t.meta["width_m"] < MIN_TILE_AXIS_M or t.meta["height_m"] < MIN_TILE_AXIS_M:
            dropped_small.append(
                f"{t.tile_id} W={t.meta['width_m']:.1f} H={t.meta['height_m']:.1f}"
            )
            continue
        kept.append(t)
    if dropped_small:
        print(
            f"  dropped {len(dropped_small)} isolated tiles "
            f"< {MIN_TILE_AXIS_M:.0f} m (no neighbor): "
            + "; ".join(dropped_small)
        )
        tiles = []
        outside = []
        for i, t in enumerate(kept, start=1):
            t.tile_id = f"TILE_{i:04d}"
            w, h = t.meta["width_m"], t.meta["height_m"]
            reason = _size_reason(w, h)
            t.meta["in_target"] = reason is None
            t.meta["size_note"] = reason or "OK 500-600"
            if reason:
                outside.append(
                    {"tile_id": t.tile_id, "part_id": t.part_id, "w": w, "h": h, "reason": reason}
                )
            tiles.append(t)
        info["n_tiles"] = len(tiles)
        info["n_main_tiles"] = sum(1 for t in tiles if t.part_id == 0)
        info["n_island_tiles"] = sum(1 for t in tiles if t.part_id != 0)
        info["n_in_500_600"] = sum(1 for t in tiles if t.meta.get("in_target"))
        info["n_outside_500_600"] = len(outside)
        info["outside_tiles"] = outside
        if tiles:
            info["area_min"] = min(t.area_m2 for t in tiles)
            info["area_max"] = max(t.area_m2 for t in tiles)
            info["width_min"] = min(t.meta["width_m"] for t in tiles)
            info["width_max"] = max(t.meta["width_m"] for t in tiles)
            info["height_min"] = min(t.meta["height_m"] for t in tiles)
            info["height_max"] = max(t.meta["height_m"] for t in tiles)
    return tiles, info


def _remove_shapefile(shp_path: str | None) -> None:
    """Remove a shapefile sidecar set. No-op if path is empty/invalid."""
    if not shp_path or not str(shp_path).strip():
        return
    p = Path(str(shp_path).strip())
    # Path("") -> ".", Path(".") -> name ""; with_suffix then raises ValueError
    if not p.name or p.name in (".", ".."):
        print(f"  skip remove shapefile: invalid path {shp_path!r}")
        return
    stem = p.with_suffix("")
    if not stem.name:
        print(f"  skip remove shapefile: empty stem for {shp_path!r}")
        return
    for ext in (".shp", ".shx", ".dbf", ".prj", ".cpg", ".shp.xml", ".sbn", ".sbx"):
        side = Path(str(stem) + ext)
        if side.exists():
            try:
                side.unlink()
            except OSError as e:
                print(f"  could not remove {side.name}: {e}")


def _resolve_out_shp(path: str | None, default_name: str, fallback_global: str = "") -> str:
    """Build a valid .shp path under OUT_DIR. Never returns '' or '.'."""
    candidate = (path or "").strip() or (fallback_global or "").strip()
    if not candidate:
        out = Path(OUT_DIR) if str(OUT_DIR).strip() else Path.cwd()
        return str(out / default_name)
    p = Path(candidate)
    if not p.name or p.name in (".", "..") or p.suffix.lower() != ".shp":
        out = Path(OUT_DIR) if str(OUT_DIR).strip() else Path.cwd()
        return str(out / default_name)
    return str(p)


def write_grid_layers(
    tiles: list[Tile],
    crs,
    gpkg_path: str,
    core_shp_path: str | None = None,
    buffer_shp_path: str | None = None,
) -> None:
    """Write polygonal cores + buffered extracts (buffer ALWAYS = BUF).

    SHP defaults must not bind at import time (CORE_SHP_PATH starts as "").
    Resolve under OUT_DIR via setup_paths() globals when args are omitted.
    """
    # Resolve at call time — default-arg capture of "" caused Path('.').with_suffix crash
    core_shp_path = _resolve_out_shp(core_shp_path, "grid_core.shp", CORE_SHP_PATH)
    if buffer_shp_path is None:
        buffer_shp_path = _resolve_out_shp(None, "grid_buffer40.shp", BUFFER_SHP_PATH)
    elif str(buffer_shp_path).strip():
        buffer_shp_path = _resolve_out_shp(buffer_shp_path, "grid_buffer40.shp", BUFFER_SHP_PATH)
    else:
        buffer_shp_path = None

    # Verify every tile has buffer
    for t in tiles:
        bg = t.buffer_geom
        if bg is None or bg.is_empty:
            raise RuntimeError(f"{t.tile_id}: buffer({BUF}) produced empty geometry")

    core_gdf = gpd.GeoDataFrame(
        {
            "TILE_ID": [t.tile_id for t in tiles],
            "part_id": [t.part_id for t in tiles],
            "area_m2": [t.area_m2 for t in tiles],
            "width_m": [t.meta.get("width_m", 0.0) for t in tiles],
            "height_m": [t.meta.get("height_m", 0.0) for t in tiles],
            "buf_m": [BUF] * len(tiles),
            "in_tgt": [1 if t.meta.get("in_target") else 0 for t in tiles],
            "size_note": [str(t.meta.get("size_note", ""))[:80] for t in tiles],
            "geometry": [t.core_geom for t in tiles],
        },
        crs=crs,
    )
    buf_gdf = gpd.GeoDataFrame(
        {
            "TILE_ID": [t.tile_id for t in tiles],
            "part_id": [t.part_id for t in tiles],
            "area_m2": [float(t.buffer_geom.area) for t in tiles],
            "buf_m": [BUF] * len(tiles),
            "geometry": [t.buffer_geom for t in tiles],
        },
        crs=crs,
    )

    if os.path.exists(gpkg_path):
        try:
            os.remove(gpkg_path)
        except OSError as e:
            print(f"  could not remove old gpkg: {e}")

    core_gdf.to_file(gpkg_path, layer="core", driver="GPKG")
    buf_gdf.to_file(gpkg_path, layer="buffer40", driver="GPKG")
    print(f"  wrote GPKG: {gpkg_path}  layers=core,buffer40  n={len(tiles)}")

    _remove_shapefile(core_shp_path)
    core_gdf.to_file(core_shp_path)
    print(f"  wrote CORE SHP: {core_shp_path}")

    if buffer_shp_path:
        _remove_shapefile(buffer_shp_path)
        buf_gdf.to_file(buffer_shp_path)
        print(f"  wrote BUFFER SHP: {buffer_shp_path}")

    list_path = Path(TILE_LIST_PATH) if TILE_LIST_PATH else Path(PNG_PATH).with_name("tile_core_list.txt")
    with open(list_path, "w", encoding="utf-8") as f:
        f.write(
            "TILE_ID\tpart_id\tarea_m2\twidth_m\theight_m\tbuf_m\t"
            "in_target\tsize_note\tminx\tminy\tmaxx\tmaxy\n"
        )
        for t in tiles:
            b = t.geom.bounds
            f.write(
                f"{t.tile_id}\t{t.part_id}\t{t.area_m2:.1f}\t"
                f"{t.meta.get('width_m', 0):.1f}\t{t.meta.get('height_m', 0):.1f}\t"
                f"{BUF:.1f}\t"
                f"{1 if t.meta.get('in_target') else 0}\t"
                f"{t.meta.get('size_note', '')}\t"
                f"{b[0]:.3f}\t{b[1]:.3f}\t{b[2]:.3f}\t{b[3]:.3f}\n"
            )
    print(f"  wrote core list: {list_path}")


def _plot_poly_with_holes(ax, poly: Polygon, facecolor, edgecolor, alpha, zorder_fill, zorder_edge):
    from matplotlib.path import Path as MplPath
    from matplotlib.patches import PathPatch

    verts = []
    codes = []
    ex = np.asarray(poly.exterior.coords)
    verts.append(ex)
    codes.append(
        [MplPath.MOVETO] + [MplPath.LINETO] * (len(ex) - 2) + [MplPath.CLOSEPOLY]
    )
    for hole in poly.interiors:
        hx = np.asarray(hole.coords)
        verts.append(hx)
        codes.append(
            [MplPath.MOVETO] + [MplPath.LINETO] * (len(hx) - 2) + [MplPath.CLOSEPOLY]
        )
    path = MplPath(np.vstack(verts), np.concatenate(codes))
    ax.add_patch(
        PathPatch(
            path,
            facecolor=facecolor,
            edgecolor="none",
            alpha=alpha,
            zorder=zorder_fill,
        )
    )
    xs, ys = poly.exterior.xy
    ax.plot(xs, ys, color=edgecolor, linewidth=1.1, zorder=zorder_edge)
    for hole in poly.interiors:
        hx, hy = hole.xy
        ax.plot(hx, hy, color=edgecolor, linewidth=0.8, zorder=zorder_edge)


def write_qc_png(project_land, tiles: list[Tile], png_path: str) -> None:
    """QC PNG: grey SHP + red irregular tile outlines + light 40 m buffers."""
    fig, ax = plt.subplots(figsize=(14, 12), dpi=150)

    for poly in _as_polygons(project_land):
        _plot_poly_with_holes(
            ax,
            poly,
            facecolor="#9a9a9a",
            edgecolor="#222222",
            alpha=0.45,
            zorder_fill=1,
            zorder_edge=5,
        )

    for t in tiles:
        bg = t.buffer_geom
        for p in _as_polygons(bg):
            xs, ys = p.exterior.xy
            ax.plot(xs, ys, color="#a8c8d8", linewidth=0.35, alpha=0.6, zorder=2)

    for t in tiles:
        for p in _as_polygons(t.geom):
            xs, ys = p.exterior.xy
            ax.fill(xs, ys, facecolor="#ff4444", alpha=0.18, zorder=3, edgecolor="none")
            ax.plot(xs, ys, color="#cc0000", linewidth=1.6, zorder=4)
            for hole in p.interiors:
                hx, hy = hole.xy
                ax.plot(hx, hy, color="#cc0000", linewidth=1.0, zorder=4)
        c = t.geom.representative_point()
        ax.text(
            c.x,
            c.y,
            t.tile_id.replace("TILE_", ""),
            fontsize=7,
            color="#111111",
            ha="center",
            va="center",
            zorder=7,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.7, edgecolor="none"),
        )

    n = len(tiles)
    n_island = sum(1 for t in tiles if t.part_id != 0)
    ax.set_aspect("equal")
    ax.set_title(
        f"Irregular land-clipped tiles  (CORE target {TARGET_MIN:.0f}–{TARGET_MAX:.0f} m)\n"
        f"n_tiles={n}  island_tiles={n_island}  buffer={BUF:.0f} m ALWAYS  "
        f"(NOT forced squares)\n"
        f"red = tile cores; light blue = {BUF:.0f} m processing buffers"
    )
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    fig.tight_layout()
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote QC PNG: {png_path}")


def clear_old_tiles(laz_out: str) -> None:
    p = Path(laz_out)
    if not p.exists():
        os.makedirs(laz_out, exist_ok=True)
        return
    removed = 0
    for pat in (
        "tile_*.laz",
        "tile_*.LAZ",
        "TILE_*.laz",
        "TILE_*.LAZ",
        "TILE_*.empty",
        "part*_tile*.laz",
    ):
        for fp in p.glob(pat):
            try:
                fp.unlink()
                removed += 1
            except OSError as e:
                print(f"  could not remove {fp.name}: {e}")
    print(f"  cleared {removed} old tile LAZ/marker files in {laz_out}")


def merge_all_laz(laz_in: str, out_path: str, fallback: str | None = None) -> dict:
    """Merge all input LAZ into one combined point cloud."""
    try:
        import laspy
    except ImportError as e:
        return {"status": "blocked", "reason": f"laspy missing: {e}", "path": None}

    sources = _laz_files(laz_in)
    if not sources:
        return {"status": "blocked", "reason": f"no LAZ in {laz_in}", "path": None}

    print(f"Merging {len(sources)} LAZ files -> {out_path}")
    xs, ys, zs = [], [], []
    extras: dict[str, list] = {}
    EXTRA_DIMS = (
        "intensity",
        "return_number",
        "number_of_returns",
        "classification",
        "scan_angle_rank",
        "user_data",
        "point_source_id",
        "gps_time",
        "red",
        "green",
        "blue",
    )
    point_format = None
    version = None
    crs_obj = None
    n_pts = 0

    for si, fp in enumerate(sources):
        try:
            print(f"  merge-read [{si + 1}/{len(sources)}] {fp.name} ...")
            las = laspy.read(fp)
        except Exception as e:
            print(f"  merge read fail {fp.name}: {e}")
            continue
        if point_format is None:
            point_format = las.header.point_format
            version = las.header.version
            try:
                if hasattr(las.header, "parse_crs"):
                    crs_obj = las.header.parse_crs()
            except Exception:
                crs_obj = None
        xs.append(np.asarray(las.x))
        ys.append(np.asarray(las.y))
        zs.append(np.asarray(las.z))
        n_pts += len(las.points)
        for d in EXTRA_DIMS:
            if d in las.point_format.dimension_names:
                extras.setdefault(d, []).append(np.asarray(las[d]))

    if not xs or point_format is None:
        return {"status": "blocked", "reason": "no points read", "path": None}

    X = np.concatenate(xs)
    Y = np.concatenate(ys)
    Z = np.concatenate(zs)
    print(f"  combined points: {len(X):,}")

    def _write(path: str) -> None:
        parent = Path(path).parent
        os.makedirs(parent, exist_ok=True)
        out = laspy.create(point_format=point_format, file_version=version)
        out.header.scales = np.array([0.001, 0.001, 0.001])
        out.header.offsets = np.array(
            [float(X.min()), float(Y.min()), float(Z.min())]
        )
        out.x = X
        out.y = Y
        out.z = Z
        for d, chunks in extras.items():
            if d in out.point_format.dimension_names and chunks:
                try:
                    out[d] = np.concatenate(chunks)
                except Exception:
                    pass
        if crs_obj is not None:
            try:
                out.header.add_crs(crs_obj)
            except Exception:
                pass
        out.write(path)

    written_path = None
    try:
        _write(out_path)
        written_path = out_path
        print(f"  wrote merged LAZ: {out_path} ({Path(out_path).stat().st_size / 1e6:.1f} MB)")
    except Exception as e:
        print(f"  merge write to project folder failed: {e}")
        if fallback:
            try:
                _write(fallback)
                written_path = fallback
                print(
                    f"  wrote merged LAZ (fallback): {fallback} "
                    f"({Path(fallback).stat().st_size / 1e6:.1f} MB)"
                )
            except Exception as e2:
                return {
                    "status": "blocked",
                    "reason": f"merge write failed: {e}; fallback: {e2}",
                    "path": None,
                    "n_points": int(n_pts),
                    "n_sources": len(sources),
                }

    return {
        "status": "ok",
        "path": written_path,
        "n_points": int(len(X)),
        "n_sources": len(sources),
        "bbox": [float(X.min()), float(Y.min()), float(X.max()), float(Y.max())],
    }


def cut_laz_to_buffers(
    tiles: list[Tile],
    laz_in: str,
    laz_out: str,
    merged_path: str | None = None,
) -> dict:
    """
    Treat ALL LAZ as one spatial dataset. For each tile, extract points inside
    tile.polygon.buffer(BUF) from ANY intersecting source; write TILE_####.laz.
    Tiles with zero points are skipped (no 1 KB empty LAZ). UNC sources are
    copied to a local temp file before laspy.read.
    """
    try:
        import laspy
        from shapely import contains_xy as contains
    except ImportError as e:
        return {"status": "blocked", "reason": f"deps missing: {e}", "written": 0}

    os.makedirs(laz_out, exist_ok=True)
    clear_old_tiles(laz_out)

    # Prefer streaming from original sources (one-dataset treatment).
    # If merged exists and sources gone, use merged.
    sources = _laz_files(laz_in)
    if not sources and merged_path and os.path.exists(merged_path):
        sources = [Path(merged_path)]
        print(f"Using merged LAZ as sole source: {merged_path}")
    if not sources:
        return {"status": "blocked", "reason": f"no LAZ in {laz_in}", "written": 0}

    print(f"LAZ sources: {len(sources)} files (one project dataset)")
    print(f"Buffer for EVERY tile extract: {BUF} m (mandatory)")

    EXTRA_DIMS = (
        "intensity",
        "return_number",
        "number_of_returns",
        "classification",
        "scan_angle_rank",
        "user_data",
        "point_source_id",
        "gps_time",
        "red",
        "green",
        "blue",
    )

    jobs = []
    for t in tiles:
        poly = t.buffer_geom
        if poly is None or poly.is_empty:
            raise RuntimeError(f"{t.tile_id}: empty buffer geometry — BUF={BUF} required")
        jobs.append(
            {
                "tile": t,
                "bounds": poly.bounds,
                "poly": poly,
                "x": [],
                "y": [],
                "z": [],
                "extra": {d: [] for d in EXTRA_DIMS},
                "point_format": None,
                "version": None,
                "n_pts": 0,
                "crs": None,
            }
        )

    def _header_hits_any(smins, smaxs) -> bool:
        for job in jobs:
            minx, miny, maxx, maxy = job["bounds"]
            if not (
                smaxs[0] < minx
                or smins[0] > maxx
                or smaxs[1] < miny
                or smins[1] > maxy
            ):
                return True
        return False

    errors = 0
    for si, fp in enumerate(sources):
        tmp_kill = None
        las = None
        hdr = None
        smins = smaxs = None
        try:
            with laspy.open(fp) as reader:
                hdr = reader.header
                smins = list(hdr.mins)
                smaxs = list(hdr.maxs)
            if not _header_hits_any(smins, smaxs):
                continue
            print(f"  reading [{si + 1}/{len(sources)}] {fp.name} ...")
            read_fp, tmp_kill = _copy_unc_to_temp(fp)
            las = laspy.read(read_fp)
        except Exception as e1:
            print(f"  read fail {fp.name}: {e1}  (retry via local copy)")
            try:
                if tmp_kill is not None:
                    try:
                        tmp_kill.unlink()
                    except OSError:
                        pass
                    tmp_kill = None
                read_fp, tmp_kill = _copy_unc_to_temp(fp)
                with laspy.open(read_fp) as reader:
                    hdr = reader.header
                    smins = list(hdr.mins)
                    smaxs = list(hdr.maxs)
                if not _header_hits_any(smins, smaxs):
                    continue
                print(f"  reading [{si + 1}/{len(sources)}] {fp.name} (local copy) ...")
                las = laspy.read(read_fp)
            except Exception as e2:
                print(f"  read fail {fp.name}: {e2}")
                errors += 1
                continue
        finally:
            if tmp_kill is not None:
                try:
                    tmp_kill.unlink()
                except OSError:
                    pass

        if las is None:
            continue

        try:
            src_crs = hdr.parse_crs() if hasattr(hdr, "parse_crs") else None
        except Exception:
            src_crs = None

        x = np.asarray(las.x)
        y = np.asarray(las.y)
        z = np.asarray(las.z)
        present = [d for d in EXTRA_DIMS if d in las.point_format.dimension_names]

        for job in jobs:
            minx, miny, maxx, maxy = job["bounds"]
            if smaxs[0] < minx or smins[0] > maxx or smaxs[1] < miny or smins[1] > maxy:
                continue
            bbox = (x >= minx) & (x <= maxx) & (y >= miny) & (y <= maxy)
            if not np.any(bbox):
                continue
            idx = np.flatnonzero(bbox)
            keep_mask = contains(job["poly"], x[idx], y[idx])
            keep = idx[keep_mask]
            if keep.size == 0:
                continue
            if job["point_format"] is None:
                job["point_format"] = las.header.point_format
                job["version"] = las.header.version
                job["crs"] = src_crs
            job["x"].append(x[keep])
            job["y"].append(y[keep])
            job["z"].append(z[keep])
            job["n_pts"] += int(keep.size)
            for d in present:
                job["extra"][d].append(np.asarray(las[d])[keep])

    written = 0
    empty_tiles: list[str] = []
    written_tiles: list[str] = []
    point_counts: dict[str, int] = {}

    for job in jobs:
        t = job["tile"]
        out_name = f"{t.tile_id}.laz"
        out_path = os.path.join(laz_out, out_name)
        empty_marker = os.path.join(laz_out, f"{t.tile_id}.empty")
        if os.path.exists(empty_marker):
            try:
                os.remove(empty_marker)
            except OSError:
                pass

        if not job["x"] or job["point_format"] is None:
            empty_tiles.append(t.tile_id)
            point_counts[t.tile_id] = 0
            print(f"  SKIP empty tile (no points in {BUF:.0f}m buffer): {t.tile_id}")
            continue

        try:
            xs = np.concatenate(job["x"])
            ys = np.concatenate(job["y"])
            zs = np.concatenate(job["z"])
            out = laspy.create(
                point_format=job["point_format"],
                file_version=job["version"],
            )
            out.header.scales = np.array([0.001, 0.001, 0.001])
            out.header.offsets = np.array(
                [float(xs.min()), float(ys.min()), float(zs.min())]
            )
            out.x = xs
            out.y = ys
            out.z = zs
            for d, chunks in job["extra"].items():
                if not chunks:
                    continue
                if d in out.point_format.dimension_names:
                    out[d] = np.concatenate(chunks)
            if job.get("crs") is not None:
                try:
                    out.header.add_crs(job["crs"])
                except Exception:
                    pass
            out.write(out_path)
            written += 1
            written_tiles.append(t.tile_id)
            point_counts[t.tile_id] = int(len(xs))
            if written <= 5 or written % 25 == 0:
                print(f"  wrote {out_name}: {len(xs):,} pts  (buf={BUF}m)")
        except Exception as e:
            print(f"  write fail {out_name}: {e}")
            errors += 1
            empty_tiles.append(t.tile_id)
            # no .empty marker — keep OUT_DIR to *.laz / *.png only

    # Empty tiles are skipped on purpose (no 1 KB 0-pt LAZ)
    missing = []
    for t in tiles:
        laz_p = Path(laz_out) / f"{t.tile_id}.laz"
        if not laz_p.exists() and t.tile_id not in empty_tiles:
            missing.append(t.tile_id)
            print(f"  missing tile LAZ (read/write failed): {t.tile_id}")

    status = "ok" if not missing and errors == 0 else ("partial" if written else "errors")
    return {
        "status": status,
        "written": written,
        "n_tiles": len(tiles),
        "empty_tiles": empty_tiles,
        "n_empty": len(empty_tiles),
        "missing_repaired": missing,
        "errors": errors,
        "out_dir": laz_out,
        "n_sources": len(sources),
        "point_counts": point_counts,
        "buffer_m": BUF,
    }


def _laspy_read_safe(fp: Path):
    """
    Read a LAS/LAZ. Uncompressed .las on UNC is memory-mapped and often
    fails with WinError 22 (Invalid argument). Always copy UNC to a local
    temp before laspy.read.
    """
    import laspy

    fp = Path(fp)
    read_fp, tmp = _copy_unc_to_temp(fp)
    try:
        return laspy.read(read_fp)
    finally:
        if tmp is not None:
            try:
                tmp.unlink()
            except OSError:
                pass


def _iter_laz_xy_sample(sources: list[Path], max_per_file: int = 250_000):
    """Yield (x,y) arrays sampled from each LAZ for coverage checks."""
    for fp in sources:
        try:
            las = _laspy_read_safe(Path(fp))
            x = np.asarray(las.x)
            y = np.asarray(las.y)
            n = len(x)
            if n == 0:
                continue
            if n > max_per_file:
                idx = np.linspace(0, n - 1, max_per_file, dtype=np.int64)
                yield x[idx], y[idx], n, fp.name
            else:
                yield x, y, n, fp.name
        except Exception as e:
            print(f"  coverage sample fail {fp.name}: {e}")


def verify_coverage(
    project_land,
    tiles: list[Tile],
    laz_in: str,
    laz_out: str,
    merged_info: dict | None,
    cell_m: float = 25.0,
) -> dict:
    """
    Recheck:
      1) Combined LAZ vs SHP land (coverage %, land cells with no points)
      2) Union of tile cores vs SHP
      3) Union of buffered tiles vs SHP (processing coverage)
      4) Every tile has LAZ or .empty marker
    """
    from shapely import contains_xy as contains

    print("\n--- Coverage QC ---")
    shp_area = float(project_land.area)
    print(f"  SHP land area: {shp_area:,.1f} m2 ({shp_area / 1e6:.4f} km2)")

    # Tile union coverage
    core_union = make_valid(unary_union([t.core_geom for t in tiles]))
    buf_union = make_valid(unary_union([t.buffer_geom for t in tiles]))
    core_inter = make_valid(core_union.intersection(project_land))
    buf_inter = make_valid(buf_union.intersection(project_land))
    core_cov = float(core_inter.area) / shp_area * 100.0 if shp_area > 0 else 0.0
    buf_cov = float(buf_inter.area) / shp_area * 100.0 if shp_area > 0 else 0.0
    core_miss = make_valid(project_land.difference(core_union))
    buf_miss = make_valid(project_land.difference(buf_union))
    print(f"  tile CORE union covers SHP land: {core_cov:.2f}%  miss_area={core_miss.area:,.1f} m2")
    print(f"  tile BUFFER({BUF}m) union covers SHP land: {buf_cov:.2f}%  miss_area={buf_miss.area:,.1f} m2")

    # Combined LAZ points vs SHP via grid cells
    sources = _laz_files(laz_in)
    if merged_info and merged_info.get("path") and os.path.exists(merged_info["path"]):
        # Prefer merged for point stats if available
        sources_for_pts = [Path(merged_info["path"])]
    else:
        sources_for_pts = sources

    minx, miny, maxx, maxy = project_land.bounds
    # Expand slightly
    minx -= cell_m
    miny -= cell_m
    maxx += cell_m
    maxy += cell_m
    xs_grid = np.arange(minx, maxx + cell_m, cell_m)
    ys_grid = np.arange(miny, maxy + cell_m, cell_m)
    xx, yy = np.meshgrid(xs_grid + cell_m / 2.0, ys_grid + cell_m / 2.0)
    cx = xx.ravel()
    cy = yy.ravel()
    in_land = contains(project_land, cx, cy)
    land_idx = np.flatnonzero(in_land)
    n_land_cells = int(land_idx.size)
    hit = np.zeros(n_land_cells, dtype=bool)

    total_pts = 0
    pt_minx = pt_miny = float("inf")
    pt_maxx = pt_maxy = float("-inf")
    pts_in_shp = 0
    pts_sampled = 0

    for x, y, n_full, name in _iter_laz_xy_sample(sources_for_pts):
        total_pts += int(n_full)
        pts_sampled += int(len(x))
        pt_minx = min(pt_minx, float(x.min()))
        pt_miny = min(pt_miny, float(y.min()))
        pt_maxx = max(pt_maxx, float(x.max()))
        pt_maxy = max(pt_maxy, float(y.max()))
        inside = contains(project_land, x, y)
        pts_in_shp += int(np.count_nonzero(inside))
        # Mark land cells that contain at least one sample point
        if n_land_cells:
            # Bin points into grid
            ix = np.floor((x - minx) / cell_m).astype(np.int64)
            iy = np.floor((y - miny) / cell_m).astype(np.int64)
            # Build set of land cell linear indices that got hits
            # land cells correspond to (cx,cy) = centers; map point cells
            nx = len(xs_grid)
            # For each land cell, check if any point fell in that cell
            # Invert: for each point, if its cell center is in land, mark
            # Use dict from (iy*nx+ix) -> land_idx position
            # Simpler: mark hit via contains on cell centers already; use hashing
            cell_keys = iy * nx + ix
            # Only consider points roughly in bbox
            valid = (ix >= 0) & (iy >= 0) & (ix < nx) & (iy < len(ys_grid))
            cell_keys = cell_keys[valid]
            if cell_keys.size:
                # Precompute land cell keys
                land_ix = np.floor((cx[land_idx] - minx) / cell_m).astype(np.int64)
                land_iy = np.floor((cy[land_idx] - miny) / cell_m).astype(np.int64)
                # Actually centers are at xs_grid[i]+cell/2; floor((center-minx)/cell)=i
                land_keys = land_iy * nx + land_ix
                key_to_pos = {int(k): i for i, k in enumerate(land_keys)}
                for k in np.unique(cell_keys):
                    pos = key_to_pos.get(int(k))
                    if pos is not None:
                        hit[pos] = True

    n_hit = int(np.count_nonzero(hit)) if n_land_cells else 0
    n_miss = n_land_cells - n_hit
    land_cov_pct = (n_hit / n_land_cells * 100.0) if n_land_cells else 0.0
    sample_in_pct = (pts_in_shp / pts_sampled * 100.0) if pts_sampled else 0.0

    if pt_minx == float("inf"):
        pt_bbox = None
    else:
        pt_bbox = [pt_minx, pt_miny, pt_maxx, pt_maxy]

    print(f"  combined LAZ points (header totals): {total_pts:,}")
    print(f"  sample points checked: {pts_sampled:,}  inside SHP: {pts_in_shp:,} ({sample_in_pct:.1f}%)")
    if pt_bbox:
        print(
            f"  point bbox: [{pt_bbox[0]:.1f}, {pt_bbox[1]:.1f}, "
            f"{pt_bbox[2]:.1f}, {pt_bbox[3]:.1f}]"
        )
        print(f"  SHP bbox:   [{minx+cell_m:.1f}, {miny+cell_m:.1f}, {maxx-cell_m:.1f}, {maxy-cell_m:.1f}]")
    print(
        f"  SHP land grid coverage by LiDAR (cell={cell_m:.0f}m): "
        f"{land_cov_pct:.2f}%  hit_cells={n_hit}  miss_cells={n_miss}  land_cells={n_land_cells}"
    )
    if n_miss > 0:
        miss_frac = n_miss / n_land_cells
        print(f"  WARNING: ~{miss_frac*100:.2f}% of SHP land cells have no sampled LiDAR points")
    else:
        print("  OK: no SHP land cells without sampled LiDAR (at this cell size)")

    # Per-tile file presence
    missing_files = []
    empty_markers = []
    present_laz = []
    for t in tiles:
        laz_p = Path(laz_out) / f"{t.tile_id}.laz"
        emp_p = Path(laz_out) / f"{t.tile_id}.empty"
        if laz_p.exists():
            present_laz.append(t.tile_id)
            if emp_p.exists():
                empty_markers.append(t.tile_id)
        elif emp_p.exists():
            empty_markers.append(t.tile_id)
        else:
            missing_files.append(t.tile_id)

    print(f"  tile LAZ present: {len(present_laz)}/{len(tiles)}")
    print(f"  empty markers: {len(empty_markers)}")
    print(f"  missing (no laz/empty): {len(missing_files)}")
    if missing_files:
        print(f"  MISSING tiles: {missing_files}")

    # Approximate miss regions (largest empty land patches from grid)
    miss_area_est = n_miss * cell_m * cell_m
    print(f"  estimated SHP land without LiDAR (from grid): {miss_area_est:,.0f} m2")

    qc = {
        "shp_area_m2": shp_area,
        "n_tiles": len(tiles),
        "buffer_m": BUF,
        "core_union_covers_shp_pct": core_cov,
        "buffer_union_covers_shp_pct": buf_cov,
        "core_miss_area_m2": float(core_miss.area),
        "buffer_miss_area_m2": float(buf_miss.area),
        "laz_total_points": total_pts,
        "laz_sample_points": pts_sampled,
        "laz_sample_inside_shp": pts_in_shp,
        "laz_sample_inside_shp_pct": sample_in_pct,
        "point_bbox": pt_bbox,
        "land_grid_cell_m": cell_m,
        "land_cells": n_land_cells,
        "land_cells_with_lidar": n_hit,
        "land_cells_no_lidar": n_miss,
        "land_lidar_coverage_pct": land_cov_pct,
        "est_shp_no_lidar_area_m2": miss_area_est,
        "n_laz_present": len(present_laz),
        "n_empty_markers": len(empty_markers),
        "empty_tile_ids": empty_markers,
        "missing_tile_ids": missing_files,
        "merged": merged_info,
    }
    if WRITE_QC_JSON and QC_JSON_PATH:
        with open(QC_JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(qc, f, indent=2)
        print(f"  wrote QC JSON: {QC_JSON_PATH}")
    return qc


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    global SHP_PATH, IN_DIR, OUT_DIR
    p = argparse.ArgumentParser(description="Irregular land-clipped LiDAR tiler.")
    p.add_argument("--shp", default=SHP_PATH, help="AOI shapefile")
    p.add_argument("--in", "--raw", dest="in_dir", default=IN_DIR, help="input LAS/LAZ folder")
    p.add_argument("--out", default=OUT_DIR, help="output folder for tile LAS/LAZ + QC PNG")
    args, _unknown = p.parse_known_args()
    SHP_PATH, IN_DIR, OUT_DIR = args.shp, args.in_dir, args.out
    if any(x in ("", "CHANGE_ME") for x in (SHP_PATH, IN_DIR, OUT_DIR)):
        raise SystemExit("Set SHP_PATH, IN_DIR, OUT_DIR or pass --shp --in --out. CHANGE_ME will not run.")

    print("=== Site-agnostic irregular polygonal tiling ===")
    print("Set SHP_PATH, IN_DIR, OUT_DIR only.")
    setup_paths()
    print(
        f"CORE target [{TARGET_MIN:.0f},{TARGET_MAX:.0f}] m  "
        f"(mid={TARGET:.0f})  cut_if_longer_than={CUT_IF_LONGER_THAN:.0f} m"
    )
    print(
        f"BUF={BUF} m MANDATORY  MIN_ISLAND_TILES={MIN_ISLAND_TILES}  "
        f"PNG_ONLY={PNG_ONLY}  DO_LAZ_CUT={DO_LAZ_CUT}  DO_MERGE={DO_MERGE}"
    )
    print(f"SHP:     {SHP_PATH}")
    print(f"IN_DIR:  {IN_DIR}")
    print(f"OUT_DIR: {OUT_DIR}")
    print(f"  LAZ cuts (OUT_DIR root): {LAZ_OUT}")
    print(f"  merged: {MERGED_LAZ}")

    if not os.path.exists(SHP_PATH):
        print("ERROR: SHP not reachable", file=sys.stderr)
        return 1

    print("\n--- CRS checks ---")
    gdf_meta = gpd.read_file(SHP_PATH, rows=1)
    if gdf_meta.crs is None:
        print("ERROR: Shapefile has no CRS", file=sys.stderr)
        return 1
    shp_crs = CRS.from_user_input(gdf_meta.crs)
    laz_crs = peek_laz_crs(LAZ_IN)
    working_crs = resolve_working_crs(shp_crs, laz_crs)

    print("\n--- Project geometry + flexible partitions ---")
    project_geom, crs_used = load_project_geometry(SHP_PATH, working_crs)
    ok, reason = _crs_is_projected_meters(CRS.from_user_input(crs_used))
    if not ok:
        print(f"ERROR: refusing meter math - {reason}", file=sys.stderr)
        return 1
    print(f"  project area: {project_geom.area:.0f} m2")

    try:
        tiles, info = partition_like_drawings(project_geom)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    if not tiles:
        print("WARNING: zero tiles produced", file=sys.stderr)

    # Sanity: every tile has 40 m buffer
    for t in tiles:
        bg = t.buffer_geom
        assert bg is not None and not bg.is_empty, f"{t.tile_id} missing buffer"
        # Buffer should expand bounds by ~BUF (allowing for irregular edges)
        cb = t.geom.bounds
        bb = bg.bounds
        if not (
            bb[0] <= cb[0] + 1e-6
            and bb[1] <= cb[1] + 1e-6
            and bb[2] >= cb[2] - 1e-6
            and bb[3] >= cb[3] - 1e-6
        ):
            print(f"WARNING: {t.tile_id} buffer bounds unexpected")

    # Per-tile bbox print + assert most in 500-600
    print("\n--- Per-tile CORE bbox (target 500-600 m) ---")
    n_ok = 0
    for t in tiles:
        w = t.meta.get("width_m", 0.0)
        h = t.meta.get("height_m", 0.0)
        note = t.meta.get("size_note", "")
        ok = t.meta.get("in_target", False)
        if ok:
            n_ok += 1
        flag = "OK" if ok else "OUT"
        print(
            f"  {t.tile_id} part={t.part_id}  W={w:.1f}  H={h:.1f}  "
            f"area={t.area_m2:.0f}  [{flag}] {note}"
        )
    frac_ok = n_ok / len(tiles) if tiles else 0.0
    print(f"  in-range both axes: {n_ok}/{len(tiles)} ({100.0 * frac_ok:.1f}%)")
    if tiles and frac_ok < 0.5:
        print("  WARNING: fewer than half of tiles are in 500-600 on both axes")
    n_island = sum(1 for t in tiles if t.part_id != 0)
    # Small islands that fit in one CORE correctly yield 1 tile
    print(f"  island tiles: {n_island} (MIN_ISLAND_TILES={MIN_ISLAND_TILES} only if oversized)")

    if WRITE_VECTORS:
        print("\n--- Writing layers ---")
        write_grid_layers(tiles, crs_used, GPKG_PATH, CORE_SHP_PATH, BUFFER_SHP_PATH)
    else:
        print("\n--- Writing layers ---")
        print("  WRITE_VECTORS=False — skipping GPKG/SHP/tile list (PNG + LAZ only)")

    print("\n--- QC PNG ---")
    write_qc_png(project_geom, tiles, PNG_PATH)
    if not os.path.exists(PNG_PATH):
        print("ERROR: PNG was not written", file=sys.stderr)
        return 1

    merged_info = None
    existing_merged = None
    for cand in (MERGED_LAZ, MERGED_LAZ_FALLBACK):
        if cand and os.path.exists(cand):
            existing_merged = cand
            break
    if DO_MERGE and DO_LAZ_CUT:
        if existing_merged:
            print(f"\n--- Merge all LAZ ---")
            print(f"Reusing existing merged LAZ: {existing_merged}")
            merged_info = {
                "status": "reused",
                "path": existing_merged,
                "n_points": None,
                "n_sources": None,
            }
        else:
            print("\n--- Merge all LAZ ---")
            try:
                merged_info = merge_all_laz(LAZ_IN, MERGED_LAZ, MERGED_LAZ_FALLBACK)
                print(
                    f"Merge result: status={merged_info.get('status')} "
                    f"path={merged_info.get('path')}"
                )
            except Exception as e:
                merged_info = {"status": "blocked", "reason": str(e), "path": None}
                print(f"Merge failed (will still stream-cut from sources): {e}")

    laz_result = None
    if DO_LAZ_CUT:
        print("\n--- LAZ cut (all sources -> buffered polygons, BUF={:.0f}m) ---".format(BUF))
        try:
            laz_result = cut_laz_to_buffers(
                tiles,
                LAZ_IN,
                LAZ_OUT,
                merged_path=(merged_info or {}).get("path"),
            )
            print(
                f"LAZ result: status={laz_result.get('status')}  "
                f"written={laz_result.get('written')}  "
                f"empty={laz_result.get('n_empty')}  "
                f"errors={laz_result.get('errors')}"
            )
            if laz_result.get("empty_tiles"):
                print(f"  empty tile IDs: {laz_result['empty_tiles']}")
            if laz_result.get("missing_repaired"):
                print(f"  missing repaired: {laz_result['missing_repaired']}")
        except Exception as e:
            laz_result = {"status": "blocked", "reason": str(e), "written": 0}
            print(f"LAZ cut failed/blocked: {e}")
    else:
        print("DO_LAZ_CUT=False - skipped LAZ cutting")

    qc = None
    if DO_LAZ_CUT:
        try:
            qc = verify_coverage(
                project_geom,
                tiles,
                LAZ_IN,
                LAZ_OUT,
                merged_info,
                cell_m=25.0,
            )
        except Exception as e:
            print(f"Coverage QC failed: {e}")
            qc = {"status": "failed", "reason": str(e)}

    print("\n=== REPORT ===")
    epsg = CRS.from_user_input(crs_used).to_epsg()
    print(f"CRS used: {crs_used}" + (f" (EPSG:{epsg})" if epsg else ""))
    print(f"n_parts: {info['n_parts']}")
    print(f"n_tiles: {info['n_tiles']}  main={info.get('n_main_tiles')}  island={info.get('n_island_tiles')}")
    print(f"part_tile_counts: {info.get('part_tile_counts')}")
    print(
        f"target_min/mid/max_m: {info.get('target_min_m')}/"
        f"{info.get('target_m')}/{info.get('target_max_m')}  "
        f"cut_if_longer_than_m: {info['cut_if_longer_than_m']}"
    )
    print(f"buffer_m (mandatory): {BUF}")
    print(f"tile area min/max: {info.get('area_min')} / {info.get('area_max')}")
    print(f"tile W min/max: {info.get('width_min')} / {info.get('width_max')}")
    print(f"tile H min/max: {info.get('height_min')} / {info.get('height_max')}")
    print(
        f"in 500-600 both axes: {info.get('n_in_500_600')}/{info.get('n_tiles')}  "
        f"outside: {info.get('n_outside_500_600')}"
    )
    if info.get("outside_tiles"):
        print("outside tiles (with reason):")
        for o in info["outside_tiles"]:
            print(
                f"  {o['tile_id']} part={o['part_id']} "
                f"W={o['w']:.1f} H={o['h']:.1f}  {o['reason']}"
            )
    if WRITE_VECTORS:
        print(f"GPKG: {GPKG_PATH}")
        print(f"CORE SHP: {CORE_SHP_PATH}")
        print(f"BUFFER SHP: {BUFFER_SHP_PATH}")
    print(f"PNG: {PNG_PATH}")
    if DO_MERGE and merged_info:
        print(
            f"merged LAZ: {merged_info.get('path')}  "
            f"status={merged_info.get('status')}  n_pts={merged_info.get('n_points')}"
        )
    n_laz = laz_result.get("written", 0) if laz_result else 0
    print(f"n_laz written: {n_laz} / n_tiles={len(tiles)}")
    if laz_result:
        print(
            f"LAZ status: {laz_result.get('status')}  "
            f"n_empty={laz_result.get('n_empty')}  "
            f"errors={laz_result.get('errors')}"
        )
    if qc:
        print(f"SHP area m2: {qc.get('shp_area_m2')}")
        print(f"core union vs SHP: {qc.get('core_union_covers_shp_pct'):.2f}%")
        print(f"buffer union vs SHP: {qc.get('buffer_union_covers_shp_pct'):.2f}%")
        print(f"land LiDAR coverage (grid): {qc.get('land_lidar_coverage_pct'):.2f}%")
        print(f"land cells no LiDAR: {qc.get('land_cells_no_lidar')}")
        print(f"missing tile files: {qc.get('missing_tile_ids')}")
        print(f"empty tiles: {qc.get('empty_tile_ids')}")
        if WRITE_QC_JSON:
            print(f"QC JSON: {QC_JSON_PATH}")
    print(f"LAZ out folder (OUT_DIR root): {LAZ_OUT}")
    print("Outputs: *.laz + *.png only under OUT_DIR")
    print("=== done ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
