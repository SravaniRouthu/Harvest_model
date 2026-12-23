"""
croplazfiles.py
===============
Crop LAS/LAZ tiles to an area-of-interest polygon.

Inputs
------
- SHP_PATH : treatment-unit or harvest-boundary shapefile (.shp)
- INPUT_DIR : folder of .las/.laz tiles (already intersecting the AOI is fine)

Outputs
-------
- OUTPUT_DIR/cropped_*.laz : points strictly inside the union of the shapefile.

How to run
----------
    python croplazfiles.py --shp AOI.shp --raw PATH/TO/TILES --out PATH/TO/CROPPED
    python croplazfiles.py   # uses SHP_PATH / INPUT_DIR / OUTPUT_DIR in CONFIG

You MUST set those paths to your own data. CHANGE_ME will not run.
"""
import argparse
import glob
import os
import shutil
import tempfile
import time

import geopandas as gpd
import laspy
import numpy as np
from shapely import contains_xy, prepare

# --- CONFIG: set these three, or pass --shp / --raw / --out ---
SHP_PATH = os.environ.get("SHP_PATH", "CHANGE_ME")      # AOI shapefile (.shp)
INPUT_DIR = os.environ.get("RAW_DIR", "CHANGE_ME")       # input LAS/LAZ folder
OUTPUT_DIR = os.environ.get("OUT_DIR", "CHANGE_ME")      # cropped output folder

COPY_RETRIES = 6
CHUNK = 8 * 1024 * 1024  # 8 MB


def _copy_retry(src: str, dst: str, retries: int = COPY_RETRIES) -> None:
    """Chunked copy with retries. WinError 59 is a dropped SMB read, not a LAS bug."""
    last = None
    src_size = os.path.getsize(src)
    for attempt in range(1, retries + 1):
        try:
            if os.path.exists(dst):
                os.remove(dst)
            with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
                shutil.copyfileobj(fsrc, fdst, length=CHUNK)
            dst_size = os.path.getsize(dst)
            if dst_size != src_size:
                raise OSError(f"size mismatch {dst_size} != {src_size}")
            return
        except OSError as e:
            last = e
            wait = min(2 ** attempt, 30)
            print(f"    copy attempt {attempt}/{retries} failed: {e}  (sleep {wait}s)")
            time.sleep(wait)
    raise last


def _list_las(folder: str) -> list[str]:
    files = glob.glob(os.path.join(folder, "*.laz")) + glob.glob(
        os.path.join(folder, "*.las")
    )
    files += glob.glob(os.path.join(folder, "*.LAZ")) + glob.glob(
        os.path.join(folder, "*.LAS")
    )
    seen = set()
    out = []
    for fp in files:
        key = fp.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(fp)
    return sorted(out, key=lambda p: os.path.basename(p).lower())


def crop_target_laz_files():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Loading shapefile: {SHP_PATH}")
    gdf = gpd.read_file(SHP_PATH)
    land = gdf.union_all()
    print(f"  crs={gdf.crs}  units={len(gdf)}  area_m2={land.area:.0f}")

    laz_files = _list_las(INPUT_DIR)
    print(f"Found {len(laz_files)} target LAZ file(s) to crop.\n")
    if not laz_files:
        print("No LAZ files found in source folder!")
        return

    done, skipped, failed = 0, 0, 0
    for filepath in laz_files:
        filename = os.path.basename(filepath)
        out_filename = (
            filename if filename.lower().startswith("cropped_") else f"cropped_{filename}"
        )
        out_filepath = os.path.join(OUTPUT_DIR, out_filename)

        if os.path.exists(out_filepath) and os.path.getsize(out_filepath) > 5000:
            print(f"Processing: {filename}... already cropped, skip")
            skipped += 1
            continue

        print(f"Processing: {filename}...")
        temp_local_path = None
        temp_out_path = None
        try:
            # Header-only bbox test (no full copy yet)
            with laspy.open(filepath) as reader:
                hdr = reader.header
                smins = list(hdr.mins)
                smaxs = list(hdr.maxs)
                try:
                    laz_crs = hdr.parse_crs()
                except Exception:
                    laz_crs = None

            shp_geom = land
            if laz_crs is not None and gdf.crs is not None:
                if str(gdf.crs) != str(laz_crs):
                    shp_geom = gdf.to_crs(laz_crs).union_all()
            minx, miny, maxx, maxy = shp_geom.bounds
            if smaxs[0] < minx or smins[0] > maxx or smaxs[1] < miny or smins[1] > maxy:
                print(f"  ➜ Skipped {filename} (header bbox misses shapefile).")
                skipped += 1
                continue

            suffix = os.path.splitext(filename)[1] or ".las"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                temp_local_path = tmp.name
            print("  ➜ Copying file locally (chunked, retries on WinError 59)...")
            _copy_retry(filepath, temp_local_path)

            las = laspy.read(temp_local_path)
            x = np.asarray(las.x)
            y = np.asarray(las.y)

            bbox_mask = (x >= minx) & (x <= maxx) & (y >= miny) & (y <= maxy)
            if not np.any(bbox_mask):
                print(f"  ➜ Skipped {filename} (0 points in shapefile bbox).")
                skipped += 1
                continue

            idx = np.flatnonzero(bbox_mask)
            prepare(shp_geom)
            keep_local = contains_xy(shp_geom, x[idx], y[idx])
            keep = idx[keep_local]
            total_inside = int(keep.size)
            print(
                f"  ✓ Retained {total_inside:,} / {len(las.points):,} points "
                f"({100.0 * total_inside / max(len(las.points), 1):.1f}%)"
            )
            if total_inside == 0:
                print(f"  ➜ Skipped saving {filename} (0 points inside polygon).")
                skipped += 1
                continue

            cropped_las = las[keep]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_out:
                temp_out_path = tmp_out.name
            cropped_las.write(temp_out_path)
            _copy_retry(temp_out_path, out_filepath)
            print(f"  ✓ Saved cropped file to: {out_filepath}\n")
            done += 1

        except Exception as e:
            print(f"  ✗ Error processing {filename}: {e}\n")
            failed += 1

        finally:
            for p in (temp_local_path, temp_out_path):
                if p and os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass

    print(f"Done. cropped={done}  skipped={skipped}  failed={failed}")
    print(f"Output: {OUTPUT_DIR}")
    if failed:
        print("Re-run the same command; finished files are skipped, failed ones retry.")


def _parse_cli():
    global SHP_PATH, INPUT_DIR, OUTPUT_DIR
    p = argparse.ArgumentParser(description="Crop LAS/LAZ tiles to a shapefile.")
    p.add_argument("--shp", default=SHP_PATH, help="AOI shapefile")
    p.add_argument("--raw", "--in", dest="raw", default=INPUT_DIR, help="input LAS/LAZ folder")
    p.add_argument("--out", default=OUTPUT_DIR, help="cropped output folder")
    args = p.parse_args()
    SHP_PATH, INPUT_DIR, OUTPUT_DIR = args.shp, args.raw, args.out
    if any(x in ("", "CHANGE_ME") for x in (SHP_PATH, INPUT_DIR, OUTPUT_DIR)):
        raise SystemExit("Set SHP_PATH, INPUT_DIR, OUTPUT_DIR or pass --shp --raw --out. CHANGE_ME will not run.")


if __name__ == "__main__":
    _parse_cli()
    crop_target_laz_files()
