"""
lazfromusgs.py
==============
Filter a USGS 3DEP LPC URL list to tiles that intersect an AOI, then
optionally download the matching LAZ files.

Inputs
------
- Text file, one HTTPS URL per line
- AOI shapefile / GeoPackage / GeoJSON (any CRS; reprojected automatically)

Outputs
-------
- Downloaded .laz tiles in output_dir (unless --no-download)

How to run
----------
    python lazfromusgs.py urls.txt aoi.shp out_dir --year 2018
    python lazfromusgs.py urls.txt aoi.shp out_dir --year all --no-download --save-list hits.txt
    python lazfromusgs.py urls.txt aoi.shp out_dir --tile-crs EPSG:26912

Positional defaults are CHANGE_ME. Pass real paths on the command line.
Requires: geopandas, shapely, requests
"""
import argparse
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

import geopandas as gpd
import requests
from shapely.geometry import box
from shapely.ops import unary_union

# MUST set these paths to YOUR LAS/LAZ/shapefile folders before running.
# Defaults are the placeholder CHANGE_ME on purpose — nothing will run until you replace them
# or pass CLI flags / environment variables. Do not commit real machine paths.

# ---------------- DEFAULT CONFIG (all overridable from the command line) ----------------
YEAR = None            # e.g. 2018, or None / "all" for every year in the URL list
URL_LIST_PATH = os.environ.get("URL_LIST_PATH", "CHANGE_ME")  # text file, one USGS LPC URL per line
SHP_PATH = os.environ.get("SHP_PATH", "CHANGE_ME")            # AOI shapefile / gpkg / geojson
OUTPUT_DIR = os.environ.get("OUT_DIR", "CHANGE_ME")           # download destination
TILE_CRS = "auto"  # or e.g. EPSG:26912 if you know the tile-name CRS
TILE_SIZE = 1000       # tile edge length in the units of the tile CRS (1 km tiles in meters)
COORD_SCALE = 1000     # tile-name numbers are multiplied by this (names are in km -> 1000)
# ----------------------------------------------------------------------------------------


# Matches e.g. ..._w0397n3899.laz  ..._e0397n3899.laz  ..._x0397y3899.las
# group 1 = easting-like value, group 2 = northing-like value (SW corner)
TILE_RE = re.compile(r"_[a-z](\d{3,5})[a-z](\d{3,5})\.la[sz]$", re.IGNORECASE)


# ----------------------------- helpers -----------------------------
def url_filename(url: str) -> str:
    return Path(urlparse(url).path).name


def year_from_url(url: str):
    """Best-effort acquisition-year extraction from a USGS LPC path."""
    path = urlparse(url).path
    # explicit year in project name, e.g. ..._2018_B18...
    m = re.search(r"_((?:19|20)\d{2})_[A-Za-z]\d{2}", path)
    if m:
        return int(m.group(1))
    # block code like _B23_ or _B23/ -> assume 20YY
    m = re.search(r"_[BDC](\d{2})[_/]", path)
    if m:
        return 2000 + int(m.group(1))
    # any standalone 4-digit year in the folder part of the path
    folder = path.rsplit("/", 1)[0]
    m = re.search(r"(?<!\d)((?:19|20)\d{2})(?!\d)", folder)
    if m:
        return int(m.group(1))
    return None


def tile_bounds(url: str, tile_size: float, coord_scale: float):
    """Return (west, south, east, north) in tile-CRS units, or None."""
    m = TILE_RE.search(url_filename(url))
    if not m:
        return None
    west = int(m.group(1)) * coord_scale
    south = int(m.group(2)) * coord_scale
    return west, south, west + tile_size, south + tile_size


def make_tiles(records, crs):
    return gpd.GeoDataFrame(
        {"url": [r[0] for r in records]},
        geometry=[box(*r[1]) for r in records],
        crs=crs,
    )


def candidate_crs_list(aoi: gpd.GeoDataFrame):
    """Candidate CRSs for the tile coordinates, derived from where the AOI is."""
    cands = []
    ll = aoi.to_crs(4326)
    minx, miny, maxx, maxy = ll.total_bounds
    zones = set()
    for lon in (minx, (minx + maxx) / 2, maxx):
        z = int((lon + 180) // 6) + 1
        zones.update({z - 1, z, z + 1})
    zones = sorted(min(60, max(1, z)) for z in zones)
    north = (miny + maxy) / 2 >= 0
    for z in dict.fromkeys(zones):
        if north and z <= 23:
            cands.append(f"EPSG:{26900 + z}")   # NAD83 / UTM zone zN
        else:
            cands.append(f"EPSG:{32600 + z if north else 32700 + z}")  # WGS84 / UTM
    # the AOI's own CRS, if projected
    if aoi.crs is not None and aoi.crs.is_projected:
        cands.insert(0, aoi.crs.to_string())
    return list(dict.fromkeys(cands))


def detect_tile_crs(records, aoi):
    """Pick the candidate CRS that gives the most tile/AOI intersections."""
    best, best_n = None, 0
    print("Auto-detecting tile CRS (candidate: intersecting tiles):")
    for cand in candidate_crs_list(aoi):
        try:
            tiles = make_tiles(records, cand)
            aoi_u = unary_union(aoi.to_crs(cand).geometry)
            n = int(tiles.geometry.intersects(aoi_u).sum())
        except Exception as e:  # bad candidate; ignore
            print(f"  {cand}: error ({e})")
            continue
        print(f"  {cand}: {n}")
        if n > best_n:
            best, best_n = cand, n
    if best is None:
        raise SystemExit(
            "Could not auto-detect the tile CRS (0 intersections for every candidate).\n"
            "Check that the AOI overlaps the URL list, or pass --tile-crs EPSG:XXXXX "
            "(and --tile-size / --coord-scale if the tiles are not 1 km in meters)."
        )
    print(f"Using tile CRS: {best}")
    return best


def download(url: str, dest_dir: Path, retries: int = 5, chunk_size: int = 1024 * 1024):
    fname = url_filename(url).strip()
    dest = Path(dest_dir) / fname
    
    if dest.exists() and dest.stat().st_size > 0:
        return fname, "skipped (exists)"
        
    # Fixed Errno 22 by using a clean filename suffix in the destination directory
    tmp = dest.with_name(dest.name + ".downloading")
    if tmp.exists():
        try:
            tmp.unlink()
        except Exception:
            pass

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5"
    }

    last_err = None
    for attempt in range(1, retries + 1):
        try:
            print(f"  Waiting 10s before requesting {fname}...")
            time.sleep(10)
            
            with requests.get(url, headers=headers, stream=True, timeout=90) as r:
                if r.status_code == 429:
                    wait_time = 30 * attempt
                    print(f"  [Rate limited] 429 Too Many Requests for {fname}. Backing off for {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            
            if dest.exists():
                dest.unlink()
            tmp.replace(dest)
            return fname, "ok"
        except Exception as e:
            last_err = e
            if tmp.exists():
                try:
                    tmp.unlink()
                except Exception:
                    pass
            time.sleep(10 * attempt)
            
    return fname, f"FAILED: {last_err}"


# ----------------------------- main -----------------------------
def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("url_list", nargs="?", default=URL_LIST_PATH, help="text file, one URL per line")
    p.add_argument("aoi", nargs="?", default=SHP_PATH, help="shapefile / gpkg / geojson boundary")
    p.add_argument("output_dir", nargs="?", default=OUTPUT_DIR)
    p.add_argument("--year", default=str(YEAR) if YEAR else "all",
                   help="acquisition year to keep, or 'all' (default: %(default)s)")
    p.add_argument("--tile-crs", default=TILE_CRS,
                   help="CRS of tile-name coordinates: 'auto' or e.g. EPSG:26912 (default: auto)")
    p.add_argument("--aoi-crs", default=None, help="override/assign AOI CRS if the file has none")
    p.add_argument("--tile-size", type=float, default=TILE_SIZE, help="tile edge length in tile-CRS units")
    p.add_argument("--coord-scale", type=float, default=COORD_SCALE,
                   help="multiplier applied to numbers in tile names (km -> m = 1000)")
    p.add_argument("--no-download", "--intersect-only", dest="no_download", action="store_true",
                   help="only list matching URLs")
    p.add_argument("--save-list", default=None, help="write matching URLs to this text file")
    p.add_argument("--workers", type=int, default=1, help="parallel downloads (default 1 to prevent USGS 429 errors)")
    p.add_argument("--check-tile", default=None,
                   help="optional tile id (e.g. w0413n3902) to report on in diagnostics")
    return p


def main():
    args = build_parser().parse_args()

    if str(args.url_list) in ("", "CHANGE_ME") or str(args.aoi) in ("", "CHANGE_ME") or str(args.output_dir) in ("", "CHANGE_ME"):
        raise SystemExit(
            "Pass url_list, aoi, and output_dir on the command line "
            "(defaults are CHANGE_ME and will not run)."
        )
    if args.year is None or str(args.year).lower() in ("all", "any", "none"):
        year = None
    else:
        year = int(args.year)
    url_path = Path(args.url_list)
    out_dir = Path(args.output_dir)

    urls = [u.strip() for u in url_path.read_text().splitlines() if u.strip() and not u.startswith("#")]
    urls = list(dict.fromkeys(urls))  # de-duplicate, keep order
    print(f"Loaded {len(urls)} unique URLs from {url_path}")

    if year is not None:
        urls_year = [u for u in urls if year_from_url(u) == year]
        print(f"{len(urls_year)} URLs belong to {year} acquisitions")
    else:
        urls_year = urls
        print("No year filter (all acquisitions)")

    if args.check_tile:
        key = args.check_tile.lower()
        in_list = [u for u in urls if key in u.lower()]
        print(f"{args.check_tile} in URL list: {len(in_list)}")
        for u in in_list:
            print(f"  list: year={year_from_url(u)} {u}")

    records, skipped = [], 0
    for u in urls_year:
        b = tile_bounds(u, args.tile_size, args.coord_scale)
        if b is None:
            skipped += 1
        else:
            records.append((u, b))
    if skipped:
        print(f"  (skipped {skipped} URLs whose filename didn't match the tile pattern)")
    if not records:
        raise SystemExit("No URLs with parseable tile coordinates. Check the year filter / filename pattern.")

    aoi = gpd.read_file(args.aoi)
    if args.aoi_crs:
        aoi = aoi.set_crs(args.aoi_crs, allow_override=True)
    if aoi.crs is None:
        raise SystemExit("AOI has no CRS defined. Pass --aoi-crs EPSG:XXXX.")
    print(f"AOI CRS: {aoi.crs}")
    aoi = aoi[aoi.geometry.notna() & ~aoi.geometry.is_empty]

    tile_crs = detect_tile_crs(records, aoi) if str(args.tile_crs).lower() == "auto" else args.tile_crs
    tiles = make_tiles(records, tile_crs)
    print(f"{len(tiles)} tiles have parseable coordinates")

    aoi_union = unary_union(aoi.to_crs(tiles.crs).geometry)
    hits = tiles[tiles.geometry.intersects(aoi_union)].copy()
    print(f"{len(hits)} tiles intersect the AOI")
    if hits.empty:
        raise SystemExit("0 intersections. Try --tile-crs EPSG:XXXXX or check --tile-size / --coord-scale.")

    hit_names = [url_filename(u) for u in hits["url"]]
    southmost = sorted(
        hit_names,
        key=lambda n: int(TILE_RE.search(n).group(2)) if TILE_RE.search(n) else 10**9,
    )[:8]
    print(f"Southmost intersecting tiles: {southmost}")
    if args.check_tile:
        found = [n for n in hit_names if args.check_tile.lower() in n.lower()]
        print(f"{args.check_tile} in hits: {bool(found)} {found}")

    if args.save_list:
        Path(args.save_list).write_text("\n".join(hits["url"]) + "\n")
        print(f"Saved matching URL list to {args.save_list}")

    if args.no_download:
        print("Skipping download (--no-download).")
        for i, u in enumerate(hits["url"], 1):
            print(f"[{i}/{len(hits)}] {u}")
        print("Done.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {len(hits)} files to {out_dir} with {args.workers} worker(s)")
    failed = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(download, u, out_dir): u for u in hits["url"]}
        for i, fut in enumerate(as_completed(futs), 1):
            fname, status = fut.result()
            failed += status.startswith("FAILED")
            print(f"[{i}/{len(hits)}] {fname}: {status}")
    print(f"Done. {len(hits) - failed} succeeded, {failed} failed.")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()