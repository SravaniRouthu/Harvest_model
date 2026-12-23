"""
lazfromquant.py
===============
Select LAS/LAZ tiles whose bounding boxes intersect an AOI shapefile,
optionally reproject the shapefile into the LAS CRS, write a coverage PNG,
and copy matching tiles to an output folder.

Inputs
------
- Shapefile / GeoPackage AOI
- Folder of source .las/.laz tiles

Outputs
-------
- Copied intersecting tiles in the destination folder
- Optional coverage map PNG

How to run
----------
    python lazfromquant.py --shp AOI.shp --raw PATH/TO/SOURCE_TILES --out PATH/TO/HITS --map coverage.png

Set SHP_PATH / RAW_DIR / OUT_DIR / MAP_PATH in CONFIG if not using flags.
Nothing runs with CHANGE_ME defaults.
"""
import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
import geopandas as gpd
from shapely.geometry import box
from shapely.ops import unary_union
import matplotlib
matplotlib.use('Agg') # Uses a non-interactive backend to prevent GUI display crashes in terminal
import matplotlib.pyplot as plt
import laspy

def process_single_laz(laz_path, shp_union):
    try:
        with laspy.open(laz_path) as reader:
            header = reader.header
            laz_box = box(header.x_min, header.y_min, header.x_max, header.y_max)
            intersects = laz_box.intersects(shp_union)
            return (laz_path, laz_box, intersects, None)
    except Exception as e:
        return (laz_path, None, False, str(e))


def las_crs_from_file(las_path):
    with laspy.open(las_path) as reader:
        crs = reader.header.parse_crs()
    if crs is None:
        raise ValueError(f"No CRS in LAS header: {las_path}")
    return crs


def main_workflow(shp_path, laz_source_folder, output_folder, map_output_path):
    print(f"1. Loading shapefile: {shp_path}")
    gdf_shp = gpd.read_file(shp_path)
    
    if gdf_shp.empty:
        raise ValueError("The provided shapefile is empty.")
    if gdf_shp.crs is None:
        raise ValueError("Shapefile does not have a Coordinate Reference System (CRS) defined.")
    
    laz_files = [
        os.path.join(laz_source_folder, f) 
        for f in os.listdir(laz_source_folder) 
        if f.lower().endswith((".las", ".laz"))
    ]
    
    if not laz_files:
        raise FileNotFoundError(f"No .las/.laz files found in directory: {laz_source_folder}")

    las_crs = las_crs_from_file(laz_files[0])
    print(f"   shapefile CRS: {gdf_shp.crs}")
    print(f"   LAS CRS:       {las_crs}")
    if gdf_shp.crs != las_crs:
        print("   Reprojecting shapefile into LAS CRS before bbox intersect...")
        gdf_shp = gdf_shp.to_crs(las_crs)
    shp_union = unary_union(gdf_shp.geometry)
    
    print(f"2. Scanning {len(laz_files)} LAS/LAZ files in parallel across available CPU cores...")
    
    intersecting_laz = []
    laz_boxes = []
    all_laz_records = []
    
    with ProcessPoolExecutor() as executor:
        futures = {executor.submit(process_single_laz, laz_path, shp_union): laz_path for laz_path in laz_files}
        
        for future in as_completed(futures):
            laz_path, laz_box, intersects, error = future.result()
            if error:
                continue
            
            if laz_box is not None:
                all_laz_records.append({
                    'filename': os.path.basename(laz_path),
                    'geometry': laz_box,
                    'intersecting': intersects
                })
                if intersects:
                    intersecting_laz.append(laz_path)
                    laz_boxes.append(laz_box)
                    
    if not intersecting_laz:
        raise RuntimeError("Error: None of the .laz files intersect with the shapefile.")
        
    print(f"   -> Found {len(intersecting_laz)} intersecting .laz file(s).")
    
    # 3. Validating Coverage with Relaxed Tolerance
    print("3. Validating if intersecting LAZ files cover the shapefile...")
    combined_laz_union = unary_union(laz_boxes)
    
    diff = shp_union.difference(combined_laz_union)
    uncovered_area_ratio = diff.area / shp_union.area if shp_union.area > 0 else 1
    
    if uncovered_area_ratio > 0.001:
        raise RuntimeError(
            f"Validation Failed: Uncovered area ratio ({uncovered_area_ratio:.4%}) exceeds the allowed limit."
        )
    
    print(f"   -> Success: Coverage verified (Uncovered ratio: {uncovered_area_ratio:.4%})!")

    # 4. Generate Visual Coverage Map
    print(f"4. Generating visual coverage map: {map_output_path}")
    gdf_all_laz = gpd.GeoDataFrame(all_laz_records, crs=gdf_shp.crs)
    gdf_intersecting = gdf_all_laz[gdf_all_laz['intersecting'] == True]
    
    fig, ax = plt.subplots(figsize=(10, 10))
    gdf_all_laz.plot(ax=ax, facecolor='lightgray', edgecolor='gray', alpha=0.15, label='Other LAZ Tiles')
    gdf_intersecting.plot(ax=ax, facecolor='lightblue', edgecolor='blue', alpha=0.4, label='Intersecting LAZ Tiles')
    gdf_shp.plot(ax=ax, facecolor='orange', edgecolor='red', alpha=0.6, linewidth=1.5, label='AOI shapefile')
    
    plt.title("Coverage Verification: Shapefile Covered", fontsize=13)
    plt.xlabel("Easting (X)", fontsize=10)
    plt.ylabel("Northing (Y)", fontsize=10)
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.savefig(map_output_path, dpi=300, bbox_inches='tight')
    plt.close(fig) # Clean up memory
    print(f"   -> Map saved successfully to: {map_output_path}")
    
    # 5. Copy files
    os.makedirs(output_folder, exist_ok=True)
    print(f"5. Downloading/Copying {len(intersecting_laz)} verified .laz files to: {output_folder}")
    
    for laz_path in intersecting_laz:
        file_name = os.path.basename(laz_path)
        dest_path = os.path.join(output_folder, file_name)
        shutil.copy2(laz_path, dest_path)
        print(f"   - Copied: {file_name}")
        
    print("\nSuccess: Files downloaded and copied successfully!")

# --- CONFIG (overridden by --shp / --raw / --out / --map) ---
SHP_PATH = os.environ.get("SHP_PATH", "CHANGE_ME")
RAW_DIR = os.environ.get("RAW_DIR", "CHANGE_ME")
OUT_DIR = os.environ.get("OUT_DIR", "CHANGE_ME")
MAP_PATH = os.environ.get("MAP_PATH", "coverage_map.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Copy LAS/LAZ tiles that intersect an AOI shapefile.")
    p.add_argument("--shp", default=SHP_PATH, help="AOI shapefile")
    p.add_argument("--raw", "--in", dest="raw", default=RAW_DIR, help="source LAS/LAZ folder")
    p.add_argument("--out", default=OUT_DIR, help="destination folder for intersecting tiles")
    p.add_argument("--map", default=MAP_PATH, help="coverage PNG path")
    args = p.parse_args()
    if any(x in ("", "CHANGE_ME") for x in (args.shp, args.raw, args.out)):
        raise SystemExit("Set SHP_PATH, RAW_DIR, OUT_DIR or pass --shp --raw --out. CHANGE_ME will not run.")
    try:
        main_workflow(args.shp, args.raw, args.out, args.map)
    except Exception as e:
        print(f"\n[Process Stopped]: {e}")
