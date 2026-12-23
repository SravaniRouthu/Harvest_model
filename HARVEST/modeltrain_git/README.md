# LiDAR harvest-model pipeline

Python scripts to go from **LAS/LAZ + a unit shapefile** to a **tree-level kept/removed model**.

This folder is meant for GitHub. **There are no real project paths in the code.** Every LAS/LAZ/shapefile location is `CHANGE_ME/...`. The scripts will refuse to run until you point them at **your** files.

Do not commit `.laz`, `.las`, `.shp` data, or `.joblib` models.

---

## You must change paths

Before any script that reads point clouds:

1. Open the `.py` file.
2. Find the **CONFIG** block at the top (or the `if __name__ == "__main__"` block).
3. Replace every `CHANGE_ME/path/to/...` with a folder or file **on your machine**.
4. Or pass CLI flags where they exist (`--raw`, `--out`, USGS positional args).

If you leave `CHANGE_ME` in place, the script exits with a short error instead of looking for someone else’s network share.

---

## Pipeline (order)

```
1. lazfromusgs.py  OR  lazfromquant1.py
        download / copy LAS/LAZ tiles that intersect your shapefile
2. croplazfiles.py
        crop those tiles to the polygon (points inside the SHP)
3. makinggrids.py
        cut land into ~500–600 m CORE tiles with a 40 m overlap buffer
4. SegmentAnyTree (not in this folder)
        label trees per tile (PredInstance extra dimension)
5. bufferhandling.py
        resolve overlap buffers → one global_tree_id per tree → OUT_DIR/core
6. modeltrain.py  (uses modeltreattype.py)
        PRE features + POST labels → XGBoost kept/removed
```

Step 4 is a separate Docker/SAT workflow. This repo only handles the Python around it.

---

## Scripts

| File | What it does | Paths you set |
|------|----------------|---------------|
| `lazfromusgs.py` | From a text file of USGS LPC URLs, keep tiles that intersect your AOI and download them. | `URL_LIST_PATH`, `SHP_PATH`, `OUTPUT_DIR` (or CLI: `python lazfromusgs.py urls.txt aoi.shp out_dir --year 2019`) |
| `lazfromquant1.py` | Scan a folder of LAS/LAZ, copy tiles whose **header bbox** intersects the shapefile. Does **not** crop points. | `shapefile_path`, `source_laz_dir`, `destination_laz_dir`, `map_image_path` in `__main__` |
| `croplazfiles.py` | Keep only points **inside** the shapefile; write cropped LAS/LAZ. | `SHP_PATH`, `INPUT_DIR`, `OUTPUT_DIR` |
| `makinggrids.py` | Tile the AOI (~500–600 m cores, 40 m buffer) and extract LAS/LAZ per tile. | `SHP_PATH`, `IN_DIR`, `OUT_DIR` |
| `bufferhandling.py` | After SAT: match trees across overlapping tiles, write `global_tree_id`, CORE mosaic. | `RAW_DIR` (SAT tiles), `OUT_DIR` (or `--raw` / `--out`) |
| `modeltreattype.py` | Helpers for PRE/POST merge, tree metrics, 2 m stem-disk labels, Rx fields. Also runnable as its own model. | `SITES` `PRE_DIR` / `POST_DIR` / shapefiles, `OUT_DIR` |
| `modeltrain.py` | Neighborhood + intensity + BAT + Treat_Type model. Imports `modeltreattype`. | `SITES` `PRE_DIR` / `POST_DIR` / `SHP`, `OUT_DIR` |

---

## Example: one site from scratch

Edit paths first, then:

```text
python lazfromquant1.py
python croplazfiles.py
python makinggrids.py
# run SegmentAnyTree on the grid tiles
python bufferhandling.py --raw path/to/sat_tiles --out path/to/globalid_out
python modeltrain.py --site site_a
```

`modeltrain.py` expects PRE CORE tiles with a tree-id extra dimension (`global_tree_id` or `PredInstance`) and POST LAS/LAZ for labels only.

---

## Python packages

See `requirements.txt`. Optional: `cupy-cuda12x` for GPU in `bufferhandling.py`.

---

## What not to put on GitHub

- LAS/LAZ point clouds  
- shapefile datasets (unless you have rights and they are small)  
- `*.joblib` trained stores  
- logs, QC PNGs, `__pycache__`  

`.gitignore` already excludes those.
