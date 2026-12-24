# HARVEST testing

Held-out **TEST only**. Scores a trained kept/removed model on one site. Never trains and never appends the joblib store.

This folder sits next to `HARVEST/modeltrain`. Edit the `CHANGE_ME` paths in `modeltest.py` (PRE CORE LAS/LAZ, POST LAS/LAZ, unit shapefile, model). Do not commit `.las`, `.laz`, shapefile data, or `.joblib` files.

```text
python modeltest.py --status
python modeltest.py
```
