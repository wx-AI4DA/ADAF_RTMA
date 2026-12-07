"""adaf_vs0 step 2: compare our inference files with upstream's for the same hours.

Usage: python compare.py OURS_DIR UPSTREAM_DIR   (run on a compute node)
Prints, per variable over all matched files: bit-identical file count, max |diff|, RMSE, and RMS of
the upstream field for scale.
"""
import glob
import os
import sys

import numpy as np
import xarray as xr

ours_dir, up_dir = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(os.path.join(ours_dir, "*.nc")))
stats = {}
for f in files:
    g = os.path.join(up_dir, os.path.basename(f))
    if not os.path.exists(g):
        print("no upstream file for", os.path.basename(f))
        continue
    with xr.open_dataset(f) as a, xr.open_dataset(g) as b:
        if set(a.data_vars) != set(b.data_vars):
            print(os.path.basename(f), "variables differ:", set(a.data_vars) ^ set(b.data_vars))
        for v in sorted(set(a.data_vars) & set(b.data_vars)):
            x, y = a[v].values.astype(np.float64), b[v].values.astype(np.float64)
            s = stats.setdefault(v, dict(n=0, same=0, maxd=0.0, se=0.0, ss=0.0, cnt=0))
            s["n"] += 1
            s["same"] += int(np.array_equal(x, y, equal_nan=True))
            ok = np.isfinite(x) & np.isfinite(y)
            if (np.isfinite(x) != np.isfinite(y)).any():
                print(os.path.basename(f), v, "NaN pattern differs")
            d = x[ok] - y[ok]
            if d.size:
                s["maxd"] = max(s["maxd"], float(np.abs(d).max()))
                s["se"] += float((d * d).sum()); s["ss"] += float((y[ok] ** 2).sum()); s["cnt"] += d.size
print(f"{len(files)} files")
print(f"{'variable':28s} {'identical':>10s} {'max|diff|':>12s} {'rmse':>12s} {'rms(upstream)':>14s}")
for v, s in stats.items():
    c = max(s["cnt"], 1)
    print(f"{v:28s} {s['same']:>4d}/{s['n']:<5d} {s['maxd']:12.4g} {np.sqrt(s['se']/c):12.4g} {np.sqrt(s['ss']/c):14.4g}")
