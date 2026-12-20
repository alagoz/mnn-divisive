"""Replace the rows of re-run methods in an old results folder with the rows of a new one.

    python merge_rerun.py --old rev_out --new rev_out_G --methods "mNN-Divisive-G|geodesic" --out rev_out_v2
"""
import argparse, glob, os, re, shutil
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--old", required=True); ap.add_argument("--new", required=True)
ap.add_argument("--methods", default=None, help="regex: replace rows of these methods")
ap.add_argument("--datasets", default=None, help="regex: replace rows of these datasets")
ap.add_argument("--out", required=True)
a = ap.parse_args()
if bool(a.methods) == bool(a.datasets):
    raise SystemExit("give exactly one of --methods, --datasets")
if os.path.exists(a.out):
    raise SystemExit(f"{a.out} exists; choose a new name")
shutil.copytree(a.old, a.out)
for fn in sorted(glob.glob(os.path.join(a.new, "*", "*.csv"))):
    rel = os.path.relpath(fn, a.new); dst = os.path.join(a.out, rel)
    new = pd.read_csv(fn)
    col, rx = ("dataset", a.datasets) if a.datasets else ("method", a.methods)
    if col not in new.columns or not os.path.exists(dst):
        print(f"skip  {rel} (kept old)"); continue
    old = pd.read_csv(dst)
    drop = old[col].astype(str).str.contains(rx, regex=True)
    if not new[col].astype(str).str.contains(rx, regex=True).all():
        raise SystemExit(f"{rel}: new file has rows outside the regex")
    out = pd.concat([old[~drop], new], ignore_index=True)
    out.to_csv(dst, index=False)
    print(f"merge {rel}: replaced {drop.sum()} rows with {len(new)}")
