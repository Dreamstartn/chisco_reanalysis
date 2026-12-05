"""aggregate.py - collect per-training JSON files into two small CSVs."""
import csv, glob, json, os, sys
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
rows, curves = [], []
for f in sorted(glob.glob(os.path.join(src, "*.json"))):
    r = json.load(open(f)); c = r.pop("curves")
    rows.append(r)
    for e in c:
        curves.append(dict(tag=r["tag"], **e))
def write(path, recs):
    keys = []
    for r in recs:
        for k in r:
            if k not in keys: keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(recs)
write(os.path.join(out, "sweep_val.csv"), rows); write(os.path.join(out, "sweep_curves.csv"), curves)
print(len(rows), "trainings aggregated;", len(curves), "epoch rows")
