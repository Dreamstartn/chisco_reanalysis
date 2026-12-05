import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sys, numpy as np, torch
import repro_authors as R
folds = sys.argv[1].split(","); R.RESULTS = sys.argv[2]
orig = R.day_folds
R.CELLS["honest"] = (lambda meta: [f for f in orig(meta) if f[0] in folds], True)
torch.set_num_threads(int(sys.argv[3]))
R.main("sub-01", ["honest"], 0, R.DEFAULTS["epoch"])
print("DONE", flush=True)
