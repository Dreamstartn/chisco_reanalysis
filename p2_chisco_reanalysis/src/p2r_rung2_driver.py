import os, sys, csv, time, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
import rung2_sweep as r2
r2.ADAM_STEPS = 250
r2.init_globals("chisco_matched_features.npz", "chisco_matched_meta.csv")
meta = pd.read_csv("chisco_matched_meta.csv")
per_sub_min = meta.groupby(["subject","category"]).size().unstack(fill_value=0).min(0)
SHARED = sorted(int(c) for c in per_sub_min[per_sub_min >= 150].index)
tasks = [(s,a,b) for s in np.unique(r2.SUBJ) for a,b in itertools.combinations(SHARED,2)]
PART = "p2r_rung2_folds.csv"
done = set()
if os.path.exists(PART):
    d0 = pd.read_csv(PART); done = set(map(tuple, d0[["subject","cat_a","cat_b"]].drop_duplicates().values))
todo = [t for t in tasks if t not in done]
print("shared", SHARED, "tasks", len(tasks), "todo", len(todo), flush=True)
FIELDS = ["subject","cat_a","cat_b","fold","arm","labels","n_train","n_test","balanced_accuracy"]
fh = open(PART, "a", newline="", encoding="utf-8"); wr = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
if not done: wr.writeheader()
t0 = time.time()
for i, t in enumerate(todo):
    wr.writerows(r2.run_pair(t)); fh.flush()
    print(i+1, len(todo), round(time.time()-t0), flush=True)
fh.close(); print("DONE", flush=True)
