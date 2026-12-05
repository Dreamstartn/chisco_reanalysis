"""Re-run of the pre-registered confirmation cohort (sub-04, sub-05) after the workspace loss.

Same pipeline as confirm_cohort.py; the pairwise semantic test (H4/H5) is parallelised over
category pairs with one BLAS thread per worker. Every output is also copied to OUTPUT_MIRROR (repo_paths.py), if set
so a workspace cleanup cannot lose it again.
"""
import os, sys, time, shutil, itertools
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from threadpoolctl import threadpool_limits
sys.path.insert(0, os.getcwd())
import confirm_cohort as cc
import chisco_data as cd
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[2]))
import repo_paths as rp  # local data folders: see paths.example.cfg

MIRROR = rp.OUTPUT_MIRROR or os.path.join(os.getcwd(), "p2_confirm_mirror")
os.makedirs(MIRROR, exist_ok=True)


def mirror(fn):
    if os.path.exists(fn):
        shutil.copy(fn, os.path.join(MIRROR, fn))


def restore(fn):
    src = os.path.join(MIRROR, fn)
    if not os.path.exists(fn) and os.path.exists(src):
        shutil.copy(src, fn)


def one_pair(FR, FI, meta, sub, a, b):
    rng = np.random.default_rng([1, int(sub[-1]), a, b])
    sel = meta[(meta.subject == sub) & meta.category.isin([a, b])]
    m = sel.reset_index(drop=True); idx = sel.index.values
    R, I = FR[idx], FI[idx]; y = (m.category == b).astype(int).values
    rows = []
    with threadpool_limits(1):
        for sp in cd.day_held_out(m):
            tr, te = sp.train, sp.test
            if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
                continue
            for arm, (A, B) in cc.arms(R, I, tr, te, rng).items():
                res = cc.fit_eval(A, B, y[tr], y[te], rng)
                rows += [dict(subject=sub, cat_a=a, cat_b=b, fold=sp.name, arm=arm, labels=k,
                              balanced_accuracy=v, n_train=len(tr), n_test=len(te)) for k, v in res.items()]
    return rows


def pair_test_parallel(FR, FI, meta, workers=7):
    path = "confirm_pairs.csv"
    done = set()
    if os.path.exists(path):
        d0 = pd.read_csv(path); done = set(zip(d0.subject, d0.cat_a, d0.cat_b))
    todo = [(s, a, b) for s in cc.SUBJECTS for a, b in itertools.combinations(cc.CATS9, 2)
            if (s, a, b) not in done]
    t0 = time.time(); n = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(one_pair, FR, FI, meta, *job): job for job in todo}
        for f in as_completed(futs):
            pd.DataFrame(f.result()).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
            n += 1
            if n % 6 == 0 or n == len(todo):
                mirror(path)
                print(f"pairs {n}/{len(todo)} in {(time.time()-t0)/60:.1f} min", flush=True)
    return pd.read_csv(path)


if __name__ == "__main__":
    t0 = time.time()
    for fn in ["confirm_features.npz", "confirm_meta.csv", "confirm_skipped_runs.csv",
               "confirm_length.csv", "confirm_pairs.csv"]:
        restore(fn)
    FR, FI, meta = cc.build_cache()
    for fn in ["confirm_features.npz", "confirm_meta.csv", "confirm_skipped_runs.csv"]:
        mirror(fn)
    print("matched trials:", meta.subject.value_counts().to_dict(), flush=True)
    with threadpool_limits(4):
        cc.length_test(FR, FI, meta)
    mirror("confirm_length.csv")
    print(f"length test done at {(time.time()-t0)/60:.1f} min", flush=True)
    pair_test_parallel(FR, FI, meta)
    print(f"all done in {(time.time()-t0)/60:.0f} min", flush=True)
