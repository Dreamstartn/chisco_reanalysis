"""Rung 2 of the decodability ladder, in nested form: coarse semantic category pairs.

For every pair of sufficiently-populated semantic categories, classify category A vs B
under day-held-out folds, with four feature arms and a shuffled-label control in each:

  read only                    reading window alone
  imagined only                imagined window alone
  read + imagined              both, trial-correctly paired
  read + mismatched imagined   both, imagined block permuted across trials

The real question is never "does category decode from the imagined window" but "does it
decode beyond the same trial's reading window" — so the headline statistic is
(read + imagined) minus (read + mismatched imagined), which holds feature count fixed
and destroys only the trial correspondence.

Self-contained: numpy + stdlib only (no pandas, no sklearn, no scipy.optimize — the
classifier is full-batch Adam softmax regression).

Usage: python3 rung2_sweep.py <features.npz> <meta.csv> <out.csv> [n_workers]
"""
import csv
import itertools
import os
import sys
from multiprocessing import Pool

import numpy as np

MIN_PER_CATEGORY = 120      # matched trials per subject for a category to enter the sweep
ADAM_STEPS = 300
L2 = 20.0
SEED = 0


def softmax_fit(X, y, n_classes=2, l2=L2, steps=ADAM_STEPS, lr=0.05):
    n, d = X.shape
    Y = np.zeros((n, n_classes)); Y[np.arange(n), y] = 1.0
    W = np.zeros((d, n_classes)); b = np.zeros(n_classes)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        Z = X @ W + b; Z -= Z.max(1, keepdims=True)
        E = np.exp(Z); P = E / E.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = X.T @ G + l2 * W / n; gb = G.sum(0)
        mW = b1 * mW + (1 - b1) * gW; vW = b2 * vW + (1 - b2) * gW ** 2
        mb = b1 * mb + (1 - b1) * gb; vb = b2 * vb + (1 - b2) * gb ** 2
        W -= lr * (mW / (1 - b1 ** t)) / (np.sqrt(vW / (1 - b2 ** t)) + eps)
        b -= lr * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + eps)
    return W, b


def balanced_accuracy(Xtr, ytr, Xte, yte):
    mu = Xtr.mean(0, keepdims=True); sd = Xtr.std(0, keepdims=True) + 1e-8
    W, b = softmax_fit((Xtr - mu) / sd, ytr)
    pred = (((Xte - mu) / sd) @ W + b).argmax(1)
    return float(np.mean([(pred[yte == c] == c).mean() for c in (0, 1) if (yte == c).any()]))


def run_pair(args):
    subject, ca, cb = args
    rng = np.random.default_rng(abs(hash((subject, ca, cb))) % (2 ** 31))
    sel = (SUBJ == subject) & np.isin(CAT, (ca, cb))
    idx = np.where(sel)[0]
    y = (CAT[idx] == cb).astype(np.int64)
    days = DAY[idx]
    out = []
    for day in np.unique(days):
        te = idx[days == day]; tr = idx[days != day]
        yte = y[days == day]; ytr = y[days != day]
        if min(np.bincount(ytr, minlength=2)) < 10 or min(np.bincount(yte, minlength=2)) < 5:
            continue
        ptr = rng.permutation(len(tr)); pte = rng.permutation(len(te))
        arms = {
            "read only": (FR[tr], FR[te]),
            "imagined only": (FI[tr], FI[te]),
            "read + imagined": (np.hstack([FR[tr], FI[tr]]), np.hstack([FR[te], FI[te]])),
            "read + mismatched imagined": (np.hstack([FR[tr], FI[tr][ptr]]),
                                           np.hstack([FR[te], FI[te][pte]])),
        }
        for arm, (A, B) in arms.items():
            for shuffled in (False, True):
                t = rng.permutation(ytr) if shuffled else ytr
                out.append(dict(subject=subject, cat_a=int(ca), cat_b=int(cb), fold=int(day),
                                arm=arm, labels="shuffled" if shuffled else "real",
                                n_train=len(tr), n_test=len(te),
                                balanced_accuracy=balanced_accuracy(A, t, B, yte)))
    return out


def init_globals(npz_path, meta_path):
    global FR, FI, SUBJ, CAT, DAY
    z = np.load(npz_path)
    FR = np.ascontiguousarray(z["read"], dtype=np.float64)
    FI = np.ascontiguousarray(z["imagined"], dtype=np.float64)
    subj, cat, day = [], [], []
    with open(meta_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            subj.append(row["subject"]); cat.append(int(float(row["category"]))); day.append(int(row["day"]))
    SUBJ = np.array(subj); CAT = np.array(cat); DAY = np.array(day)
    assert len(SUBJ) == len(FR) == len(FI), (len(SUBJ), FR.shape, FI.shape)


if __name__ == "__main__":
    npz_path, meta_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    n_workers = int(sys.argv[4]) if len(sys.argv) > 4 else os.cpu_count()
    init_globals(npz_path, meta_path)
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    tasks = []
    for subject in np.unique(SUBJ):
        counts = {c: int(((SUBJ == subject) & (CAT == c)).sum()) for c in np.unique(CAT)}
        usable = sorted([c for c, n in counts.items() if n >= MIN_PER_CATEGORY])
        print(f"{subject}: {len(usable)} categories with >={MIN_PER_CATEGORY} matched trials "
              f"({len(usable)*(len(usable)-1)//2} pairs)", flush=True)
        tasks += [(subject, a, b) for a, b in itertools.combinations(usable, 2)]
    print(f"total pair-subject tasks: {len(tasks)}  workers: {n_workers}", flush=True)

    chunks = []
    for ti, t in enumerate(tasks):
        chunks.append(run_pair(t))
        if ti % 10 == 0: print(f"  task {ti}/{len(tasks)}", flush=True)
    rows = [r for ch in chunks for r in ch]
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    print(f"wrote {len(rows)} rows to {out_path}", flush=True)

    # quick on-host summary so the log carries the answer even before transfer
    import collections
    agg = collections.defaultdict(list)
    for r in rows:
        agg[(r["arm"], r["labels"])].append(r["balanced_accuracy"])
    for (arm, lab), v in sorted(agg.items()):
        print(f"  {arm:28s} {lab:9s} mean={np.mean(v):.4f}  n={len(v)}", flush=True)
