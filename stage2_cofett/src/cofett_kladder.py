"""cofett_kladder.py - is the cross-task drop a repetition-count effect?

The within-para2 and cross-task identification tests already use k=4 per side, so the cross-task
drop cannot be attributed to fewer repetitions. This script demonstrates that rather than asserting
it, by computing the SAME identification at k = 1, 2, 4 per side for three comparisons:

  within-para2   A from test days 5-6, B from days 7-8        (same paradigm, different days)
  cross-task     A from para1 days 1-4, B from para2          (different paradigm AND different days)
  within-para1   A from days 1-2, B from days 3-4, k<=2       (same paradigm, different days)

The third is the one that bears on the objection that a cross-task null conflates "no content
signal" with "a content signal that does not transfer across paradigm context". If para1 itself
carries no sentence-specific signal under a day-disjoint, position- and length-matched test, then
there is nothing on the para1 side available to transfer, and the transfer explanation is not
available.
"""
import os, sys, time
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cofett_epochs as ce
from cofett_cp2 import band_power, REPO
from cofett_repr import cov_tangent, time_resolved, random_cnn
from cofett_lenctl import ident_masked

FS = 250.0
NDRAW = 20


def main(subject):
    t0 = time.time()
    I = pd.read_csv(os.path.join(ce.CACHE, f"{subject}_index.csv"))
    X = np.load(os.path.join(ce.CACHE, f"{subject}_recall.npy"), mmap_mode="r")
    keep = I.recall_dur.values >= 2.80
    I = I[keep].reset_index(drop=True)
    te_sent = sorted(I[I.task == "para2"].sentence.unique())
    use = I.index[I.sentence.isin(te_sent)].values
    Xt = np.asarray(X[keep][use]); Iu = I.loc[use].reset_index(drop=True); del X

    sos = butter(4, [8, 30], btype="band", fs=FS, output="sos")
    reps = {"R1_band_power": band_power(Xt).astype(np.float32),
            "R4_time_resolved": time_resolved(Xt),
            "R5_random_cnn": random_cnn(Xt),
            "R2_covariance": cov_tangent(Xt),
            "R3_covariance_8_30": cov_tangent(sosfiltfilt(sos, Xt, axis=-1))}
    print(f"{subject}: {Xt.shape}, features built [{time.time()-t0:.0f}s]", flush=True)

    day = Iu.day.values; task = Iu.task.values
    p1d = np.unique(day[task == "para1"]); p2d = np.unique(day[task == "para2"])
    idx = {s: np.where(Iu.sentence.values == s)[0] for s in te_sent}
    pos2 = np.array([Iu.trial.values[idx[s][(task[idx[s]] == "para2")][0]] for s in te_sent])
    nch = np.array([Iu.n_chars.values[idx[s][0]] for s in te_sent])
    N = len(te_sent)
    masks = {"all": lambda i: np.ones(N, bool),
             "pos20": lambda i: np.abs(pos2 - pos2[i]) <= 20,
             "pos50_len2": lambda i: (np.abs(pos2 - pos2[i]) <= 50) & (np.abs(nch - nch[i]) <= 2)}

    # (comparison, A-pool, B-pool, max k)
    combos = [("within_para2", ("para2", p2d[:2]), ("para2", p2d[2:]), 4),
              ("cross_task",   ("para1", p1d),     ("para2", p2d),     4),
              ("within_para1", ("para1", p1d[:2]), ("para1", p1d[2:]), 2)]

    def pool(s, spec):
        tk, dys = spec
        ix = idx[s]
        return ix[(task[ix] == tk) & np.isin(day[ix], dys)]

    rows = []
    for name, Aspec, Bspec, kmax in combos:
        navail = min(min(len(pool(s, Aspec)), len(pool(s, Bspec))) for s in te_sent)
        for k in [v for v in (1, 2, 4) if v <= min(kmax, navail)]:
            for rep_name, F in reps.items():
                acc = {m: [] for m in masks}
                for d in range(NDRAW):
                    r = np.random.default_rng(11 + d)
                    A = np.stack([F[r.choice(pool(s, Aspec), k, replace=False)].mean(0) for s in te_sent])
                    B = np.stack([F[r.choice(pool(s, Bspec), k, replace=False)].mean(0) for s in te_sent])
                    for m, fn in masks.items():
                        acc[m].append(ident_masked(A, B, fn, N)[0])
                rows.append(dict(subject=subject, comparison=name, k_per_side=k, representation=rep_name,
                                 n_avail_per_side=int(navail),
                                 **{m: round(float(np.mean(v)), 4) for m, v in acc.items()},
                                 pos50_len2_sd=round(float(np.std(acc["pos50_len2"])), 4)))
            print(f"  {name} k={k}: "
                  f"all {np.mean([x['all'] for x in rows[-5:]]):.4f}  "
                  f"pos20 {np.mean([x['pos20'] for x in rows[-5:]]):.4f}  "
                  f"pos+len {np.mean([x['pos50_len2'] for x in rows[-5:]]):.4f}  [{time.time()-t0:.0f}s]", flush=True)

    pd.DataFrame(rows).to_csv(os.path.join(REPO, "results", f"kladder_{subject}.csv"), index=False)
    print("WROTE")


if __name__ == "__main__":
    main(sys.argv[1])
