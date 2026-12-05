"""cofett_para1_ident.py - within-para1 EEG-to-EEG identification, matched on PARA1 position.

In cofett_kladder.py the position masks are built from para2 within-run position. For the
within-para1 arm that is the wrong variable: para1 presents the sentences in a different order, so
matching on para2 position is not a positional control there. This recomputes that arm with para1
position, which is the variable that is confounded with identity inside para1.

Bears on: does para1 carry a sentence-specific signal at all? If it does not, then a cross-task
null cannot be explained as "a content signal that does not transfer across paradigm context",
because there is nothing on the para1 side to transfer.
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


def main(subject):
    t0 = time.time()
    I = pd.read_csv(os.path.join(ce.CACHE, f"{subject}_index.csv"))
    X = np.load(os.path.join(ce.CACHE, f"{subject}_recall.npy"), mmap_mode="r")
    keep = I.recall_dur.values >= 2.80
    I = I[keep].reset_index(drop=True)
    te_sent = sorted(I[I.task == "para2"].sentence.unique())
    use = I.index[(I.sentence.isin(te_sent)) & (I.task == "para1")].values
    Xt = np.asarray(X[keep][use]); Iu = I.loc[use].reset_index(drop=True); del X

    sos = butter(4, [8, 30], btype="band", fs=FS, output="sos")
    reps = {"R1_band_power": band_power(Xt).astype(np.float32),
            "R4_time_resolved": time_resolved(Xt),
            "R5_random_cnn": random_cnn(Xt),
            "R2_covariance": cov_tangent(Xt),
            "R3_covariance_8_30": cov_tangent(sosfiltfilt(sos, Xt, axis=-1))}
    print(f"{subject}: para1 only {Xt.shape}, features built [{time.time()-t0:.0f}s]", flush=True)

    day = Iu.day.values; dys = np.unique(day)
    idx = {s: np.where(Iu.sentence.values == s)[0] for s in te_sent}
    # para1 within-day position: run and trial are fixed per sentence across the four days
    pos1 = np.array([(Iu.run.values[idx[s][0]] - 1) * 281 + Iu.trial.values[idx[s][0]] for s in te_sent])
    nch = np.array([Iu.n_chars.values[idx[s][0]] for s in te_sent])
    N = len(te_sent)
    assert len(dys) == 4, dys
    masks = {"all": lambda i: np.ones(N, bool),
             "pos20_para1": lambda i: np.abs(pos1 - pos1[i]) <= 20,
             "pos50_len2_para1": lambda i: (np.abs(pos1 - pos1[i]) <= 50) & (np.abs(nch - nch[i]) <= 2)}

    rows = []
    for k in (1, 2):
        for rep_name, F in reps.items():
            acc = {m: [] for m in masks}
            for d in range(20):
                r = np.random.default_rng(11 + d)
                A = np.stack([F[r.choice(idx[s][np.isin(day[idx[s]], dys[:2])], k, replace=False)].mean(0) for s in te_sent])
                B = np.stack([F[r.choice(idx[s][np.isin(day[idx[s]], dys[2:])], k, replace=False)].mean(0) for s in te_sent])
                for m, fn in masks.items():
                    acc[m].append(ident_masked(A, B, fn, N)[0])
            rows.append(dict(subject=subject, k_per_side=k, representation=rep_name,
                             **{m: round(float(np.mean(v)), 4) for m, v in acc.items()}))
        print(f"  within_para1 (para1 positions) k={k}: "
              f"all {np.mean([x['all'] for x in rows[-5:]]):.4f}  "
              f"pos20 {np.mean([x['pos20_para1'] for x in rows[-5:]]):.4f}  "
              f"pos+len {np.mean([x['pos50_len2_para1'] for x in rows[-5:]]):.4f}  [{time.time()-t0:.0f}s]", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(REPO, "results", f"para1_ident_{subject}.csv"), index=False)
    print("WROTE")


if __name__ == "__main__":
    main(sys.argv[1])
