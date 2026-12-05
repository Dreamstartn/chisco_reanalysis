"""cofett_cross.py - cross-task identification: para1 renditions against para2 renditions.

The residual identification in sub-02 survives day, position and length matching WITHIN para2. The
strongest remaining test is across tasks: the 252 test sentences also appear in para1 (days 1-4),
in a DIFFERENT within-run order. Identifying a sentence's para2 average from its para1 average
therefore shares neither the recording days nor the within-run position.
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
    use = I.index[I.sentence.isin(te_sent)].values          # para1 AND para2 trials of those sentences
    Xt = np.asarray(X[keep][use]); Iu = I.loc[use].reset_index(drop=True); del X
    print(f"{subject}: {Xt.shape}, para1 {int((Iu.task=='para1').sum())} / para2 {int((Iu.task=='para2').sum())}"
          f" [{time.time()-t0:.0f}s]", flush=True)

    sos = butter(4, [8, 30], btype="band", fs=FS, output="sos")
    reps = {"R1_band_power": band_power(Xt).astype(np.float32),
            "R4_time_resolved": time_resolved(Xt),
            "R5_random_cnn": random_cnn(Xt),
            "R2_covariance": cov_tangent(Xt),
            "R3_covariance_8_30": cov_tangent(sosfiltfilt(sos, Xt, axis=-1))}
    print(f"features built [{time.time()-t0:.0f}s]", flush=True)

    p1 = {s: np.where((Iu.sentence.values == s) & (Iu.task.values == "para1"))[0] for s in te_sent}
    p2 = {s: np.where((Iu.sentence.values == s) & (Iu.task.values == "para2"))[0] for s in te_sent}
    nch = np.array([Iu.n_chars.values[p2[s][0]] for s in te_sent])
    pos2 = np.array([Iu.trial.values[p2[s][0]] for s in te_sent])
    N = len(te_sent)
    masks = {"all": lambda i: np.ones(N, bool),
             "len1": lambda i: np.abs(nch - nch[i]) <= 1,
             "pos20_para2": lambda i: np.abs(pos2 - pos2[i]) <= 20,
             "pos50_len2": lambda i: (np.abs(pos2 - pos2[i]) <= 50) & (np.abs(nch - nch[i]) <= 2)}

    out = []
    for name, F in reps.items():
        acc = {k: [] for k in masks}
        for d in range(20):
            r = np.random.default_rng(11 + d)
            A = np.stack([F[p1[s]].mean(0) for s in te_sent])                       # all 4 para1 renditions
            Bm = np.stack([F[r.choice(p2[s], 4, replace=False)].mean(0) for s in te_sent])
            for k, fn in masks.items():
                acc[k].append(ident_masked(A, Bm, fn, N)[0])
        rec = dict(subject=subject, representation=name,
                   **{k: round(float(np.mean(v)), 4) for k, v in acc.items()})
        out.append(rec); print(rec, f"[{time.time()-t0:.0f}s]", flush=True)

    pd.DataFrame(out).to_csv(os.path.join(REPO, "results", f"cross_{subject}.csv"), index=False)
    print("WROTE")


if __name__ == "__main__":
    main(sys.argv[1])
