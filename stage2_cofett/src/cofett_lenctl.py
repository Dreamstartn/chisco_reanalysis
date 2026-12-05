"""cofett_lenctl.py - is the residual above-chance identification sentence identity or length?

The 2.80 s crop makes every epoch the same length, but it does not make them comparable: for a
6-character sentence the window runs past the imagined speech into rest, while for a 20-character
sentence it is all speech. Two renditions of the same sentence therefore share a speech/rest
profile that a different-length sentence does not, and that alone could support identification.

This repeats the EEG-to-EEG identification with the candidate set restricted by character count,
alone and together with the position restriction.
"""
import json, os, sys, time
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cofett_epochs as ce
from cofett_cp2 import band_power, REPO
from cofett_repr import cov_tangent, time_resolved, random_cnn

FS = 250.0


def ident_masked(A, B, mask_fn, N):
    A = A - A.mean(0); B = B - B.mean(0)
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    S = A @ B.T; v = []; used = 0; ncand = []
    for i in range(N):
        m = mask_fn(i)
        if m.sum() < 5: continue
        used += 1; ncand.append(int(m.sum()))
        v.append((m.sum() - ((S[i][m] > S[i, i]).sum() + 1)) / (m.sum() - 1))
    return float(np.mean(v)), used, float(np.mean(ncand))


def main(subject):
    t0 = time.time()
    I = pd.read_csv(os.path.join(ce.CACHE, f"{subject}_index.csv"))
    X = np.load(os.path.join(ce.CACHE, f"{subject}_recall.npy"), mmap_mode="r")
    keep = I.recall_dur.values >= 2.80
    I = I[keep].reset_index(drop=True)
    te = I.index[I.task == "para2"].values
    Xt = np.asarray(X[keep][te]); Ite = I.loc[te].reset_index(drop=True); del X

    sos = butter(4, [8, 30], btype="band", fs=FS, output="sos")
    reps = {"R1_band_power": band_power(Xt).astype(np.float32),
            "R4_time_resolved": time_resolved(Xt),
            "R5_random_cnn": random_cnn(Xt),
            "R2_covariance": cov_tangent(Xt),
            "R3_covariance_8_30": cov_tangent(sosfiltfilt(sos, Xt, axis=-1))}
    print(f"{subject}: features built [{time.time()-t0:.0f}s]", flush=True)

    te_sent = sorted(Ite.sentence.unique())
    rows_of = {s: np.where(Ite.sentence.values == s)[0] for s in te_sent}
    pos = np.array([Ite.trial.values[rows_of[s][0]] for s in te_sent])
    nch = np.array([Ite.n_chars.values[rows_of[s][0]] for s in te_sent])
    day = Ite.day.values; d_lo, d_hi = np.unique(day)[:2], np.unique(day)[2:]
    N = len(te_sent)

    masks = {
        "all": lambda i: np.ones(N, bool),
        "pos20": lambda i: np.abs(pos - pos[i]) <= 20,
        "len1": lambda i: np.abs(nch - nch[i]) <= 1,
        "len0": lambda i: nch == nch[i],
        "pos50_len2": lambda i: (np.abs(pos - pos[i]) <= 50) & (np.abs(nch - nch[i]) <= 2),
        "pos100_len1": lambda i: (np.abs(pos - pos[i]) <= 100) & (np.abs(nch - nch[i]) <= 1),
    }

    out = []
    for name, F in reps.items():
        acc = {k: [] for k in masks}; meta = {}
        for d in range(20):
            r = np.random.default_rng(11 + d)
            A, Bm = [], []
            for s in te_sent:
                ix = rows_of[s]
                A.append(F[r.choice(ix[np.isin(day[ix], d_lo)], 4, replace=False)].mean(0))
                Bm.append(F[r.choice(ix[np.isin(day[ix], d_hi)], 4, replace=False)].mean(0))
            A = np.stack(A); Bm = np.stack(Bm)
            for k, fn in masks.items():
                v, used, nc = ident_masked(A, Bm, fn, N)
                acc[k].append(v); meta[k] = (used, round(nc, 1))
        rec = dict(subject=subject, representation=name)
        for k in masks:
            rec[k] = round(float(np.mean(acc[k])), 4)
            rec[k + "_n_items"] = meta[k][0]; rec[k + "_n_cand"] = meta[k][1]
        out.append(rec); print({k: v for k, v in rec.items() if not k.endswith("_n_cand")},
                               f"[{time.time()-t0:.0f}s]", flush=True)

    D = pd.DataFrame(out)
    D.to_csv(os.path.join(REPO, "results", f"lenctl_{subject}.csv"), index=False)
    print("WROTE")


if __name__ == "__main__":
    main(sys.argv[1])
