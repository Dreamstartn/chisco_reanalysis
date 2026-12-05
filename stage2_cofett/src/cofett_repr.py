"""cofett_repr.py - does sentence identity appear in ANY of several representations?

The Checkpoint 2 null is specific to 5-band log power. The EEG-to-EEG identification test needs no
text model, no decoder and no training, so it can be run over representations built to carry what
band power discards. For each representation the script reports:

  sentence identification  - average 4 renditions of a sentence from days 5-6, 4 from days 7-8,
                             and ask whether the second set's nearest neighbour among the 250
                             candidates is its own sentence (also with candidates restricted by
                             within-run position, and in a 16-candidate version that matches the
                             run control's resolution)
  run identification       - the same procedure on the 16 para2 runs, 4 trials per half

Representations
  R1 band power      5 bands x 124 channels (the Checkpoint 2 feature)
  R2 covariance      log-Euclidean tangent vector of the shrunk broadband channel covariance
  R3 covariance 8-30 the same on 8-30 Hz filtered data
  R4 time-resolved   5 bands x 7 windows of 0.4 s x 124 channels
  R5 random CNN      untrained: random spatial projection, random temporal filters, log power in
                     4 windows - a random-feature stand-in for a learned embedding
"""
import json, os, sys, time
import numpy as np, pandas as pd
from scipy.signal import welch, butter, sosfiltfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cofett_epochs as ce
from cofett_cp2 import band_power, REPO

FS = 250.0


def cov_tangent(X, shrink=0.05):
    n, c, t = X.shape
    iu = np.triu_indices(c)
    w = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    out = np.empty((n, len(iu[0])), np.float32)
    for i in range(n):
        A = X[i].astype(np.float64); A = A - A.mean(1, keepdims=True)
        C = (A @ A.T) / (t - 1)
        C = (1 - shrink) * C + shrink * np.trace(C) / c * np.eye(c)
        lam, V = np.linalg.eigh(C)
        L = (V * np.log(np.maximum(lam, 1e-12))) @ V.T
        out[i] = (L[iu] * w).astype(np.float32)
    return out


def time_resolved(X, nwin=7):
    n, c, t = X.shape
    k = t // nwin
    return np.concatenate([band_power(X[:, :, j * k:(j + 1) * k]) for j in range(nwin)], 1).astype(np.float32)


def random_cnn(X, seed=0, nsp=32, nf=16, nwin=4):
    r = np.random.default_rng(seed)
    n, c, t = X.shape
    W = r.standard_normal((nsp, c)) / np.sqrt(c)
    F = r.standard_normal((nf, 65)) * np.hanning(65)[None, :]
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    k = t // nwin
    out = np.empty((n, nsp * nf * nwin), np.float32)
    for a in range(0, n, 256):
        b = min(a + 256, n)
        S = np.einsum("sc,nct->nst", W, X[a:b].astype(np.float32))
        Z = np.fft.irfft(np.fft.rfft(S, axis=-1)[:, :, None, :] * np.fft.rfft(F, n=t, axis=-1)[None, None], n=t, axis=-1)
        P = np.stack([np.log10((Z[..., j * k:(j + 1) * k] ** 2).mean(-1) + 1e-12) for j in range(nwin)], -1)
        out[a:b] = P.reshape(b - a, -1)
    return out


def ident(A, B, pos=None, win=None, nsub=None, seed=0):
    A = A - A.mean(0); B = B - B.mean(0)
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    S = A @ B.T; N = len(S); v = []
    r = np.random.default_rng(seed)
    for i in range(N):
        if nsub is not None:
            for _ in range(20):
                m = np.zeros(N, bool); m[i] = True
                m[r.choice(np.delete(np.arange(N), i), nsub - 1, replace=False)] = True
                v.append((m.sum() - ((S[i][m] > S[i, i]).sum() + 1)) / (m.sum() - 1))
            continue
        m = np.ones(N, bool) if win is None else (np.abs(pos - pos[i]) <= win)
        if m.sum() < 5: continue
        v.append((m.sum() - ((S[i][m] > S[i, i]).sum() + 1)) / (m.sum() - 1))
    return float(np.mean(v))


def main(subject):
    t0 = time.time()
    I = pd.read_csv(os.path.join(ce.CACHE, f"{subject}_index.csv"))
    X = np.load(os.path.join(ce.CACHE, f"{subject}_recall.npy"), mmap_mode="r")
    keep = I.recall_dur.values >= 2.80
    I = I[keep].reset_index(drop=True)
    te = I.index[I.task == "para2"].values
    Xt = np.asarray(X[keep][te]); Ite = I.loc[te].reset_index(drop=True)
    del X
    print(f"{subject}: {Xt.shape} para2 trials [{time.time()-t0:.0f}s]", flush=True)

    sos = butter(4, [8, 30], btype="band", fs=FS, output="sos")
    reps = {}
    reps["R1_band_power"] = band_power(Xt).astype(np.float32)
    print("R1", reps["R1_band_power"].shape, f"[{time.time()-t0:.0f}s]", flush=True)
    reps["R4_time_resolved"] = time_resolved(Xt)
    print("R4", reps["R4_time_resolved"].shape, f"[{time.time()-t0:.0f}s]", flush=True)
    reps["R5_random_cnn"] = random_cnn(Xt)
    print("R5", reps["R5_random_cnn"].shape, f"[{time.time()-t0:.0f}s]", flush=True)
    reps["R2_covariance"] = cov_tangent(Xt)
    print("R2", reps["R2_covariance"].shape, f"[{time.time()-t0:.0f}s]", flush=True)
    reps["R3_covariance_8_30"] = cov_tangent(sosfiltfilt(sos, Xt, axis=-1))
    print("R3", reps["R3_covariance_8_30"].shape, f"[{time.time()-t0:.0f}s]", flush=True)

    te_sent = sorted(Ite.sentence.unique())
    rows_of = {s: np.where(Ite.sentence.values == s)[0] for s in te_sent}
    pos = np.array([Ite.trial.values[rows_of[s][0]] for s in te_sent])
    day = Ite.day.values; d_lo, d_hi = np.unique(day)[:2], np.unique(day)[2:]
    runid = Ite.day.values.astype(str) + "_" + Ite.run.values.astype(str)
    runs = sorted(set(runid))

    NDRAW = 20   # the run control has only 16 candidates, so a single draw is noisy
    picks = []
    for d in range(NDRAW):
        r = np.random.default_rng(11 + d)
        sp = [(r.choice(rows_of[s][np.isin(day[rows_of[s]], d_lo)], 4, replace=False),
               r.choice(rows_of[s][np.isin(day[rows_of[s]], d_hi)], 4, replace=False)) for s in te_sent]
        rp = []
        for q in runs:
            ix = np.where(runid == q)[0]; pp = r.permutation(ix)
            rp.append((pp[:4], pp[4:8]))
        picks.append((sp, rp))

    out = []
    for name, F in reps.items():
        acc = {k: [] for k in ("sentence_250", "sentence_pos20", "sentence_16cand", "run_16")}
        for d, (sp, rp) in enumerate(picks):
            A = np.stack([F[a].mean(0) for a, _ in sp]); Bm = np.stack([F[b].mean(0) for _, b in sp])
            Ar = np.stack([F[a].mean(0) for a, _ in rp]); Br = np.stack([F[b].mean(0) for _, b in rp])
            acc["sentence_250"].append(ident(A, Bm))
            acc["sentence_pos20"].append(ident(A, Bm, pos, win=20))
            acc["sentence_16cand"].append(ident(A, Bm, nsub=16, seed=d))
            acc["run_16"].append(ident(Ar, Br))
        rec = dict(representation=name, dims=int(F.shape[1]), n_draw=NDRAW)
        for k, v in acc.items():
            rec[k] = round(float(np.mean(v)), 4); rec[k + "_sd"] = round(float(np.std(v)), 4)
        out.append(rec)
        print(rec, f"[{time.time()-t0:.0f}s]", flush=True)

    D = pd.DataFrame(out).sort_values("representation")
    D.to_csv(os.path.join(REPO, "results", f"repr_{subject}.csv"), index=False)
    json.dump(dict(subject=subject, n_test_trials=int(len(Xt)), n_items=len(te_sent),
                   rows=D.to_dict("records"), seconds=round(time.time() - t0, 1)),
              open(os.path.join(REPO, "results", f"repr_{subject}.json"), "w"), indent=1)
    print("WROTE")


if __name__ == "__main__":
    main(sys.argv[1])
