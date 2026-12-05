"""Streaming signal-quality pass over the Chisco preprocessed imagined-speech epochs.

Per trial:  median / max channel SD, peak-to-peak, flat channels, non-finite,
            50 Hz line ratio, 20-150 Hz muscle index (relative to 1-20 Hz).
Per run:    the above aggregated, plus a 125-channel RMS vector for drift analysis.

Writes epoch_qc_trials.csv, epoch_qc_runs.csv, channel_rms_by_run.csv.
"""
import os, sys, time
import numpy as np
import pandas as pd
from scipy.signal import welch
import concurrent.futures as cf

sys.path.insert(0, os.getcwd())
import chisco_data as cd

SUBJECTS = ["sub-01", "sub-02", "sub-03", "sub-04", "sub-05"]
FS = 500.0


def run_metrics(args):
    subject, run = args
    X, texts = cd.load_pkl_run(subject, run, channels=slice(None), dtype=np.float32)  # (n,125,1651) uV
    sd = X.std(axis=2)                                   # (n, 125)
    p2p = X.max(axis=2) - X.min(axis=2)
    finite = np.isfinite(X).all(axis=(1, 2))
    f, P = welch(X, fs=FS, nperseg=512, axis=2)          # (n, 125, nf)
    band = lambda lo, hi: P[:, :, (f >= lo) & (f < hi)].sum(axis=2)
    line = band(49, 51) / np.maximum(band(1, 100), 1e-20)
    muscle = band(20, 150) / np.maximum(band(1, 20), 1e-20)
    trials = pd.DataFrame(dict(
        subject=subject, run=run, trial=np.arange(len(X)),
        sd_median=np.median(sd, axis=1), sd_max=sd.max(axis=1),
        p2p_median=np.median(p2p, axis=1), p2p_max=p2p.max(axis=1),
        n_flat_ch=(sd < 1e-6).sum(axis=1), finite=finite,
        line_ratio=np.median(line, axis=1), muscle_index=np.median(muscle, axis=1),
        n_chars=[len(t.strip()) for t in texts]))
    pos = cd.align_run_positions(texts, STIM[run])
    trials["aligned"] = pos is not None
    trials["position"] = pos if pos is not None else -1
    chan_rms = pd.DataFrame(dict(subject=subject, run=run,
                                 channel=np.arange(X.shape[1]),
                                 rms=np.sqrt((X.astype(np.float64) ** 2).mean(axis=(0, 2)))))
    return trials, chan_rms


STIM = {r: g.sort_values("position").text.tolist() for r, g in cd.load_stimulus_table().groupby("run")}

if __name__ == "__main__":
    jobs = [(s, r) for s in SUBJECTS for r in range(1, 46)]
    t0 = time.time()
    T, C = [], []
    with cf.ThreadPoolExecutor(2) as ex:
        for i, (t, c) in enumerate(ex.map(run_metrics, jobs)):
            T.append(t); C.append(c)
            if (i + 1) % 15 == 0:
                print(f"{i+1}/{len(jobs)} runs  {time.time()-t0:.0f}s", flush=True)
    tr = pd.concat(T, ignore_index=True)
    ch = pd.concat(C, ignore_index=True)
    tr.to_csv("p2r_qc_trials.csv", index=False)
    ch.to_csv("p2r_channel_rms_by_run.csv", index=False)
    agg = (tr.groupby(["subject", "run"])
             .agg(n_trials=("trial", "size"), sd_median=("sd_median", "median"),
                  sd_p95=("sd_median", lambda s: s.quantile(.95)),
                  p2p_median=("p2p_median", "median"), p2p_max=("p2p_max", "max"),
                  line_ratio=("line_ratio", "median"), muscle_index=("muscle_index", "median"),
                  n_nonfinite=("finite", lambda s: int((~s).sum())),
                  n_flat_ch_max=("n_flat_ch", "max"), aligned=("aligned", "all")).reset_index())
    agg.to_csv("p2r_qc_runs.csv", index=False)
    print("DONE", len(tr), "trials,", len(agg), "runs,", f"{time.time()-t0:.0f}s")
