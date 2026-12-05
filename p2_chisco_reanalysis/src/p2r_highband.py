"""High-frequency imagined-window features (40-70, 70-120, 120-200 Hz log band power, 122 ch) for the matched trials
of chisco_matched_meta.csv (same row order). Writes p2r_highband.npy."""
import os, sys, numpy as np, pandas as pd
from scipy.signal import welch
sys.path.insert(0, os.getcwd()); import chisco_data as cd
HIGH = [(40, 70), (70, 120), (120, 200)]
meta = pd.read_csv("chisco_matched_meta.csv"); out = np.zeros((len(meta), 366), np.float32)
stim = cd.load_stimulus_table(); stim_by_run = {r: g.sort_values("position").text.tolist() for r, g in stim.groupby("run")}
for (sub, run), g in meta.groupby(["subject", "run"], sort=False):
    X, t = cd.load_pkl_run(sub, run, task="imagine", channels=slice(0, 122))
    pos = cd.align_run_positions(t, stim_by_run[run]); k = [pos.index(p) for p in g.position.values]
    f, P = welch(X[k], fs=500.0, nperseg=512, axis=2)
    out[g.index.values] = np.log10(np.concatenate([P[:, :, (f >= lo) & (f < hi)].sum(2) for lo, hi in HIGH], 1) + 1e-12)
    del X
np.save("p2r_highband.npy", out); print("done", out.shape)
