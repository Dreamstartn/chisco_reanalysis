"""Build the matched read/imagined feature cache that the rung-2 sweep runs on.

Extracts the same features used by the nested test (<40 Hz band power in 5 bands +
10 time-bin log-RMS, 122 channels, 1,830 per phase) for every trial that survived
autoreject in BOTH phases, matched by sentence position via the stimulus-list
alignment. Reading epochs are cut to their final 1,651 samples so both phases span
3.302 s.

Writes chisco_matched_features.npz (float32) + chisco_matched_meta.csv.
"""
import os, sys, time
import numpy as np
import pandas as pd
from scipy.signal import welch

sys.path.insert(0, os.getcwd())
import chisco_data as cd

LOWB = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 40)]
N_SAMP = 1651
SUBJECTS = ["sub-01", "sub-02", "sub-03"]


def feats(X):
    f, P = welch(X, fs=500.0, nperseg=512, axis=2)
    bp = np.log10(np.concatenate([P[:, :, (f >= lo) & (f < hi)].sum(2) for lo, hi in LOWB],
                                 axis=1) + 1e-12)
    bins = np.array_split(np.arange(X.shape[2]), 10)
    tb = np.log10(np.concatenate([np.sqrt((X[:, :, b] ** 2).mean(2)) for b in bins], axis=1) + 1e-12)
    return np.concatenate([bp, tb], axis=1).astype(np.float32)


if __name__ == "__main__":
    stim = cd.load_stimulus_table()
    stim_by_run = {r: g.sort_values("position").text.tolist() for r, g in stim.groupby("run")}
    catmap = cd.load_category_map()
    FR, FI, metas = [], [], []
    for sub in SUBJECTS:
        t0 = time.time()
        day = cd.run_session_map().query("subject == @sub").set_index("run").day.to_dict()
        for r in range(1, 46):
            Xi, ti = cd.load_pkl_run(sub, r, task="imagine", channels=slice(0, 122))
            Xr, trd = cd.load_pkl_run(sub, r, task="read", channels=slice(0, 122))
            pi = cd.align_run_positions(ti, stim_by_run[r])
            pr = cd.align_run_positions(trd, stim_by_run[r])
            common = sorted(set(pi) & set(pr))
            ii = [pi.index(p) for p in common]; ir = [pr.index(p) for p in common]
            FI.append(feats(Xi[ii])); FR.append(feats(Xr[ir][:, :, -N_SAMP:]))
            metas.append(pd.DataFrame(dict(subject=sub, run=r, day=day[r], position=common,
                                           text=[ti[k] for k in ii])))
            del Xi, Xr
        print(f"{sub} done {time.time()-t0:.0f}s", flush=True)
    meta = pd.concat(metas, ignore_index=True)
    meta["n_chars"] = meta.text.str.len()
    meta["category"] = meta.text.map(catmap)
    FR = np.concatenate(FR); FI = np.concatenate(FI)
    assert len(meta) == len(FR) == len(FI) and meta.category.notna().all()
    np.savez_compressed("chisco_matched_features.npz", read=FR, imagined=FI)
    meta.to_csv("chisco_matched_meta.csv", index=False)
    print("cache:", FR.shape, FI.shape, len(meta),
          "| npz MB", round(os.path.getsize("chisco_matched_features.npz") / 1e6, 1))
