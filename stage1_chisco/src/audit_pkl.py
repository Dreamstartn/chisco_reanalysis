
"""audit_pkl.py - hash every derivative file and scan pkl epochs (Stage 1, Step 0)."""
import os, re, io, json, hashlib, pickle, time
import numpy as np, pandas as pd
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[2]))
import repo_paths as rp  # local data folders: see paths.example.cfg
PKL = rp.CHISCO_PKL_ROOT
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "audit")
rows, files, trials = [], [], []
for dp, dn, fn in os.walk(PKL):
    dn[:] = [d for d in dn if not d.startswith(".")]
    for f in sorted(fn):
        p = os.path.join(dp, f); t0 = time.time()
        b = open(p, "rb").read()
        files.append(dict(root="pkl", relpath=os.path.relpath(p, PKL), bytes=len(b), sha256=hashlib.sha256(b).hexdigest()))
        m = re.match(r"(sub-\d+)_task-(imagine|read)_run-(\d+)_eeg\.pkl$", f)
        if not m: del b; continue
        sub, task, run = m.group(1), m.group(2), int(m.group(3))
        tr = pickle.loads(b); del b
        X = np.stack([t["input_features"][0] for t in tr])  # (n,125,T) volts
        sd = X.std(axis=2)                                   # (n,125)
        rows.append(dict(subject=sub, task=task, run=run, n_epochs=len(tr), shape=str(X.shape[1:]), dtype=str(X.dtype),
                         n_nonfinite=int((~np.isfinite(X)).sum()), n_flat_chan_epochs=int((sd < 1e-12).sum()),
                         flat_rows=";".join(str(i) for i in np.where((sd < 1e-12).all(0))[0]),
                         med_sd_uV_ch0_121=round(float(np.median(sd[:, :122]) * 1e6), 3),
                         med_sd_uV_ch122_124=";".join(str(round(float(v) * 1e6, 3)) for v in np.median(sd[:, 122:], 0)),
                         max_abs_uV=round(float(np.abs(X[:, :122]).max() * 1e6), 1),
                         mean_abs_dc_uV=round(float(np.abs(X[:, :122].mean(2)).mean() * 1e6), 3),
                         secs=round(time.time() - t0, 1)))
        for k, t in enumerate(tr):
            trials.append(dict(subject=sub, task=task, run=run, epoch=k, text=t["text"].strip(),
                               med_sd_uV=round(float(np.median(sd[k, :122]) * 1e6), 3)))
        del X, tr
        print(sub, task, run, rows[-1]["n_epochs"], rows[-1]["secs"], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "pkl_runs.csv"), index=False)
pd.DataFrame(files).to_csv(os.path.join(OUT, "checksums_pkl.csv"), index=False)
pd.DataFrame(trials).to_csv(os.path.join(OUT, "pkl_trials.csv"), index=False, encoding="utf-8")
print("DONE", len(rows), len(files))
