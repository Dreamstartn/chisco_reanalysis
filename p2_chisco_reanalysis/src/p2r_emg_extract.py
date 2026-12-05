"""Per-trial EMG power from the raw Chisco EDFs (reviewer point 6).

The release's raw recordings carry an EMG channel that the authors' preprocessing drops. We
extract, for every trial of every run, the log RMS of that channel in the reading window
(0-5 s after onset), the imagined window (5-8.302 s) and the rest window (8.302-10.077 s),
plus the 20-150 Hz band power of the imagined window. Trials are indexed by their position in
the run's stimulus list, which is how the analysis metadata identifies them.

Output: p2r_emg_trials.csv  (subject, run, position, emg_* )
"""
import os, re, numpy as np, pandas as pd, mne
from scipy.signal import welch
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[2]))
import repo_paths as rp  # local data folders: see paths.example.cfg
RAW = rp.CHISCO_RAW_ROOT
FS, CYCLE = 1000.0, 10.077
W = {"read": (0.0, 5.0), "imagined": (5.0, 8.302), "rest": (8.302, 10.0)}
rows = []
files = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(RAW) for f in fs if f.lower().endswith(".edf"))
for n, p in enumerate(files, 1):
    m = re.search(r"(sub-\d+)_ses-(\d+)_task-imagine_run-(\d+)", os.path.basename(p))
    if not m:
        continue
    sub, run = m.group(1), int(m.group(3))
    try:
        r = mne.io.read_raw_edf(p, preload=False, verbose="ERROR")
        if "EMG" not in r.ch_names:
            continue
        emg = r.get_data(picks=["EMG"])[0]
        trig = r.get_data(picks=["Trigger"])[0]
    except Exception as e:
        print("SKIP", os.path.basename(p), e, flush=True); continue
    on = np.where((trig[1:] == 65380) & (np.diff(trig) != 0))[0] + 1
    for k, s0 in enumerate(on):
        d = dict(subject=sub, run=run, position=k)
        ok = True
        for nm, (a, b) in W.items():
            i, j = int(s0 + a*FS), int(s0 + b*FS)
            if j > len(emg): ok = False; break
            seg = emg[i:j]
            d["emg_logrms_" + nm] = float(np.log(np.sqrt((seg**2).mean()) + 1e-12))
        if not ok:
            continue
        i, j = int(s0 + 5.0*FS), int(s0 + 8.302*FS)
        f, P = welch(emg[i:j], fs=FS, nperseg=1024)
        hi = P[(f >= 20) & (f <= 150)].sum(); lo = P[(f >= 1) & (f < 20)].sum()
        d["emg_muscle_ratio"] = float(hi / (lo + 1e-20))
        rows.append(d)
    if n % 20 == 0:
        print(n, len(files), len(rows), flush=True)
D = pd.DataFrame(rows)
D.to_csv("p2r_emg_trials.csv", index=False)
print("trials", len(D), "runs", D.groupby(["subject","run"]).ngroups, flush=True)
