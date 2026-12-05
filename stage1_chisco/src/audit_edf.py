
"""audit_edf.py - hash every raw file and read EDF headers + trigger streams (Stage 1, Step 0)."""
import os, sys, re, json, hashlib, collections, time
import numpy as np, pandas as pd, mne
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[2]))
import repo_paths as rp  # local data folders: see paths.example.cfg
RAW = rp.CHISCO_RAW_ROOT
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "audit")
CODE = 65380; CYCLE = 10.1; REST = (8.302, 10.077)
def sha(path, bs=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""): h.update(b)
    return h.hexdigest()
rows, files, trials = [], [], []
for dp, dn, fn in os.walk(RAW):
    dn[:] = [d for d in dn if not d.startswith(".")]
    for f in sorted(fn):
        p = os.path.join(dp, f); t0 = time.time()
        files.append(dict(root="raw", relpath=os.path.relpath(p, RAW), bytes=os.path.getsize(p), sha256=sha(p)))
        m = re.match(r"(sub-\d+)_ses-(\d+)_task-imagine_run-(\d+)_eeg\.edf$", f)
        if not m: continue
        sub, ses, run = m.group(1), int(m.group(2)), int(m.group(3))
        raw = mne.io.read_raw_edf(p, stim_channel="Trigger", preload=False, verbose=False)
        sf = raw.info["sfreq"]; dur = raw.n_times / sf
        ev = mne.find_events(raw, stim_channel="Trigger", min_duration=0, shortest_event=1, verbose=False)
        codes = collections.Counter(int(c) for c in ev[:, 2])
        on = ev[ev[:, 2] == CODE][:, 0]
        keep = np.concatenate([[True], np.diff(on) / sf > 5.0]) if len(on) else np.array([], bool)
        on = on[keep]; ons = on / sf
        ioi = np.diff(ons)
        md = raw.info["meas_date"]
        types = raw.get_channel_types()
        rows.append(dict(subject=sub, ses_folder=ses, run=run, file=f, meas_date=str(md),
                         sfreq=sf, n_channels=len(raw.ch_names), n_eeg=types.count("eeg"),
                         nonscalp=";".join(c for c in raw.ch_names[128:]),
                         duration_s=round(dur, 1), n_raw_events=len(ev), code_counts=json.dumps(codes),
                         n_trials=len(on), first_onset_s=round(ons[0], 2) if len(on) else None,
                         tail_after_last_s=round(dur - ons[-1] - CYCLE, 1) if len(on) else None,
                         ioi_median=round(float(np.median(ioi)), 4) if len(ioi) else None,
                         ioi_max=round(float(ioi.max()), 3) if len(ioi) else None,
                         n_rest_complete=int(np.sum(ons + REST[1] <= dur)),
                         highpass=raw.info["highpass"], lowpass=raw.info["lowpass"],
                         secs=round(time.time() - t0, 1)))
        for k, o in enumerate(ons):
            trials.append(dict(subject=sub, run=run, pos=k, onset_s=round(float(o), 3), rest_ok=bool(o + REST[1] <= dur)))
        print(sub, run, len(on), rows[-1]["secs"], flush=True)
        if len(rows) == 1:
            json.dump(dict(ch_names=raw.ch_names, types=types), open(os.path.join(OUT, "edf_channels_example.json"), "w"))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "edf_runs.csv"), index=False)
pd.DataFrame(files).to_csv(os.path.join(OUT, "checksums_raw.csv"), index=False)
pd.DataFrame(trials).to_csv(os.path.join(OUT, "edf_trials.csv"), index=False)
print("DONE", len(rows), len(files))
