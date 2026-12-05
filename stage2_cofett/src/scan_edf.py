
import os, re, sys, json, hashlib, time
import numpy as np, pandas as pd, mne
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[2]))
import repo_paths as rp  # local data folders: see paths.example.cfg
E = rp.COFETT_ROOT
rows = []; t0 = time.time()
for sub in ("sub-01", "sub-02"):
    for dp, dn, fn in os.walk(os.path.join(E, sub)):
        for f in sorted(x for x in fn if x.endswith(".edf")):
            p = os.path.join(dp, f)
            m = re.match(r"(sub-\d+)_(ses-\d+)_task-(para\d)_run-(\d+)_eeg\.edf$", f)
            raw = mne.io.read_raw_edf(p, preload=False, verbose=False)
            md = raw.info["meas_date"]
            types = raw.get_channel_types()
            rows.append(dict(subject=m.group(1), session=m.group(2), task=m.group(3), run=int(m.group(4)),
                             file=f, bytes=os.path.getsize(p), meas_date=str(md), sfreq=raw.info["sfreq"],
                             n_ch=len(raw.ch_names), dur_s=round(raw.n_times / raw.info["sfreq"], 1),
                             nonscalp=";".join(raw.ch_names[124:]), highpass=raw.info["highpass"], lowpass=raw.info["lowpass"]))
            print(rows[-1]["file"], rows[-1]["meas_date"], rows[-1]["dur_s"], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(str(_P(__file__).resolve().parents[1]), "data", "audit", "edf_headers.csv"), index=False)
print("DONE", len(rows), round(time.time() - t0, 1))
