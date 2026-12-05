
"""preprocess.py - identical minimal preprocessing for every condition (Stage 1).

Input: authors' pkl epochs (volts, 500 Hz, already 1 Hz high-passed, pyprep line-noise
removal, per-run autoreject + ICA). Steps, all per epoch and data-independent:
  rows 0:121 (scalp) -> microvolts -> 50 Hz notch (Q=30) -> 100 Hz low-pass (Butterworth 4,
  zero-phase) -> resample 500->250 Hz (polyphase) -> common average reference.
No statistic is estimated from the data here; channel standardisation happens later,
fitted on training sessions only.
"""
import os, sys, pickle
import numpy as np
from scipy.signal import iirnotch, butter, filtfilt, sosfiltfilt, resample_poly, welch
sys.path.insert(0, os.path.dirname(__file__))
import chisco_data as cd
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[2]))
import repo_paths as rp  # local data folders: see paths.example.cfg

from clean import FS_IN, FS, BANDS, clean, band_power
CACHE = rp.CHISCO_CACHE
EXCLUDE = {("sub-05", 11)}   # pkl is a byte-identical copy of run 10 (audit D2)

def cache_subject(subject, task, runs=range(1, 46), exclude=None, verbose=True):
    """Clean every run of one subject/task; write <CACHE>/<sub>/<task>_run-NN.npy + band power."""
    d = os.path.join(CACHE, subject); os.makedirs(d, exist_ok=True)
    for r in runs:
        if (subject, r) in (EXCLUDE if exclude is None else set(exclude)):
            continue
        fx = os.path.join(d, f"{task}_run-{r:02d}.npy"); fb = os.path.join(d, f"{task}_run-{r:02d}_bp.npy")
        if os.path.exists(fx) and os.path.exists(fb):
            continue
        X, texts = cd.load_pkl_run(subject, r, task=task, dtype=np.float64)
        Xc = clean(X); del X
        np.save(fb, band_power(Xc)); np.save(fx, Xc)
        with open(os.path.join(d, f"{task}_run-{r:02d}_texts.pkl"), "wb") as fh:
            pickle.dump(texts, fh)
        if verbose:
            print(subject, task, r, Xc.shape, flush=True)
