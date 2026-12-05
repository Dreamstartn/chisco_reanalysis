"""extract_raw_windows.py - band-power features for control C6, derived from the raw EDF.

The .pkl derivatives hold only the reading and imagined windows, so the post-imagery rest segment
exists only in the raw recordings (audit section 7, decision D6). This script reads both windows for
every trial by random access (no whole-file load) and applies ONE minimal pipeline to both, so that
C6 compares like with like:

    rest      8.302 - 10.077 s after trial onset   (1.775 s, the post-imagery gap)
    imagined  5.000 -  6.775 s after trial onset   (1.775 s, the start of the imagined window)

Pipeline per window: 128 EEG channels (the raw file's first 128; VEO, HEO, EKG, EMG and Trigger are
dropped), 0.5 s of padding on each side where the recording allows, 50 Hz notch, 100 Hz low-pass,
1 Hz high-pass, resample to 250 Hz, padding trimmed, common average reference, then log band power in
the same five bands as the main pipeline.

Output per subject: raw_<subject>_bp.npz with arrays rest (n, 128, 5), imagined (n, 128, 5) and the
index columns run, pos. Join on (subject, run, pos) to the trial table.
"""
import os, sys, time
import numpy as np
from scipy.signal import iirnotch, butter, filtfilt, sosfiltfilt, resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chisco_data as cd
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[2]))
import repo_paths as rp  # local data folders: see paths.example.cfg
from clean import BANDS, band_power

FS_RAW, FS = 1000.0, 250.0
PAD, WIN = 0.5, 1.775
REST_T0, IMAG_T0 = 8.302, 5.000
N_EEG = 128
OUT = os.path.join(rp.CHISCO_CACHE, "raw_windows")

_bn, _an = iirnotch(50.0, 30.0, FS_RAW)
_lo = butter(4, 100.0, btype="low", fs=FS_RAW, output="sos")
_hi = butter(4, 1.0, btype="high", fs=FS_RAW, output="sos")


def _clean(seg, n_pad):
    """seg: (ch, t) volts at 1000 Hz with n_pad padding samples each side -> (ch, 443) uV at 250 Hz."""
    x = seg.astype(np.float64) * 1e6
    x = filtfilt(_bn, _an, x, axis=-1)
    x = sosfiltfilt(_hi, sosfiltfilt(_lo, x, axis=-1), axis=-1)
    x = resample_poly(x, 1, 4, axis=-1)
    k = int(round(n_pad / 4))
    x = x[:, k: k + int(round(WIN * FS))] if k else x[:, : int(round(WIN * FS))]
    return (x - x.mean(0, keepdims=True)).astype(np.float32)


def run_subject(subject, verbose=True):
    out = os.path.join(OUT, f"raw_{subject}_bp.npz")
    if os.path.exists(out):
        print(subject, "exists"); return
    os.makedirs(OUT, exist_ok=True)
    rest, imag, runs, poss = [], [], [], []
    t0 = time.time()
    for r in range(1, 46):
        try:
            raw, on = cd.load_edf_run(subject, r)
        except FileNotFoundError:
            continue
        sf = raw.info["sfreq"]; n_t = raw.n_times; pad = int(PAD * sf)
        assert sf == FS_RAW and len(raw.ch_names) >= N_EEG
        got = 0
        for pos, o in enumerate(on):
            segs = {}
            for name, t0_s in (("rest", REST_T0), ("imagined", IMAG_T0)):
                a = int(o + t0_s * sf) - pad; b = int(o + (t0_s + WIN) * sf) + pad
                lo = max(a, 0); hi = min(b, n_t)
                if hi - lo < (WIN * sf + 2):          # window runs past the end of the recording
                    segs = {}; break
                s = raw.get_data(start=lo, stop=hi)[:N_EEG]
                segs[name] = _clean(s, lo - a if a < 0 else pad if b <= n_t else pad)
            if not segs or any(v.shape[1] != int(round(WIN * FS)) for v in segs.values()):
                continue
            rest.append(segs["rest"]); imag.append(segs["imagined"]); runs.append(r); poss.append(pos); got += 1
        if verbose:
            print(subject, r, got, "trials", round(time.time() - t0, 1), "s", flush=True)
    R = band_power(np.stack(rest), fs=FS); I = band_power(np.stack(imag), fs=FS)
    np.savez_compressed(out, rest=R, imagined=I, run=np.array(runs), pos=np.array(poss))
    print(subject, "WROTE", R.shape, round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    for s in (sys.argv[1:] or cd.SUBJECTS):
        run_subject(s)
