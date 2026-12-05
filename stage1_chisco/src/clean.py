"""clean.py - the Stage 1 preprocessing function and band-power features (numpy + scipy only).
Imported by preprocess.py (local cache) and by hpc/hpc_prepare.py (cluster) so both apply identical code."""
import numpy as np
from scipy.signal import iirnotch, butter, filtfilt, sosfiltfilt, resample_poly, welch

FS_IN, FS = 500.0, 250.0
_bn, _an = iirnotch(50.0, 30.0, FS_IN)
_sos = butter(4, 100.0, btype="low", fs=FS_IN, output="sos")
BANDS = dict(delta=(1, 4), theta=(4, 8), alpha=(8, 13), beta=(13, 30), gamma=(30, 100))

def clean(X):
    """X: (n, 122, T) microvolts at 500 Hz -> (n, 122, T/2) float32 at 250 Hz, CAR."""
    X = filtfilt(_bn, _an, X, axis=-1)
    X = sosfiltfilt(_sos, X, axis=-1)
    X = resample_poly(X, 1, 2, axis=-1)
    X = X - X.mean(axis=1, keepdims=True)
    return X.astype(np.float32)

def band_power(X, fs=FS):
    """log10 mean Welch power per channel and band; 48-52 Hz excluded. -> (n, ch, 5)."""
    nper = int(fs)  # 1 s segments
    f, P = welch(X, fs=fs, nperseg=nper, noverlap=nper // 2, axis=-1)
    out = []
    for lo, hi in BANDS.values():
        m = (f >= lo) & (f < hi) & ~((f >= 48) & (f <= 52))
        out.append(np.log10(P[..., m].mean(-1) + 1e-20))
    return np.stack(out, -1).astype(np.float32)

