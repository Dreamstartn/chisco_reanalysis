"""Per-band trial covariance cache for the Chisco imagined window (routes A-D).

Input : <x-dir>/X_<sub>.npy  float32 (n_trials, 122, 826), 250 Hz, rows in (run, epoch) order
        (the Stage-1 cache written by stage1_chisco/src/preprocess.py).
Output: <out-dir>/cov_<sub>.npy float32 (n_trials, 4, 7503): upper triangle of the 122x122
        covariance in theta 4-8, alpha 8-13, beta 13-30 and 30-40 Hz (4th-order Butterworth,
        zero-phase; 0.1 s trimmed at each edge; per-trial channel mean removed).
About 4 min per participant on 8 CPU cores.
"""
import argparse, os, time
import numpy as np
from scipy.signal import butter, sosfiltfilt

BANDS = {'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30), 'lgamma': (30, 40)}
FS = 250


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--x-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--subjects', nargs='+', default=['sub-01', 'sub-02', 'sub-03', 'sub-04', 'sub-05'])
    ap.add_argument('--chunk', type=int, default=400)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    sos = {b: butter(4, f, btype='band', fs=FS, output='sos') for b, f in BANDS.items()}
    iu = np.triu_indices(122)
    t0 = time.time()
    for s in a.subjects:
        fn = os.path.join(a.out_dir, f'cov_{s}.npy')
        if os.path.exists(fn):
            print(s, 'exists'); continue
        X = np.load(os.path.join(a.x_dir, f'X_{s}.npy'), mmap_mode='r')
        n = X.shape[0]
        tmp = fn + '.tmp.npy'
        C = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float32, shape=(n, len(BANDS), len(iu[0])))
        for i in range(0, n, a.chunk):
            x = np.asarray(X[i:i + a.chunk], dtype=np.float64)
            for bi, so in enumerate(sos.values()):
                xf = sosfiltfilt(so, x, axis=-1)[:, :, 25:-25]
                xf -= xf.mean(-1, keepdims=True)
                cv = np.einsum('nct,ndt->ncd', xf, xf, optimize=True) / xf.shape[-1]
                C[i:i + a.chunk, bi] = cv[:, iu[0], iu[1]].astype(np.float32)
        C.flush(); del C
        os.replace(tmp, fn)
        print(s, n, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
