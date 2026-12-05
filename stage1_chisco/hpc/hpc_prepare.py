"""hpc_prepare.py - build X_<sub>.npy and runstats_<sub>.npz on the cluster from the public release.

For every imagined-window pkl in pkl_manifest.csv: fetch it (OpenNeuro ds005170 v1.1.2, CC0), check
its size and SHA-256 against the audited local copy, check its sentences against meta_imagine_all.csv,
apply clean.clean() (the same function as the local cache), write the epochs into the subject's array
and delete the pkl. numpy + scipy only.

  python hpc_prepare.py --manifest pkl_manifest.csv --meta meta_imagine_all.csv --out data --workers 8
  --src DIR   read <DIR>/<subject>/<file name> instead of downloading (used for the local identity test)
"""
import argparse, csv, hashlib, os, pickle, sys, time, urllib.request
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clean import clean

N_CH, N_T = 122, 826


def fetch(url, dst, sha, size, tries=4):
    for k in range(tries):
        try:
            h = hashlib.sha256(); n = 0
            with urllib.request.urlopen(url, timeout=120) as r, open(dst, "wb") as f:
                while True:
                    b = r.read(1 << 22)
                    if not b: break
                    f.write(b); h.update(b); n += len(b)
            if n == size and h.hexdigest() == sha:
                return
            err = f"size {n} vs {size}, sha mismatch={h.hexdigest() != sha}"
        except Exception as e:                               # network errors: retry
            err = repr(e)
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"download failed for {url}: {err}")


def one(job):
    subject, run, n_epochs, size, sha, url, offset, texts, out, src = job
    if src:
        path = os.path.join(src, subject, f"{subject}_task-imagine_run-{run:03d}_eeg.pkl"); keep = True
        h = hashlib.sha256(open(path, "rb").read()).hexdigest(); assert h == sha, (subject, run, "sha")
    else:
        path = os.path.join(out, f"tmp_{subject}_{run}.pkl"); keep = False
        fetch(url, path, sha, size)
    with open(path, "rb") as f:
        trials = pickle.load(f)
    assert len(trials) == n_epochs, (subject, run, len(trials), n_epochs)
    assert [t["text"].strip() for t in trials] == texts, (subject, run, "sentence mismatch")
    X = np.stack([t["input_features"][0][0:N_CH] for t in trials]).astype(np.float64) * 1e6
    Xc = clean(X); assert Xc.shape == (n_epochs, N_CH, N_T) and np.isfinite(Xc).all()
    mm = np.load(os.path.join(out, f"X_{subject}.npy"), mmap_mode="r+"); mm[offset:offset + n_epochs] = Xc; mm.flush(); del mm
    if not keep: os.remove(path)
    b = Xc.astype(np.float64)
    return subject, run, b.sum((0, 2)), (b ** 2).sum((0, 2)), b.shape[0] * b.shape[2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True); p.add_argument("--meta", required=True); p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8); p.add_argument("--src", default=""); p.add_argument("--subjects", default="")
    p.add_argument("--runs", default="")
    a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    texts = {}
    for r in csv.DictReader(open(a.meta, encoding="utf-8")):
        texts.setdefault((r["subject"], int(r["run"])), []).append(r["text"])
    man = list(csv.DictReader(open(a.manifest)))
    if a.subjects: man = [m for m in man if m["subject"] in a.subjects.split(",")]
    if a.runs: man = [m for m in man if int(m["run"]) in {int(x) for x in a.runs.split(",")}]
    jobs = []; t0 = time.time()
    for sub in sorted({m["subject"] for m in man}):
        rows = sorted([m for m in man if m["subject"] == sub], key=lambda m: int(m["run"]))
        n = sum(int(m["n_epochs"]) for m in rows)
        if os.path.exists(os.path.join(a.out, f"runstats_{sub}.npz")):
            print(sub, "already prepared"); continue
        np.lib.format.open_memmap(os.path.join(a.out, f"X_{sub}.npy"), mode="w+", dtype=np.float32, shape=(n, N_CH, N_T)).flush()
        off = 0
        for m in rows:
            run = int(m["run"]); ne = int(m["n_epochs"]); assert len(texts[(sub, run)]) == ne
            jobs.append((sub, run, ne, int(m["bytes"]), m["sha256"], m["url"], off, texts[(sub, run)], a.out, a.src)); off += ne
    stats = {}
    pool = Pool(a.workers) if a.workers > 1 else None           # --workers 1: serial (no process pool)
    for i, (sub, run, s, s2, n) in enumerate(pool.imap_unordered(one, jobs) if pool else map(one, jobs)):
        stats.setdefault(sub, {})[run] = (s, s2, n)
        if (i + 1) % 20 == 0 or i + 1 == len(jobs):
            print(f"prepared {i + 1}/{len(jobs)} runs  [{time.time() - t0:.0f}s]", flush=True)
    if pool: pool.close(); pool.join()
    for sub, d in stats.items():
        runs = sorted(d)
        np.savez(os.path.join(a.out, f"runstats_{sub}.npz"), runs=np.array(runs), s=np.array([d[r][0] for r in runs]),
                 s2=np.array([d[r][1] for r in runs]), n=np.array([d[r][2] for r in runs]))
    print("PREPARED", sorted(stats), f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
