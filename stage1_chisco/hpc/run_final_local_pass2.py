import os, sys, time, subprocess, queue, threading
import pandas as pd
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[2]))
import repo_paths as rp  # local data folders: see paths.example.cfg
S1 = str(_P(__file__).resolve().parents[1])  # stage1_chisco/
B  = os.path.join(S1, "hpc", "bundle")
DATA = os.path.join(rp.CHISCO_CACHE, "arrays")
OUT  = os.path.join(S1, "results", "final_neural_json")
PY   = sys.executable
os.makedirs(OUT, exist_ok=True)
M = pd.read_csv(os.path.join(B, "tasks_test_fixed.csv"))
M = M.sort_values(["model", "task", "subject", "fold", "seed"]).reset_index(drop=True)
q = queue.Queue()
for _, r in M.iterrows():
    q.put(r)
lock = threading.Lock()
done = {"n": 0, "fail": 0, "t0": time.time()}
LOG = os.path.join(S1, "results", "final_neural_pass2.log")
log = open(LOG, "w", buffering=1)

def worker(wid):
    while True:
        try: r = q.get_nowait()
        except queue.Empty: return
        cmd = [PY, os.path.join(S1, "src", "train_neural.py"),
               "--data_dir", DATA, "--meta", os.path.join(S1, "hpc", "meta_imagine_all.csv"),
               "--emb_dir", os.path.join(S1, "data", "embeddings"), "--out_dir", OUT,
               "--prereg", os.path.join(S1, "config", "prereg.yaml"), "--mode", "test",
               "--subject", r.subject, "--model", r.model, "--task", r.task,
               "--fold", str(int(r.fold)), "--lr", repr(float(r.lr)), "--seed", str(int(r.seed)),
               "--threads", "2", "--fixed_epochs", str(int(r.best_epoch))]
        t = time.time()
        p_ = subprocess.run(cmd, capture_output=True, text=True, cwd=S1)
        with lock:
            done["n"] += 1
            if p_.returncode != 0:
                done["fail"] += 1
                log.write("FAILED %s %s %s f%d s%d :: %s\n" % (r.subject, r.model, r.task,
                          int(r.fold), int(r.seed), p_.stderr.strip().splitlines()[-1][:200] if p_.stderr.strip() else "?"))
            else:
                log.write("%4d/%d %-7s %s %s f%-2d s%d ep%-2d %5.1fs :: %s\n" % (
                    done["n"], len(M), r.model, r.subject, r.task, int(r.fold), int(r.seed),
                    int(r.best_epoch), time.time() - t, p_.stdout.strip().splitlines()[-1][:120] if p_.stdout.strip() else ""))
            if done["n"] % 25 == 0:
                el = time.time() - done["t0"]
                log.write("--- %d done, %d failed, %.1f min elapsed, %.1f min projected total\n" % (
                    done["n"], done["fail"], el / 60, el / 60 * len(M) / done["n"]))

ths = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
[t.start() for t in ths]; [t.join() for t in ths]
log.write("ALL DONE %d trainings, %d failed, %.1f min\n" % (done["n"], done["fail"], (time.time() - done["t0"]) / 60))
log.close()
print("ALL DONE", done["n"], "failed", done["fail"], round((time.time() - done["t0"]) / 60, 1), "min")

