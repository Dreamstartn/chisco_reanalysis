"""Wait for the running sub-01 honest-cell processes to exit, then run the sub-02/sub-03 queue in three slots.
Writes one results CSV per slot so the three processes never write the same file.

    python p2r_authors_supervisor.py <pid,pid,...>
"""
import os, sys, time, subprocess, psutil

here = os.path.dirname(os.path.abspath(__file__))
pids = [int(p) for p in sys.argv[1].split(",") if p.strip()]
THREADS = "3"
SLOTS = [
    ("qA", "sub-02:published:all;sub-02:honest:day-1,day-2,day-3"),
    ("qB", "sub-03:published:all;sub-03:honest:day-1,day-2,day-3"),
    ("qC", "sub-02:honest:day-4,day-5;sub-03:honest:day-4,day-5"),
]

def alive(p):
    try: return psutil.pid_exists(p) and psutil.Process(p).status() != psutil.STATUS_ZOMBIE
    except Exception: return False

while any(alive(p) for p in pids):
    time.sleep(60)
print("predecessors finished", flush=True)

env = {**os.environ, "OMP_NUM_THREADS": THREADS, "MKL_NUM_THREADS": THREADS, "OPENBLAS_NUM_THREADS": THREADS}
procs = []
for name, tasks in SLOTS:
    log = open(os.path.join(here, f"p2r_authors_{name}.log"), "a")
    procs.append(subprocess.Popen([sys.executable, "-u", "p2r_authors_queue.py", tasks,
                                   f"p2r_authors_{name}.csv", THREADS],
                                  cwd=here, stdout=log, stderr=subprocess.STDOUT, env=env))
    print(f"started {name} pid {procs[-1].pid}", flush=True)
for p in procs: p.wait()
print("ALL SLOTS DONE", flush=True)
