import subprocess, sys, os
env={**os.environ,'PYTHONPATH':os.getcwd()}
r=subprocess.run([sys.executable,"build_repro_cache.py","sub-01"],env=env); 
if r.returncode==0: subprocess.run([sys.executable,"decimate125.py"])
