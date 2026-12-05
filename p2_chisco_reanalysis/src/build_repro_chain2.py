import subprocess, sys, os
vp=sys.executable
for s in ["sub-03","sub-04","sub-05"]:
    with open(f"build_repro_{s}.log","w") as fh:
        subprocess.run([vp,"-u","build_repro_cache_stream.py",s],stdout=fh,stderr=subprocess.STDOUT)
print("CACHES DONE")
