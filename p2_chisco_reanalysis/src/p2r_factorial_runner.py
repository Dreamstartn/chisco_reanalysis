import subprocess, sys, os
env={**os.environ,"PYTHONPATH":os.getcwd(),"P2R_THREADS":os.environ.get("P2R_THREADS","3")}
with open("p2r_factorial.log","a",encoding="utf8") as log:
    for sd in [42,1,2,3,4]:
        subprocess.run([sys.executable,"-u","p2r_factorial.py","sub-01","published","selection_fixed","split_fixed","honest","--model=compact-eegnet","--rate=125",f"--seed={sd}"],env=env,stdout=log,stderr=subprocess.STDOUT)
    log.write("ALL DONE\n")
