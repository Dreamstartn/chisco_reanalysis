# Stage 1 validation sweep - cluster bundle

What it does: trains 3 models x 3 learning rates x 2 tasks x 26 folds (468 trainings, seed 0) and reports
validation-session scores only. No test session is read.

Needs: SLURM, about 100 CPUs for a few hours, 20 GB free disk (temporary), outbound internet.
It downloads the 224 imagined-window files of OpenNeuro ds005170 v1.1.2 (48 GB in transit, each checked by
SHA-256), keeps only the cleaned arrays (12.5 GB) and deletes them when the job ends.

    unzip chisco_stage1_sweep.zip -d ~/stage1_sweep
    cd ~/stage1_sweep
    sbatch run_sweep.sh
    squeue -u $USER                      # watch; out/sweep.log grows as trainings finish

If fewer CPUs are free:  sbatch --cpus-per-task=64 --export=ALL,PROCS=16 run_sweep.sh

When it has finished, copy back out/sweep_val.csv, out/sweep_curves.csv and out/*.log, then remove the
folder:  rm -rf ~/stage1_sweep
