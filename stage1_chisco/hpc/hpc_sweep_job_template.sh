#SBATCH --partition=batch
#SBATCH --cpus-per-task=__CPUS__
#SBATCH --mem=64G
#SBATCH --time=__TIME__
# Chisco Stage 1, Checkpoint 3: validation-only sweep (3 models x 3 learning rates x 2 tasks x 26 folds = 468
# trainings, seed 0). No test session is read (train_neural.py --mode val refuses test rows). Reads the
# uploaded arrays in place; they are deleted after the results are collected. Outputs ~ a few MB.
set -eo pipefail
CODE=${SCRATCH:?set SCRATCH to your cluster scratch folder}/stage1_sweep/code; DATA=$SCRATCH/stage1_sweep/data
PY=/opt/anaconda3/envs/pytorch/bin/python
PROCS=__PROCS__; THREADS=4
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
JSON=${SCRATCH:?set SCRATCH to your cluster scratch folder}/stage1_sweep/json; mkdir -p out $JSON           # per-training results kept in scratch so a rerun skips finished ones
"$PY" $CODE/make_tasks.py $CODE/meta_imagine_all.csv tasks.txt
date | tee out/sweep.log
xargs -P "$PROCS" -L 1 bash -c '"$0" '"$CODE"'/train_neural.py --data_dir '"$DATA"' --meta '"$CODE"'/meta_imagine_all.csv \
      --emb_dir '"$CODE"' --out_dir '"$JSON"' --subject "$1" --model "$2" --task "$3" --fold "$4" --lr "$5" --seed 0 \
      --threads '"$THREADS"' --mode val || echo "FAILED $1 $2 $3 $4 $5"' "$PY" < tasks.txt >> out/sweep.log 2>&1 || true
date | tee -a out/sweep.log
"$PY" $CODE/aggregate.py $JSON out | tee -a out/sweep.log
grep -c FAILED out/sweep.log | sed 's/^/failed trainings: /' || true
ls -lh out
