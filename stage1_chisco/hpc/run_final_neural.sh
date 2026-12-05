#SBATCH --partition=batch
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=24:00:00
# Chisco Stage 1, Checkpoint 4 (secondary): the three neural models on the held-out TEST sessions,
# EEG only, at the learning rates frozen in config/prereg.yaml, 5 seeds -> 780 trainings.
# Each training fits on train+validation, early-stops on validation loss, then scores the test session
# once. Descriptive only: the go/no-go decision rests on the primary (linear) model.
set -eo pipefail
CODE=${SCRATCH:?set SCRATCH to your cluster scratch folder}/stage1_final/code; DATA=$SCRATCH/stage1_final/data; JSON=$SCRATCH/stage1_final/json
PY=/opt/anaconda3/envs/pytorch/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p out $JSON
date | tee out/final.log
xargs -P 16 -L 1 bash -c '"$0" '"$CODE"'/train_neural.py --data_dir '"$DATA"' --meta '"$CODE"'/meta_imagine_all.csv \
      --emb_dir '"$CODE"' --out_dir '"$JSON"' --prereg '"$CODE"'/prereg.yaml --mode test \
      --subject "$1" --model "$2" --task "$3" --fold "$4" --lr "$5" --seed "$6" --threads 4 \
      || echo "FAILED $1 $2 $3 $4 $5 $6"' "$PY" < $CODE/tasks_test.txt >> out/final.log 2>&1 || true
date | tee -a out/final.log
"$PY" $CODE/aggregate.py $JSON out | tee -a out/final.log
grep -c FAILED out/final.log | sed 's/^/failed trainings: /' || true
ls -lh out
