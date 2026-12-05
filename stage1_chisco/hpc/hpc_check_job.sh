#SBATCH --partition=batch
#SBATCH --cpus-per-task=24
#SBATCH --mem=24G
#SBATCH --time=01:00:00
# Chisco Stage 1 check job: (1) EEGNet fast-form equivalence on this machine; (2) seconds per epoch of each
# model on a full sub-01 fold, 6 trainings at once, 2 epochs each. Reads the uploaded data in place.
# Only timing columns are written out; validation scores from these 2-epoch runs are not reported.
set -eo pipefail
CODE=${SCRATCH:?set SCRATCH to your cluster scratch folder}/stage1_sweep/code; DATA=$SCRATCH/stage1_sweep/data
PY=/opt/anaconda3/envs/pytorch/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p out json
"$PY" -c "import numpy, scipy, torch, sys; print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'torch', torch.__version__)" | tee out/check.log
ls -l $DATA | tee -a out/check.log
"$PY" $CODE/test_eegnet_equivalence.py 2>&1 | tee out/equivalence.log
pids=()
for m in eegnet convtrans hybrid; do for t in A B; do
  "$PY" $CODE/train_neural.py --data_dir $DATA --meta $CODE/meta_imagine_all.csv --emb_dir $CODE --out_dir json \
      --subject sub-01 --model $m --task $t --fold 1 --lr 0.0003 --seed 0 --threads 4 --max_epochs 2 --mode val > out/time_${m}_${t}.log 2>&1 &
  pids+=($!)
done; done
for p in "${pids[@]}"; do wait $p; done
"$PY" - <<'EOF' | tee out/timing.csv
import json, glob
print("model,task,n_train,n_val,n_params,sec_epoch1,sec_epoch2")
for f in sorted(glob.glob("json/*.json")):
    r = json.load(open(f)); s = [c["sec"] for c in r["curves"]]
    print(f"{r['model']},{r['task']},{r['n_train']},{r['n_val']},{r['n_params']},{s[0]},{s[-1]}")
EOF
rm -rf json
ls -lh out
