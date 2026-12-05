#!/bin/bash
#SBATCH --partition=batch
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=24:00:00
# Chisco Stage 1, Checkpoint 3: validation-only sweep (3 models x 3 learning rates x 2 tasks x 26 folds = 468
# trainings, seed 0). No test session is read. Everything runs in the submission directory; the EEG arrays
# (about 12.5 GB) are deleted when the job ends, whatever the outcome. Outputs: out/sweep_val.csv,
# out/sweep_curves.csv, out/*.log (a few MB).
set -eo pipefail
PROCS=${PROCS:-16}; THREADS=${THREADS:-4}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
mkdir -p out json data
cleanup() { rm -rf data; echo "data removed"; }
trap cleanup EXIT TERM INT

# interpreter: the pytorch environment if it has scipy, else fail early with a clear message
PY=/opt/anaconda3/envs/pytorch/bin/python
[ -x "$PY" ] || PY=$(command -v python3)
"$PY" - <<'EOF'
import numpy, scipy, torch, sys
print("python", sys.version.split()[0], "numpy", numpy.__version__, "scipy", scipy.__version__, "torch", torch.__version__)
EOF

free_gb=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
echo "free space here: ${free_gb} GB"
if [ "$free_gb" -lt 20 ]; then echo "need 20 GB free for the temporary arrays"; exit 3; fi

# 1. data: fetch the 224 imagined-window files of ds005170 v1.1.2 (48 GB transit, each checked by SHA-256), clean, delete
"$PY" hpc_prepare.py --manifest pkl_manifest.csv --meta meta_imagine_all.csv --out data --workers 8 2>&1 | tee out/prepare.log
ls -lh data | tee -a out/prepare.log

# 2. equivalence test of the fast EEGNet on this machine, then a 1-epoch smoke run
"$PY" test_eegnet_equivalence.py 2>&1 | tee out/equivalence.log
"$PY" train_neural.py --data_dir data --meta meta_imagine_all.csv --emb_dir . --out_dir out/smoke --subject sub-01 \
      --model hybrid --task A --fold 1 --lr 0.001 --threads $THREADS --max_epochs 1 --limit 256 2>&1 | tee out/smoke.log

# 3. the sweep
"$PY" make_tasks.py meta_imagine_all.csv tasks.txt
date | tee out/sweep.log
xargs -P "$PROCS" -L 1 bash -c '"$0" train_neural.py --data_dir data --meta meta_imagine_all.csv --emb_dir . --out_dir json \
      --subject "$1" --model "$2" --task "$3" --fold "$4" --lr "$5" --seed 0 --threads "$6" --mode val \
      || echo "FAILED $1 $2 $3 $4 $5"' "$PY" < <(sed "s/$/ $THREADS/" tasks.txt) >> out/sweep.log 2>&1 || true
date | tee -a out/sweep.log

# 4. collect
"$PY" aggregate.py json out | tee -a out/sweep.log
grep -c FAILED out/sweep.log | sed 's/^/failed trainings: /' || true
ls -lh out
