#!/bin/bash
#SBATCH --job-name=ssd-mqar-distinct
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --qos=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=logs/ssd-mqar-distinct-%j.out
#SBATCH --error=logs/ssd-mqar-distinct-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs results

export PYTHONUSERBASE="$PWD/.pyuser"
export PYTHONPATH="$PYTHONUSERBASE/lib/python3.10/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

echo "host=$(hostname) python=$(python3 --version) cpus=${SLURM_CPUS_PER_TASK:-?}"

if ! python3 -c 'import torch' >/dev/null 2>&1; then
  echo "installing CPU torch into $PYTHONUSERBASE"
  python3 -m pip install --user --no-cache-dir torch \
    --index-url https://download.pytorch.org/whl/cpu
fi

python3 -c 'import torch, numpy; print("torch", torch.__version__, "numpy", numpy.__version__)'

for seed in 0 1 2; do
  out="results/cluster_mqar_distinct/seed${seed}"
  if [[ -f "${out}/metrics.csv" ]]; then
    echo "=== seed ${seed} already complete; skipping ==="
    continue
  fi
  echo "=== seed ${seed} -> ${out} ==="
  python3 experiments/train_mqar.py \
    --kind block --distinct-key-patterns \
    --num-blocks 64 --block-size 4 --keys-per-block 4 \
    --num-values 256 --d-model 64 --d-state 32 \
    --max-pairs 32 --num-queries 16 \
    --steps 3000 --batch-size 64 --eval-size 256 \
    --eval-pairs 8 16 32 64 128 192 256 \
    --seed "${seed}" --out "${out}"
done

echo "finished at $(date -Is)"
