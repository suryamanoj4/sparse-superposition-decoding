#!/bin/bash
#SBATCH --job-name=ssd-amortized
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --qos=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/ssd-amortized-%j.out
#SBATCH --error=logs/ssd-amortized-%j.err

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
  out="results/cluster_amortized_d32_s4_T16/seed${seed}"
  if [[ -f "${out}/summary.csv" ]]; then
    echo "=== seed ${seed} already complete; skipping ==="
    continue
  fi
  echo "=== seed ${seed} -> ${out} ==="
  python3 experiments/train_amortized.py \
    --d 32 --sparsity 4 --probes 16 \
    --min-atoms 8 --max-atoms 128 --steps 4000 \
    --batch-size 128 --hidden 512 --depth 3 \
    --val-every 250 --val-size 512 --eval-size 256 \
    --eval-ratios 0.5 1 2 4 --eval-probes 16 \
    --seed "${seed}" --out "${out}"
done

echo "finished at $(date -Is)"
