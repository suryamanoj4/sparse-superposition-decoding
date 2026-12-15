#!/bin/bash
#SBATCH --job-name=ssd-suite
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --qos=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/ssd-suite-%j.out
#SBATCH --error=logs/ssd-suite-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs results

export PYTHONUSERBASE="$PWD/.pyuser"
export PYTHONPATH="$PYTHONUSERBASE/lib/python3.10/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "host=$(hostname) python=$(python3 --version) cpus=${SLURM_CPUS_PER_TASK:-?}"

if ! python3 -c 'import torch' >/dev/null 2>&1; then
  echo "installing CPU torch into $PYTHONUSERBASE"
  python3 -m pip install --user --no-cache-dir torch \
    --index-url https://download.pytorch.org/whl/cpu
fi

python3 -c 'import torch, numpy; print("torch", torch.__version__, "numpy", numpy.__version__)'

python3 experiments/run_suite.py --workers 6 --seeds 0 1 2

echo "finished at $(date -Is)"
