#!/usr/bin/env bash
#SBATCH --job-name=ssd-phase
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --qos=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/ssd-phase-%j.out
#SBATCH --error=logs/ssd-phase-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs results/cluster_full

# Use the compute node's system Python.  The gateway's module Python 3.12 is
# linked against a newer glibc, and a login-node venv is not portable across
# the compute image.  Install into a project-local user base instead.
export PYTHONUSERBASE="$PWD/.pyuser"
SITE_DIR="$PYTHONUSERBASE/lib/python$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')/site-packages"
export PYTHONPATH="$SITE_DIR${PYTHONPATH:+:$PYTHONPATH}"

if ! python3 -c "import numpy, matplotlib" >/dev/null 2>&1; then
    python3 -m pip install --user --quiet -r requirements.txt
fi

echo "host=$(hostname) python=$(python3 --version 2>&1) cpus=${SLURM_CPUS_ON_NODE:-?}"
python3 experiments/synthetic_phase.py \
    --preset full \
    --max-atoms 64 \
    --out results/cluster_full

echo "finished at $(date -Is)"
