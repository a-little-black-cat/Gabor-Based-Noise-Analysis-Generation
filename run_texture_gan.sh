#!/bin/bash
#SBATCH --job-name=texture_gan
#SBATCH --account=jmcuneo
#SBATCH --qos=short
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Usage (from the login node):
#   cd ~/mqp-noise-texture/mqp-noise-gen
#   mkdir -p logs
#   sbatch run_texture_gan.sh
#
# Check on it:   squeue -u $USER
# Job details:   scontrol show job <jobid>
# Live log:      tail -f logs/texture_gan_<jobid>.out

set -euo pipefail

REPO_DIR="$HOME/mqp-noise-texture/mqp-noise-gen"
BRANCH="test_for_turing"

cd "$REPO_DIR"

echo "=== Job $SLURM_JOB_ID on $(hostname) at $(date) ==="

# --- Pull latest code ---
git fetch origin
git checkout "$BRANCH"
git pull origin "$BRANCH"
echo "Commit: $(git rev-parse --short HEAD)"

# --- Activate conda (batch jobs don't load your interactive shell setup) ---
eval "$(conda shell.bash hook)"
conda activate base

# --- Show GPU (sanity check) ---
nvidia-smi || echo "nvidia-smi not available"

# --- Run ---
python train_texture_gan.py --from-source --exclude-gan --num-images 5

echo "=== Done at $(date) ==="
