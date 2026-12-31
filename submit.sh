#!/bin/bash
#SBATCH --job-name=texture_gan
#SBATCH --time=05:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/texture_gan_%j.out
#SBATCH --error=logs/texture_gan_%j.err
#SBATCH --requeue

# Usage (run from the mqp-noise-gen folder):
#   sbatch submit.sh                    # GAN training from my_texture.png
#   sbatch submit.sh nogan              # all source materials, without GAN
#   sbatch submit.sh brick nogan        # only "rock", without GAN
# Material selection is only available in source-generation mode.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

MATERIAL=""
EXCLUDE_GAN=()

for arg in "$@"; do
    case "${arg,,}" in
        gan)                         EXCLUDE_GAN=() ;;
        nogan|no-gan|exclude-gan)    EXCLUDE_GAN=(--exclude-gan) ;;
        *)
            if [[ -n "$MATERIAL" ]]; then
                echo "Unexpected extra argument: $arg" >&2
                exit 1
            fi
            MATERIAL="$arg"
            ;;
    esac
done

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
if ((${#EXCLUDE_GAN[@]})); then
    GAN_MODE="excluded"
else
    GAN_MODE="included"
fi
echo "Material: ${MATERIAL:-all}   GAN: $GAN_MODE"

# Dependencies
python -m pip install --user --quiet -r requirements.txt

if ((${#EXCLUDE_GAN[@]})); then
    ARGS=(--from-source "${EXCLUDE_GAN[@]}")
else
    ARGS=()
    if [[ -n "$MATERIAL" ]]; then
        echo "Material selection requires the nogan option." >&2
        exit 1
    fi
fi
[[ -n "$MATERIAL" ]]    && ARGS+=(--material "$MATERIAL")

echo "Running: python -u train_texture_gan.py ${ARGS[*]}"
python -u train_texture_gan.py --num-images 3 "${ARGS[@]}"

