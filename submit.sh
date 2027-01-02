#!/bin/bash
#SBATCH --job-name=texture_gan
#SBATCH --time=05:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/texture_gan_%j.out
#SBATCH --error=logs/texture_gan_%j.err
#SBATCH --requeue
#SBATCH --mem=64G

# Usage (run from the mqp-noise-gen folder):
#   sbatch submit.sh                    # GAN training from my_texture.png
#   sbatch submit.sh rock               # GAN training from source_images/rock
#   sbatch submit.sh nogan              # all source materials, without GAN
#   sbatch submit.sh rock nogan         # only rock, without GAN
#   sbatch submit.sh rock nogan cracks  # add Voronoi cracks to rock output
#   sbatch submit.sh nogan cracks       # add cracks only for rock in all-material run
# GAN runs for a selected material use model_weights/<material>.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

MATERIAL=""
EXCLUDE_GAN=()
CRACK_NETWORK=()

for arg in "$@"; do
    case "${arg,,}" in
        gan)                         EXCLUDE_GAN=() ;;
        nogan|no-gan|exclude-gan)    EXCLUDE_GAN=(--exclude-gan) ;;
        crack|cracks|crack-network)  CRACK_NETWORK=(--crack-network) ;;
        *)
            if [[ -n "$MATERIAL" ]]; then
                echo "Unexpected extra argument: $arg" >&2
                exit 1
            fi
            MATERIAL="${arg,,}"
            ;;
    esac
done

if ((${#CRACK_NETWORK[@]})); then
    if ((${#EXCLUDE_GAN[@]} == 0)); then
        echo "The cracks option requires nogan." >&2
        exit 1
    fi
    if [[ -n "$MATERIAL" && "$MATERIAL" != "rock" ]]; then
        echo "The cracks option only applies to rock (or all materials)." >&2
        exit 1
    fi
fi

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
if ((${#EXCLUDE_GAN[@]})); then
    GAN_MODE="excluded"
else
    GAN_MODE="included"
fi
echo "Material: ${MATERIAL:-all}   GAN: $GAN_MODE"
if ((${#CRACK_NETWORK[@]})); then
    echo "Voronoi crack network: enabled for rock"
fi

# Dependencies
python -m pip install --user --quiet -r requirements.txt

if ((${#EXCLUDE_GAN[@]})); then
    ARGS=(--from-source "${EXCLUDE_GAN[@]}")
    if ((${#CRACK_NETWORK[@]})); then
        ARGS+=("${CRACK_NETWORK[@]}")
    fi
else
    ARGS=()
fi
[[ -n "$MATERIAL" ]]    && ARGS+=(--material "$MATERIAL")

echo "Running: python -u train_texture_gan.py ${ARGS[*]}"
python -u train_texture_gan.py --num-images 3 "${ARGS[@]}"

