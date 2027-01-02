# OffRoad Sim Gabor-Based Noise Analysis and Generation

*To install all requirements, run*
`pip install -r requirements.txt` from root directory

*To run:*
`python .\train_texture_gan.py`from root directory

Flags:
`python .\train_texture_gan.py -f`
where -f is

`--from-save-state` : enabling to continue training from saved state if it gets interrupted

or

`--gen-output-only` : to generate outputs from saved model

Running without flags starts a fresh training run and replaces the existing
`model_weights` directory, as in the original workflow. `--clear` is also
accepted as an explicit request for the same fresh-run behavior.

The generator upsamples with nearest-neighbor resize followed by 3x3
convolutions and PixelNorm, avoiding transposed-convolution checkerboards and
BatchNorm moving-statistic drift. Training samples random crops with horizontal
and vertical flips. Generated samples include a border margin that is cropped
before saving and scoring, and Optuna ranks trials by Gabor texture distance.
Final output generation also writes `source_grayscale_gabor_noise.png` and
`source_colorized_gabor_noise.png`, which are Gabor-noise baselines generated
directly from the source image's extracted parameters. The existing
`grayscale_gabor_noise.png` and `colorized_gabor_noise.png` files use parameters
extracted from the first GAN sample.
Gabor outputs now alternate target-luminance histogram matching with target
power-spectrum re-imposition for three rounds, preserving both marginal
statistics and the measured spectral structure.
The outputs `heeger_bergen_noise.png` and `source_heeger_bergen.png` are
grayscale Heeger-Bergen syntheses using the GAN sample and source image,
respectively. They provide a multiscale/orientation-aware comparison that can
preserve structures such as cracks more effectively than the Gabor-only
reconstruction.
The outputs `plenoptic_noise.png` and `source_plenoptic.png` use plenoptic's
Portilla-Simoncelli statistics and metamer optimization on those same two
inputs. The original custom Heeger-Bergen outputs remain enabled for direct
comparison. Plenoptic synthesis can be shortened for testing with
`--plenoptic-iterations`.
The plenoptic path uses a conservative local correlation window and a larger
optimization budget to reduce grid/checkerboard artifacts. Its default
iteration budget is 250; increase it for higher-fidelity synthesis when
runtime permits.
Heeger-Bergen now uses 7 scales, and Plenoptic uses up to 7 scales depending
on the input dimensions; these additional scales can capture coarser structure
at increased computational cost.

To generate source-derived, non-GAN textures for every image in
`source_images`, use `--from-source --exclude-gan`. Add `--material grass`,
`--material gravel`, `--material rock`, or `--material sand` to generate only
that material; omitting it processes all source images. `--num-images` is the
number generated per method per source image. Each requested sample produces
four files: grayscale Gabor, colorized Gabor, Heeger-Bergen, and Plenoptic.
Outputs are saved under a timestamped directory in
`model_weights/source_generations`. For five of each method for grass only:

```powershell
python .\train_texture_gan.py --from-source --exclude-gan --material grass --num-images 5
```

To additionally create a Voronoi crack-network variant for rock, pass
`--crack-network`:

```powershell
python .\train_texture_gan.py --from-source --exclude-gan --material rock --crack-network --num-images 5
```

With no `--material`, this option adds the extra output only for the rock
source; other materials, including gravel, follow the normal path. It writes
`rock_crack_network_*.png` alongside the four standard variants. The overlay
is generated from the colorized Gabor output with a reproducible seed. The
option is off by default and is only available in source-generation mode.
Passing `--crack-network` with a non-rock `--material` is rejected.

Without `--crack-network`, the four current source images generate 20 images
per method (80 files total) when no material is selected. Selecting one
material generates five images for each of the four output variants (20 files
total in this example). Plenoptic requires the `plenoptic` package and PyTorch.

## Slurm jobs

From the project directory on the cluster, submit a GAN training job with:

```bash
sbatch submit.sh
sbatch submit.sh rock
```

The first command runs GAN training using `my_texture.png`. The second trains
from `source_images/rock` instead. GAN runs selected by material save their
weights, checkpoints, state, and outputs under `model_weights/<material>` so
they do not replace the default GAN run or another material's run.

To generate source-based outputs without GAN training, pass `nogan`; optionally
select one source material:

```bash
sbatch submit.sh nogan
sbatch submit.sh rock nogan
sbatch submit.sh rock nogan cracks
sbatch submit.sh nogan cracks
```

For GAN training, a material name selects the GAN's source image. For
source-based generation without GAN training, it selects which material to
process. The script passes `--from-source` and `--exclude-gan` together for
that mode; the Python CLI requires both flags. Add `cracks` to request the
Voronoi overlay for rock. It requires `nogan`, works with the rock-only or
all-material run, and is skipped for gravel and other materials.

Training is memory-bounded by default: trials use patches up to 128px, three
Optuna trials, 16 batches per epoch, and batches of at most 32 images. You can
override these with `--max-patch-size`, `--trials`, `--steps-per-epoch`, and
`--epochs`. For example:

```powershell
python -u .\train_texture_gan.py --max-patch-size 64 --trials 3 --steps-per-epoch 16 --epochs 100
```

If a run stops, inspect `model_weights\training_state.json`. Resume with
`--from-save-state`; generate saved outputs without training with:

```powershell
python .\train_texture_gan.py --gen-output-only --num-images 4
```

## NVIDIA GPU training with WSL2

This project uses TensorFlow. Current TensorFlow releases do not use CUDA GPUs
from native Windows, so NVIDIA GPU training should run in WSL2 with Ubuntu.
The repository's requirements install the CUDA-enabled TensorFlow extra on
Linux and the regular Windows package on native Windows.

Install WSL2 from an elevated PowerShell prompt on Windows:

```powershell
wsl --install -d Ubuntu
```

After restarting and completing Ubuntu's first-time setup, run these commands
inside Ubuntu:

```bash
cd /mnt/c/Users/beren/OneDrive/Desktop/gabor-v-texton
sudo apt update
sudo apt install -y python3-venv python3-pip
mkdir -p ~/venvs ~/tmp
python3 -m venv ~/venvs/gabor-texton
source ~/venvs/gabor-texton/bin/activate
python -m pip install --upgrade pip
TMPDIR=~/tmp pip install --no-cache-dir -r requirements.txt
```

Keep the virtual environment in your WSL home directory rather than under
`/mnt/c`; this avoids filling the Windows-mounted temporary filesystem during
the large CUDA dependency install.

Verify that TensorFlow sees the GPU:

```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

Run training and require GPU execution:

```bash
python train_texture_gan.py --require-gpu
```

If the verification command prints an empty list, check `nvidia-smi` inside
Ubuntu and confirm that the Windows NVIDIA driver is current. Do not install a
separate Linux NVIDIA driver inside WSL2.
