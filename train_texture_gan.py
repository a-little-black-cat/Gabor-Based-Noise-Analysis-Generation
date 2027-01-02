import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

sys.path.insert(0, str(Path(__file__).parent / "gabor noise" / "Model"))
sys.path.insert(0, str(Path(__file__).parent / "gabor noise"))
sys.path.insert(0, str(Path(__file__).parent / "heeger_bergen"))
import cv2 as cv
from heeger_bergen import heeger_bergen
import gabor_extractor
import numpy as np
import optuna
import tensorflow as tf
from optuna.trial import TrialState
from training import PatchGAN, create_samples_gif
from texture_metrics import gabor_texture_distance
from scipy.spatial import Voronoi #for crack formation on rocks and other materials, we can use voronoi diagrams to create realistic crack patterns. This can be integrated into the texture generation process to enhance realism.

tf.config.optimizer.set_experimental_options({"remapping": False})


def parse_args():
    parser = argparse.ArgumentParser(description="Train the conditional texture GAN")
    parser.add_argument(
        "--from-save-state",
        action="store_true",
        help="Resume training from this run's model_weights directory",
    )
    parser.add_argument(
        "--gen-output-only",
        action="store_true",
        help="Generate outputs from saved model weights without training",
    )
    parser.add_argument(
        "--from-source",
        action="store_true",
        help="Generate non-GAN outputs from images in source_images",
    )
    parser.add_argument(
        "--material",
        choices=("grass", "gravel", "rock", "sand"),
        help=(
            "For GAN training, use this image from source_images instead of "
            "my_texture.png; with --from-source, generate only this material"
        ),
    )
    parser.add_argument(
        "--exclude-gan",
        action="store_true",
        help="Skip GAN training and generate only source-derived methods (requires --from-source)",
    )
    parser.add_argument(
        "--crack-network",
        action="store_true",
        help=(
            "Add a Voronoi crack overlay to rock source-generation outputs "
            "(requires --from-source)"
        ),
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Explicitly request the default fresh training behavior",
    )
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Stop instead of silently training on CPU when no GPU is detected",
    )
    parser.add_argument(
        "--max-patch-size",
        type=int,
        default=4096,
        help="Largest patch size considered during trials (default: 4096)",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=3,
        help="Total Optuna trials to complete (default: 3)",
    )
    parser.add_argument(
        "--steps-per-epoch",
        type=int,
        default=16,
        help="Maximum training batches per epoch (default: 16)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override trial and final-training epoch counts",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=1,
        help="GAN samples in output-only mode; source samples per method with --from-source",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print additional debug information during training",
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=32,
        help="Stride for patch extraction during training (default: 32)",
    )
    parser.add_argument(
        "--plenoptic-iterations",
        type=int,
        default=250,
        help="Portilla-Simoncelli synthesis iterations (default: 250)",
    )
    return parser.parse_args()


def write_state(path, state):
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def get_source_image_paths(source_directory):
    if not source_directory.is_dir():
        raise FileNotFoundError(
            f"Source image directory not found: {source_directory}"
        )
    return sorted(
        path
        for path in source_directory.iterdir()
        if path.is_file()
        and path.suffix.lower()
        in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    )


def add_voronoi_cracks(image, seed, cell_size=None):
    from scipy.spatial import Voronoi

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Voronoi crack overlays require an RGB image")
    height, width = image.shape[:2]
    if cell_size is None:
        cell_size = max(32, min(height, width) // 7)
    if cell_size < 1:
        raise ValueError("cell_size must be positive")
    rng = np.random.default_rng(seed)
    spacing = float(cell_size)
    jitter = spacing * 0.3
    points = [
        (
            x + rng.uniform(-jitter, jitter),
            y + rng.uniform(-jitter, jitter),
        )
        for y in np.arange(-2 * spacing, height + 2 * spacing, spacing)
        for x in np.arange(-2 * spacing, width + 2 * spacing, spacing)
    ]
    diagram = Voronoi(points)
    crack_mask = np.zeros((height, width), dtype=np.uint8)
    line_scale = max(1, round(min(height, width) / 512))
    for ridge in diagram.ridge_vertices:
        if len(ridge) != 2 or min(ridge) < 0:
            continue
        start, end = np.rint(diagram.vertices[ridge]).astype(int)
        thickness = line_scale * int(rng.choice((1, 2), p=(0.8, 0.2)))
        cv.line(
            crack_mask,
            tuple(start),
            tuple(end),
            255,
            thickness=thickness,
            lineType=cv.LINE_AA,
        )

    crack_strength = crack_mask.astype(np.float32)[..., None] / 255 * 0.75
    crack_color = np.array([28, 27, 25], dtype=np.float32)
    result = image.astype(np.float32) * (1 - crack_strength)
    result += crack_color * crack_strength
    return np.uint8(np.clip(result, 0, 255))


def generate_heeger_bergen_image(image, output_shape, seed):
    image_gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    synthesized = heeger_bergen(
        image_gray,
        out_shape=output_shape,
        n_scales=7,
        n_orient=4,
        n_iter=5,
        seed=seed,
    )
    return np.uint8(np.clip(synthesized, 0.0, 1.0) * 255)


def generate_plenoptic_image(image, output_shape, seed, iterations):
    try:
        import plenoptic as po
        import torch
    except ImportError as error:
        raise RuntimeError(
            "Portilla-Simoncelli output requires the `plenoptic` package and "
            "PyTorch. Install project requirements in the active environment."
        ) from error

    image_gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    target = torch.from_numpy(image_gray).unsqueeze(0).unsqueeze(0)
    if tuple(output_shape) != tuple(image_gray.shape):
        target = torch.nn.functional.interpolate(
            target,
            size=output_shape,
            mode="bilinear",
            align_corners=False,
        )
    torch.manual_seed(seed)
    target = target.contiguous()
    n_scales = min(7, int(np.log2(min(target.shape[-2:]))))
    output_height, output_width = target.shape[-2:]
    factor = 2**n_scales
    height, width = target.shape[-2:]
    new_height = (height // factor) * factor
    new_width = (width // factor) * factor
    if (new_height, new_width) != (height, width):
        top = (height - new_height) // 2
        left = (width - new_width) // 2
        target = target[..., top : top + new_height, left : left + new_width]
        target = target.contiguous()
    lowpass_size = min(target.shape[-2:]) // (2**n_scales)
    spatial_corr_width = min(5, lowpass_size)
    if spatial_corr_width % 2 == 0:
        spatial_corr_width -= 1
    model = po.models.PortillaSimoncelli(
        target.shape[-2:],
        n_scales=n_scales,
        n_orientations=5,
        spatial_corr_width=max(1, spatial_corr_width),
    ).eval()
    loss = po.loss.portilla_simoncelli_loss_factory(model, target)
    metamer = po.Metamer(target, model, loss_function=loss)
    metamer.setup(
        optimizer=torch.optim.LBFGS,
        optimizer_kwargs={
            "max_iter": 5,
            "max_eval": 5,
            "history_size": 20,
            "line_search_fn": "strong_wolfe",
            "lr": 1,
        },
    )
    metamer.synthesize(max_iter=iterations, store_progress=False)
    synthesized = metamer.metamer.detach().cpu().squeeze().numpy()
    if synthesized.shape != (output_height, output_width):
        synthesized = cv.resize(
            synthesized,
            (output_width, output_height),
            interpolation=cv.INTER_LINEAR,
        )
    return np.uint8(np.clip(synthesized, 0.0, 1.0) * 255)


def configure_device(require_gpu=False):
    """Report TensorFlow devices and optionally prevent an accidental CPU run."""
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("TensorFlow GPU(s):", ", ".join(str(gpu) for gpu in gpus))
    else:
        print("TensorFlow GPU(s): none; using CPU")
        if require_gpu:
            raise RuntimeError(
                "No TensorFlow GPU was detected. Run this project in WSL2 with "
                'a CUDA-enabled install (`pip install "tensorflow[and-cuda]"`), '
                "or omit --require-gpu to allow CPU training."
            )


def generate_outputs(
    trainer,
    source_height,
    source_width,
    output_directory,
    source_path,
    source_gabor_parameters,
    seed=42,
    num_images=1,
    plenoptic_iterations=250,
):
    generated_images = trainer.generate(
        count=num_images,
        seed=seed,
        crop_margin=trainer.patch_size // 16,
    ).numpy()
    for index, image in enumerate(generated_images):
        Image.fromarray(
            np.clip(image * 255.0, 0, 255).astype(np.uint8),
            mode="RGB",
        ).save(output_directory / f"generated_{index:03d}.png")
    generated_image = generated_images[0]
    generated_image = np.clip(generated_image * 255.0, 0, 255).astype(np.uint8)
    final_gabor_parameters = gabor_extractor.extract_gabor_parameters(generated_image)
    grayscale_image = gabor_extractor.generate_gabor_noise(
        source_height,
        source_width,
        final_gabor_parameters,
        seed=42,
    )

    power_spectrum = gabor_extractor.get_power_spectrum(grayscale_image)
    dominant_frequencies = gabor_extractor.estimate_dominant_frequencies(
        power_spectrum, num_frequencies=5
    )
    print("Dominant frequencies:")
    for item in dominant_frequencies:
        frequency = item["frequency"]
        print(f"  {frequency}: {item}")
        print(
            f"  {frequency} (in cycles per pixel): "
            f"{frequency / min(grayscale_image.shape)}"
        )

    generated_rgb = gabor_extractor.colorize_gabor_noise(
        grayscale_image, final_gabor_parameters
    )
    cv.imwrite(
        str(output_directory / "grayscale_gabor_noise.png"),
        np.uint8(grayscale_image * 255),
    )
    cv.imwrite(str(output_directory / "colorized_gabor_noise.png"), generated_rgb)

    source_grayscale_image = gabor_extractor.generate_gabor_noise(
        source_height,
        source_width,
        source_gabor_parameters,
        seed=42,
    )
    source_rgb = gabor_extractor.colorize_gabor_noise(
        source_grayscale_image,
        source_gabor_parameters,
    )
    cv.imwrite(
        str(output_directory / "source_grayscale_gabor_noise.png"),
        np.uint8(source_grayscale_image * 255),
    )
    cv.imwrite(
        str(output_directory / "source_colorized_gabor_noise.png"),
        source_rgb,
    )

    source_image = np.asarray(Image.open(source_path).convert("RGB"))
    Image.fromarray(
        generate_heeger_bergen_image(
            generated_image,
            (source_height, source_width),
            seed,
        ),
        mode="L",
    ).save(output_directory / "heeger_bergen_noise.png")
    Image.fromarray(
        generate_heeger_bergen_image(
            source_image,
            (source_height, source_width),
            seed,
        ),
        mode="L",
    ).save(output_directory / "source_heeger_bergen.png")
    Image.fromarray(
        generate_plenoptic_image(
            generated_image,
            (source_height, source_width),
            seed,
            plenoptic_iterations,
        ),
        mode="L",
    ).save(output_directory / "plenoptic_noise.png")
    Image.fromarray(
        generate_plenoptic_image(
            source_image,
            (source_height, source_width),
            seed,
            plenoptic_iterations,
        ),
        mode="L",
    ).save(output_directory / "source_plenoptic.png")
    return final_gabor_parameters


def generate_source_outputs(
    source_paths,
    output_directory,
    num_images,
    seed,
    plenoptic_iterations,
    crack_network=False,
):
    run_directory = output_directory / "source_generations" / datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )
    total_generated = 0
    for source_path in source_paths:
        with Image.open(source_path) as source_file:
            source_image = np.asarray(source_file.convert("RGB"))
        source_height, source_width = source_image.shape[:2]
        source_parameters = gabor_extractor.extract_gabor_parameters(source_path)
        source_output_directory = run_directory / source_path.stem
        source_output_directory.mkdir(parents=True, exist_ok=True)

        for index in range(num_images):
            image_seed = seed + index
            grayscale_gabor = gabor_extractor.generate_gabor_noise(
                source_height,
                source_width,
                source_parameters,
                seed=image_seed,
            )
            Image.fromarray(
                np.uint8(np.clip(grayscale_gabor * 255, 0, 255)),
                mode="L",
            ).save(source_output_directory / f"gabor_grayscale_{index:03d}.png")
            colorized_gabor = gabor_extractor.colorize_gabor_noise(
                grayscale_gabor,
                source_parameters,
            )
            Image.fromarray(colorized_gabor, mode="RGB").save(
                source_output_directory / f"gabor_colorized_{index:03d}.png"
            )
            if crack_network and source_path.stem.lower() == "rock":
                cracked_rock = add_voronoi_cracks(colorized_gabor, image_seed)
                Image.fromarray(cracked_rock, mode="RGB").save(
                    source_output_directory / f"rock_crack_network_{index:03d}.png"
                )
            Image.fromarray(
                generate_heeger_bergen_image(
                    source_image,
                    (source_height, source_width),
                    image_seed,
                ),
                mode="L",
            ).save(source_output_directory / f"heeger_bergen_{index:03d}.png")
            Image.fromarray(
                generate_plenoptic_image(
                    source_image,
                    (source_height, source_width),
                    image_seed,
                    plenoptic_iterations,
                ),
                mode="L",
            ).save(source_output_directory / f"plenoptic_{index:03d}.png")
            total_generated += 4 + int(
                crack_network and source_path.stem.lower() == "rock"
            )

        methods = (
            "Gabor grayscale, Gabor colorized, Heeger-Bergen, and Plenoptic"
        )
        if crack_network and source_path.stem.lower() == "rock":
            methods += ", plus Voronoi crack network"
        print(f"{source_path.name}: generated {num_images} images each for {methods}.")

    print(f"Generated {total_generated} non-GAN images in {run_directory.resolve()}")


def main():
    args = parse_args()
    if args.max_patch_size < 16 or args.max_patch_size & (args.max_patch_size - 1):
        raise ValueError("--max-patch-size must be a power of two and at least 16")
    if args.trials < 1 or args.steps_per_epoch < 1:
        raise ValueError("--trials and --steps-per-epoch must be at least 1")
    if args.epochs is not None and args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if args.num_images < 1:
        raise ValueError("--num-images must be at least 1")
    if args.plenoptic_iterations < 1:
        raise ValueError("--plenoptic-iterations must be at least 1")
    if args.from_source != args.exclude_gan:
        raise ValueError("--from-source and --exclude-gan must be used together")
    if args.crack_network and not args.from_source:
        raise ValueError("--crack-network requires --from-source --exclude-gan")
    if args.crack_network and args.material not in (None, "rock"):
        raise ValueError("--crack-network can only be used with rock source images")
    if args.from_source and (
        args.gen_output_only or args.from_save_state or args.clear
    ):
        raise ValueError(
            "--from-source --exclude-gan cannot be combined with training mode flags"
        )
    if args.from_source:
        source_directory = Path(__file__).resolve().parent / "source_images"
        available_source_paths = get_source_image_paths(source_directory)
        source_paths = (
            [
                path
                for path in available_source_paths
                if path.stem.lower() == args.material
            ]
            if args.material
            else available_source_paths
        )
        if not source_paths:
            if args.material:
                raise FileNotFoundError(
                    f"No source image found for material '{args.material}' "
                    f"in {source_directory}"
                )
            raise FileNotFoundError(
                f"No supported images found in {source_directory}"
            )
        generate_source_outputs(
            source_paths,
            Path("model_weights"),
            args.num_images,
            args.seed,
            args.plenoptic_iterations,
            args.crack_network,
        )
        return

    configure_device(require_gpu=args.require_gpu)
    if args.gen_output_only and (args.from_save_state or args.clear):
        raise ValueError(
            "--gen-output-only cannot be combined with --from-save-state or --clear"
        )
    if args.from_save_state and args.clear:
        raise ValueError("--from-save-state cannot be combined with --clear")
    if args.material:
        source_directory = Path(__file__).resolve().parent / "source_images"
        source_paths = [
            path
            for path in get_source_image_paths(source_directory)
            if path.stem.lower() == args.material
        ]
        if not source_paths:
            raise FileNotFoundError(
                f"No source image found for material '{args.material}' "
                f"in {source_directory}"
            )
        source_path = source_paths[0]
        output_directory = Path("model_weights") / args.material
    else:
        source_path = Path("my_texture.png")
        output_directory = Path("model_weights")
    if not source_path.is_file():
        raise FileNotFoundError(f"Source image not found: {source_path.resolve()}")

    print("dLog: Using source image:", source_path.resolve())
    with Image.open(source_path) as source_image:
        source_height, source_width = source_image.height, source_image.width

    state_path = output_directory / "training_state.json"
    if args.gen_output_only:
        if not state_path.is_file():
            raise FileNotFoundError(
                f"Cannot generate outputs: {state_path} was not found"
            )
        state = json.loads(state_path.read_text(encoding="utf-8"))
        best_hyperparameters = state.get("best_hyperparameters")
        if not best_hyperparameters:
            raise ValueError(
                "Cannot generate outputs: saved best_hyperparameters are missing"
            )
        source_parameters = gabor_extractor.extract_gabor_parameters(source_path)
        trainer = PatchGAN(
            source_image=source_path,
            gabor_parameters=source_parameters,
            patch_size=best_hyperparameters["patch_size"],
            latent_dim=best_hyperparameters["latent_dim"],
            learning_rate=best_hyperparameters["learning_rate"],
        )
        generator_weights = output_directory / "generator.weights.h5"
        if generator_weights.is_file():
            trainer.gan.generator.load_weights(generator_weights)
        else:
            checkpoint_path = tf.train.latest_checkpoint(
                str(output_directory / "checkpoints")
            )
            if checkpoint_path is None:
                raise FileNotFoundError(
                    "Cannot generate outputs: saved generator weights or checkpoints were not found"
                )
            checkpoint = tf.train.Checkpoint(
                generator=trainer.gan.generator,
                discriminator=trainer.gan.discriminator,
                generator_optimizer=trainer.generator_optimizer,
                discriminator_optimizer=trainer.discriminator_optimizer,
            )
            checkpoint.restore(checkpoint_path).expect_partial()
        final_gabor_parameters = generate_outputs(
            trainer,
            source_height,
            source_width,
            output_directory,
            source_path,
            source_parameters,
            num_images=args.num_images,
            plenoptic_iterations=args.plenoptic_iterations,
        )
        print("Final Gabor parameters of generated image:", final_gabor_parameters)
        print("Generated outputs using saved model state.")
        return

    if args.from_save_state:
        print("Resuming training from saved state...")
        if not output_directory.is_dir() or not state_path.is_file():
            raise FileNotFoundError(
                f"Cannot resume: {state_path} was not found"
            )
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        # A normal invocation starts a fresh run, matching the original script.
        # --clear is kept as a backwards-compatible explicit spelling of this
        # behavior.
        if output_directory.exists():
            shutil.rmtree(output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)
        state = {"phase": "optuna"}

    source_parameters = gabor_extractor.extract_gabor_parameters(source_path)
    hyperparameters = {
        "patch_size": [256, 512, 1024, 2048, 4096],
        "latent_dim": [64, 128, 256, 512],
        "epochs": [100, 200, 300, 400, 500, 1000],
        "stride": [8, 16, 32, 64, 128],
        "batch_size": [8, 16, 32],
        "learning_rate": [1e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3],
        "sample_interval": [5, 10, 20, 50],
        "sample_count": [4, 8, 16, 32],
    }
    hyperparameters["patch_size"] = [
        patch_size
        for patch_size in hyperparameters["patch_size"]
        if patch_size <= min(source_height, source_width)
        and patch_size <= args.max_patch_size
    ]
    if not hyperparameters["patch_size"]:
        raise ValueError(
            f"Source image ({source_width}x{source_height}) is smaller than every configured patch size"
        )

    study_path = output_directory / "optuna.db"
    study = optuna.create_study(
        study_name="texture_gan",
        direction="minimize",
        storage=f"sqlite:///{study_path.resolve().as_posix()}",
        load_if_exists=True,
    )
    state.update({"phase": "optuna"})
    write_state(state_path, state)

    def objective(trial):
        trainer = PatchGAN(
            source_image=source_path,
            gabor_parameters=source_parameters,
            patch_size=trial.suggest_categorical(
                "patch_size", hyperparameters["patch_size"]
            ),
            latent_dim=trial.suggest_categorical(
                "latent_dim", hyperparameters["latent_dim"]
            ),
            learning_rate=trial.suggest_categorical(
                "learning_rate", hyperparameters["learning_rate"]
            ),
        )
        trial_epochs = (
            args.epochs
            if args.epochs is not None
            else trial.suggest_categorical("epochs", hyperparameters["epochs"])
        )
        trainer.train(
            epochs=trial_epochs,
            batch_size=trial.suggest_categorical(
                "batch_size", hyperparameters["batch_size"]
            ),
            stride=trial.suggest_categorical("stride", hyperparameters["stride"]),
            sample_directory=output_directory / "optuna_samples",
            sample_interval=trial.suggest_categorical(
                "sample_interval", hyperparameters["sample_interval"]
            ),
            sample_count=trial.suggest_categorical(
                "sample_count", hyperparameters["sample_count"]
            ),
            steps_per_epoch=args.steps_per_epoch,
        )
        generated = trainer.generate(
            count=8,
            seed=trial.number,
            crop_margin=trainer.patch_size // 16,
        ).numpy()
        reference = np.asarray(Image.open(source_path).convert("RGB"))
        score = float(np.mean([
            gabor_texture_distance(reference, sample)
            for sample in generated
        ]))
        tf.keras.backend.clear_session()
        return score

    completed_trials = len(study.get_trials(states=[TrialState.COMPLETE]))
    if completed_trials < args.trials:
        study.optimize(objective, n_trials=args.trials - completed_trials)

    best_hyperparameters = study.best_params
    state.update(
        {
            "phase": "final_training",
            "best_hyperparameters": best_hyperparameters,
            "source_size": [source_height, source_width],
        }
    )
    write_state(state_path, state)

    trainer = PatchGAN(
        source_image=source_path,
        gabor_parameters=source_parameters,
        patch_size=best_hyperparameters["patch_size"],
        latent_dim=best_hyperparameters["latent_dim"],
        learning_rate=best_hyperparameters["learning_rate"],
    )
    history = trainer.train(
        epochs=args.epochs or best_hyperparameters["epochs"],
        batch_size=min(best_hyperparameters["batch_size"], 32),
        stride=best_hyperparameters["stride"],
        sample_directory=output_directory / "samples",
        sample_interval=best_hyperparameters["sample_interval"],
        sample_count=best_hyperparameters["sample_count"],
        checkpoint_directory=output_directory / "checkpoints",
        resume=args.from_save_state,
        steps_per_epoch=args.steps_per_epoch,
    )
    state["phase"] = "completed"
    write_state(state_path, state)

    trainer.save(output_directory)
    create_samples_gif(
        output_directory / "samples",
        output_directory / "training_progress.gif",
        duration=500,
    )

    final_gabor_parameters = generate_outputs(
        trainer,
        source_height,
        source_width,
        output_directory,
        source_path,
        source_parameters,
        num_images=args.num_images,
        plenoptic_iterations=args.plenoptic_iterations,
    )

    print("Final generator loss:", history["generator_loss"][-1])
    print("Final discriminator loss:", history["discriminator_loss"][-1])
    print("Final Gabor parameters of generated image:", final_gabor_parameters)
    print("Best hyperparameters found by Optuna:", best_hyperparameters)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(
            "\nTraining interrupted. Completed epochs are saved in this run's "
            "model_weights/checkpoints directory. Resume with --from-save-state "
            "and the same --material value, if one was used."
        )
        raise
