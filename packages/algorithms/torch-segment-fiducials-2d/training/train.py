"""Download training data for, and train, the fiducial segmentation network.

Run from the repository root with the package's `train` dependency group:

    uv run --package torch-segment-fiducials-2d --group train \
        packages/algorithms/torch-segment-fiducials-2d/training/train.py --help
"""

from pathlib import Path

import lightning as L
import typer
from datamodule import FiducialDataModule
from download_training_data import download_training_data
from lightning_module import FiducialSegmentationModule

cli = typer.Typer(add_completion=False, no_args_is_help=True)
OPTION_PROMPT_KWARGS = {"prompt": True, "prompt_required": True}


@cli.command(name="train", no_args_is_help=True)
def train_fiducial_segmentation_model(
    dataset_directory: Path = typer.Option(..., **OPTION_PROMPT_KWARGS),
    output_directory: Path = typer.Option("training", **OPTION_PROMPT_KWARGS),
    batch_size: int = 1,
    gradient_steps: int = 600,
    learning_rate: float = 1e-5,
) -> None:
    """Train a semantic segmentation model for fiducial detection."""
    model = FiducialSegmentationModule(
        batch_size=batch_size, learning_rate=learning_rate
    )
    data_module = FiducialDataModule(dataset_directory)
    trainer = L.Trainer(
        accelerator="auto",
        devices="auto",
        default_root_dir=output_directory,
        max_steps=gradient_steps,
        log_every_n_steps=10,
        check_val_every_n_epoch=None,
        val_check_interval=20,
        num_sanity_val_steps=0,
        enable_checkpointing=True,
    )
    trainer.fit(model, datamodule=data_module)


cli.command(name="download", no_args_is_help=True)(download_training_data)

if __name__ == "__main__":
    cli()
