"""Lightning training wrapper around the inference network.

`FiducialSegmentationModule` subclasses `ResidualUNet18`, so its state dict has
the same keys as the plain network. Checkpoints written during training can be
passed straight to `predict_probabilities(..., "fiducial", model_checkpoint_file=...)`,
and the released checkpoint can be loaded here for fine-tuning.
"""

from collections.abc import Callable
from typing import Any

import lightning as L
import torch
import torch.nn.functional as F
from dice import dice_loss, dice_score
from torch import optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

from torch_segment_micrograph._unet import ResidualUNet18


class FiducialSegmentationModule(ResidualUNet18, L.LightningModule):
    """Train a ResidualUNet18 for fiducial segmentation."""

    def __init__(self, batch_size: int = 4, learning_rate: float = 1e-05):
        super().__init__()
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.save_hyperparameters()

        self.validation_dice_score = 0
        self.validation_step_outputs: list[torch.Tensor] = []

    def training_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],
        batch_idx: int,
    ):
        images, labels = batch
        logits = self(images)  # (b, c, h, w)
        cross_entropy = F.cross_entropy(logits, labels)
        dice = dice_loss(ground_truth=labels, logits=logits)
        loss = cross_entropy + dice
        self.log(name="training loss", value=loss)
        return loss

    def validation_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],
        batch_idx: int,
    ):
        images, labels = batch
        logits = self(images)  # (b, c, h, w)
        dice = dice_score(ground_truth=labels, logits=logits)
        self.log("validation dice score", dice)
        self.validation_step_outputs.append(dice)
        return dice

    def on_validation_epoch_end(self):
        mean_dice_score = torch.mean(torch.as_tensor(self.validation_step_outputs))
        self.validation_dice_score = mean_dice_score
        self.log(name="validation dice score", value=mean_dice_score)
        self.validation_step_outputs.clear()

    def configure_optimizers(self):
        optimizer = optim.RMSprop(
            params=self.parameters(),
            lr=self.learning_rate,
            weight_decay=1e-8,
            momentum=0.9,
        )
        self.scheduler = ReduceLROnPlateau(optimizer, mode="max", patience=2)
        return optimizer

    def optimizer_step(
        self,
        epoch_idx: int,
        batch_idx: int,
        optimizer: torch.optim.Optimizer,
        optimizer_closure: Callable[[], Any] | None = None,
        **kwargs,
    ) -> None:
        self.log("learning rate", optimizer.param_groups[0]["lr"])
        if batch_idx == 0:  # call the scheduler after each validation
            self.scheduler.step(self.validation_dice_score)
            print(
                "\n"
                f"validation dice: {self.validation_dice_score}, "
                f"best: {self.scheduler.best}, "
                f"num_bad_epochs: {self.scheduler.num_bad_epochs}"
                "\n"
            )  # for debugging
        super().optimizer_step(
            epoch_idx, batch_idx, optimizer, optimizer_closure, **kwargs
        )
