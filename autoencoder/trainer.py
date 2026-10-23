"""Reusable training loop for autoencoder models."""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Any, Callable

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from autoencoder.base import AutoencoderOutput, BaseAutoencoder
from autoencoder.metrics import compute_elbo, compute_recon_quality


__all__ = [
    "AutoencoderTrainer",
    "AutoencoderTrainingConfig",
    "AutoencoderTrainingResult",
    "set_seed",
]


@dataclass
class AutoencoderTrainingConfig:
    """Settings used by the generic autoencoder trainer.

    Attributes:
        size_s: Maximum sequence length.
        size_v: Vocabulary size.
        num_epochs: Maximum number of training epochs.
        lr_enc: Encoder learning rate.
        lr_dec: Decoder learning rate.
        kld_alpha: Weight applied to the KL-divergence term.
        device: Torch device used for training.
        log_dir: Optional TensorBoard log directory.
        report_every: Epoch interval for reconstruction-quality reporting.
        grad_clip_norm: Optional gradient clipping norm.
        early_stopping_patience: Number of reporting steps without improvement.
        early_stopping_min_quality: Minimum quality before early stopping applies.
        train_quality_batches: Number of training batches used for quality checks.
    """

    size_s: int
    size_v: int
    num_epochs: int
    lr_enc: float
    lr_dec: float
    kld_alpha: float
    device: Any
    log_dir: str | None = None
    report_every: int = 10
    grad_clip_norm: float | None = 0.5
    early_stopping_patience: int | None = 20
    early_stopping_min_quality: float = 60.0
    train_quality_batches: int = 5


@dataclass
class AutoencoderTrainingResult:
    """Model and logged values produced by a training run."""

    model: BaseAutoencoder
    history: dict[str, list[float | int]] = field(default_factory=dict)


BatchAdapter = Callable[
    [Any, AutoencoderTrainingConfig],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
]
LossFn = Callable[
    [torch.Tensor, AutoencoderOutput, AutoencoderTrainingConfig],
    torch.Tensor,
]
MetricFn = Callable[[torch.Tensor, torch.Tensor], float]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch RNGs so a full run is reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class AutoencoderTrainer:
    """Train and evaluate a full autoencoder model."""

    def __init__(
        self,
        model: BaseAutoencoder,
        config: AutoencoderTrainingConfig,
        optimizer: torch.optim.Optimizer | None = None,
        batch_adapter: BatchAdapter | None = None,
        loss_fn: LossFn | None = None,
        metric_fn: MetricFn = compute_recon_quality,
    ) -> None:
        """Initialize a trainer for a full autoencoder model.

        Args:
            model: Autoencoder model to train.
            config: Autoencoder training configuration.
            optimizer: Optional optimizer. If not provided, an Adam optimizer is built.
            batch_adapter: Optional function to convert a raw batch into model
                input, target, and target tokens. If not provided, the trainer
                expects batches to be tuples of ``(model_input, target,
                target_tokens)``.
            loss_fn: Optional loss function. If not provided, the default VAE loss is used.
            metric_fn: Function to compute reconstruction quality. Defaults to
                ``compute_recon_quality``.

        Raises:
            ValueError: If the model is not an instance of BaseAutoencoder.

        """
        if not isinstance(model, BaseAutoencoder):
            raise ValueError("Model must be an instance of BaseAutoencoder")

        self.model = model.to(config.device)
        self.config = config
        self.batch_adapter = batch_adapter
        self.loss_fn = loss_fn or self._default_vae_loss
        self.metric_fn = metric_fn
        self._set_model_sequence_length(config.size_s)
        self.optimizer = optimizer or self._build_optimizer()

    def fit(self, train_loader, val_loader) -> AutoencoderTrainingResult:
        """Train the model and return the model plus training history."""
        writer = SummaryWriter(log_dir=self.config.log_dir)
        history: dict[str, list[float | int]] = {
            "epoch": [],
            "loss": [],
            "report_epoch": [],
            "train_quality": [],
            "valid_quality": [],
        }

        best_valid_quality = 0.0
        epochs_without_improvement = 0

        try:
            for epoch in range(1, self.config.num_epochs + 1):
                avg_loss = self._train_epoch(train_loader, epoch)
                history["epoch"].append(epoch)
                history["loss"].append(avg_loss)
                writer.add_scalar("Loss/train", avg_loss, epoch)

                if epoch % self.config.report_every != 0:
                    continue

                train_quality = self.evaluate_quality(
                    train_loader,
                    max_batches=self.config.train_quality_batches,
                )
                valid_quality = self.evaluate_quality(val_loader)

                history["report_epoch"].append(epoch)
                history["train_quality"].append(train_quality)
                history["valid_quality"].append(valid_quality)

                writer.add_scalar("Recon/train", train_quality, epoch)
                writer.add_scalar("Recon/valid", valid_quality, epoch)

                print(
                    f"Epoch {epoch:4d} | "
                    f"loss {avg_loss:.4f} | "
                    f"train {train_quality:.1f}% | "
                    f"val {valid_quality:.1f}%"
                )

                if valid_quality > best_valid_quality:
                    best_valid_quality = valid_quality
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1

                if self._should_stop_early(
                    epochs_without_improvement,
                    best_valid_quality,
                ):
                    print("Early stopping triggered")
                    break
        finally:
            writer.close()

        print("Training complete.")
        return AutoencoderTrainingResult(model=self.model, history=history)

    def evaluate_quality(self, loader, max_batches: int | None = None) -> float:
        """Return average reconstruction quality for a data loader."""
        self.model.eval()
        total_quality = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in loader:
                batch_x, output = self._run_model_on_batch(batch)
                total_quality += self.metric_fn(batch_x, output.logits)
                num_batches += 1

                if max_batches is not None and num_batches >= max_batches:
                    break

        return total_quality / max(1, num_batches)

    def _train_epoch(self, train_loader, epoch: int) -> float:
        self.model.train()
        epoch_loss = 0.0
        num_batches = 0

        for batch in train_loader:
            batch_x, output = self._run_model_on_batch(batch)
            loss = self.loss_fn(batch_x, output, self.config)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss ({loss.item()}) at epoch {epoch}, "
                    f"batch {num_batches}"
                )

            self.optimizer.zero_grad()
            loss.backward()
            if self.config.grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.grad_clip_norm,
                )
            self.optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        return epoch_loss / max(1, num_batches)

    def _run_model_on_batch(
        self,
        batch: Any,
    ) -> tuple[torch.Tensor, AutoencoderOutput]:
        if self.batch_adapter is None:
            model_input, batch_x, target_tokens = self._unpack_prepared_batch(batch)
        else:
            model_input, batch_x, target_tokens = self.batch_adapter(batch, self.config)
        output = self.model(model_input, target_tokens=target_tokens)
        return batch_x, output

    def _unpack_prepared_batch(
        self,
        batch: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if not isinstance(batch, (tuple, list)) or len(batch) != 3:
            raise TypeError(
                "AutoencoderTrainer requires either a batch_adapter or batches "
                "shaped as (model_input, target, target_tokens)."
            )

        model_input, batch_x, target_tokens = batch
        if not isinstance(model_input, torch.Tensor):
            raise TypeError("Prepared batch model_input must be a torch.Tensor.")
        if not isinstance(batch_x, torch.Tensor):
            raise TypeError("Prepared batch target must be a torch.Tensor.")
        if target_tokens is not None and not isinstance(target_tokens, torch.Tensor):
            raise TypeError("Prepared batch target_tokens must be a torch.Tensor or None.")

        prepared_target_tokens = (
            None
            if target_tokens is None
            else target_tokens.to(self.config.device)
        )
        return (
            model_input.to(self.config.device),
            batch_x.to(self.config.device),
            prepared_target_tokens,
        )

    def _default_vae_loss(
        self,
        batch_x: torch.Tensor,
        output: AutoencoderOutput,
        config: AutoencoderTrainingConfig,
    ) -> torch.Tensor:
        return compute_elbo(
            batch_x,
            output.logits,
            output.embedding,
            output.aux["log_var"],
            kld_alpha=config.kld_alpha,
        )

    def _build_optimizer(self) -> torch.optim.Optimizer:
        parameter_groups = self.model.optimizer_parameter_groups(
            lr_enc=self.config.lr_enc,
            lr_dec=self.config.lr_dec,
        )
        return torch.optim.Adam(parameter_groups)

    def _set_model_sequence_length(self, size_s: int) -> None:
        if hasattr(self.model, "decoder") and hasattr(self.model.decoder, "size_s"):
            self.model.decoder.size_s = size_s

    def _should_stop_early(
        self,
        epochs_without_improvement: int,
        best_valid_quality: float,
    ) -> bool:
        patience = self.config.early_stopping_patience
        return (
            patience is not None
            and epochs_without_improvement >= patience
            and best_valid_quality > self.config.early_stopping_min_quality
        )
