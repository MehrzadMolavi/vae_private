"""Reusable training loop for autoencoder models."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import random
from typing import Any, Callable

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from autoencoder.base import AutoencoderOutput, BaseAutoencoder
from autoencoder.metrics import (
    compute_elbo, compute_recon_quality, compute_sequence_metrics, compute_molecule_metrics,
)
from autoencoder.schedules import KLDWeightSchedule


__all__ = [
    "AutoencoderTrainer",
    "AutoencoderTrainingConfig",
    "AutoencoderTrainingResult",
    "set_seed",
]


@dataclass
class AutoencoderTrainingConfig:
    """Settings used by the generic autoencoder trainer.

    Parameters
    ----------
    size_s : int
        Maximum sequence length.
    size_v : int
        Vocabulary size.
    num_epochs : int
        Maximum number of training epochs.
    lr_enc : float
        Encoder learning rate.
    lr_dec : float
        Decoder learning rate.
    kld_alpha : float
        Target weight applied to the KL-divergence term.
    device : Any
        Torch device used for training.
    log_dir : str | None, optional
        Optional TensorBoard log directory.
        Default: ``None``.
    report_every : int, optional
        Epoch interval for reconstruction-quality reporting.
        Default: ``10``.
    grad_clip_norm : float | None, optional
        Optional gradient clipping norm.
        Default: ``0.5``.
    early_stopping_patience : int | None, optional
        Number of reporting steps without improvement.
        Default: ``20``.
    early_stopping_min_quality : float, optional
        Minimum quality before early stopping applies.
        Default: ``60.0``.
    train_quality_batches : int, optional
        Number of training batches used for quality checks.
        Default: ``5``.
    kld_warmup_epochs : int, optional
        Epochs to ramp the KL weight from zero to kld_alpha. Zero disables warmup.
        Default: ``0``.
    kld_cycle_epochs : int | None, optional
        Repeat the warmup every this many epochs, holding the target after each ramp.
        None performs warmup only once. Must be at least kld_warmup_epochs.
        Default: ``None``.
    eos_index : int | None, optional
        Vocabulary index of the end-of-sequence token. When set, EOS positions are excluded
        from token-quality scoring and molecule-level metrics become available.
        Default: ``None``.
    symbols : list[str] | None, optional
        Ordered vocabulary symbols, used to decode sequences for molecule-level metrics
        (requires ``eos_index``).
        Default: ``None``.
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
    kld_warmup_epochs: int = 0
    kld_cycle_epochs: int | None = None
    eos_index: int | None = None
    symbols: list[str] | None = None


@dataclass
class AutoencoderTrainingResult:
    """Model and logged values produced by a training run.

    Parameters
    ----------
    model : BaseAutoencoder
        Composed autoencoder implementing the BaseAutoencoder interface.
    history : dict[str, list[float | int]], optional
        Recorded epoch, loss, KL weight, reporting epoch, training quality, and validation
        quality series, plus per-term loss and reconstruction metrics when available.
    best_epoch : int | None, optional
        Reporting epoch with the best validation quality (the restored weights), or None if
        no validation report was made.
    best_valid_quality : float | None, optional
        Validation quality at ``best_epoch``, or None if no validation report was made.
    """

    model: BaseAutoencoder
    history: dict[str, list[float | int]] = field(default_factory=dict)
    best_epoch: int | None = None
    best_valid_quality: float | None = None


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
    """Seed Python, NumPy and PyTorch RNGs so a full run is reproducible.

    Parameters
    ----------
    seed : int
        Seed for reproducible data splits and Python, NumPy, and PyTorch random generators.

    Returns
    -------
    None
        Seeds Python, NumPy, PyTorch CPU and, when available, CUDA generators.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class AutoencoderTrainer:
    """Train and evaluate a full autoencoder model.

    Notes
    -----
    ``fit`` runs the epoch loop with periodic validation, best-weight restoration, early
    stopping and TensorBoard logging; ``evaluate_quality`` scores reconstructions.
    """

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

        Parameters
        ----------
        model : BaseAutoencoder
            Autoencoder model to train.
        config : AutoencoderTrainingConfig
            Autoencoder training configuration.
        optimizer : torch.optim.Optimizer | None, optional
            Optional optimizer. If not provided, an Adam optimizer is built.
            Default: ``None``.
        batch_adapter : BatchAdapter | None, optional
            Optional function to convert a raw batch into model input, target, and target
            tokens. If not provided, the trainer expects batches to be tuples of ``(model_input,
            target, target_tokens)``.
            Default: ``None``.
        loss_fn : LossFn | None, optional
            Optional loss function. If not provided, the default VAE loss is used.
            Default: ``None``.
        metric_fn : MetricFn, optional
            Function to compute reconstruction quality. Defaults to ``compute_recon_quality``.
            Default: ``compute_recon_quality``.

        Raises
        ------
        ValueError
            If the model is not an instance of BaseAutoencoder.
        """
        if not isinstance(model, BaseAutoencoder):
            raise ValueError("Model must be an instance of BaseAutoencoder")

        self.model = model.to(config.device)
        self.config = config
        self.kld_schedule = KLDWeightSchedule(
            config.kld_alpha, config.kld_warmup_epochs, config.kld_cycle_epochs
        )
        self.batch_adapter = batch_adapter
        self.loss_fn = loss_fn or self._default_vae_loss
        self.metric_fn = metric_fn
        self.last_metrics = {}
        self.last_train_metrics = {}
        self.last_loss_terms = {}
        self._set_model_sequence_length(config.size_s)
        self.optimizer = optimizer or self._build_optimizer()

    def fit(self, train_loader, val_loader, test_loader=None) -> AutoencoderTrainingResult:
        """Train the model and return the model plus training history.

        Parameters
        ----------
        train_loader : torch.utils.data.DataLoader
            Iterable of training batches.
        val_loader : torch.utils.data.DataLoader
            Iterable of validation batches.
        test_loader : torch.utils.data.DataLoader | None, optional
            Iterable of test batches. When given, test reconstruction quality is evaluated at
            every report and logged to TensorBoard (``Recon/test*``) and the history
            (``test_quality``, ``test_*``). It is only monitored: best-epoch selection and
            early stopping use the validation set alone.
            Default: ``None``.

        Returns
        -------
        AutoencoderTrainingResult
            Final trained model and recorded loss/reconstruction history.

        Notes
        -----
        Validation is performed every report_every epochs and at the final epoch. Patience
        counts reports rather than epochs, and early stopping requires best quality to exceed
        early_stopping_min_quality. Best-validation weights are restored before returning.
        TensorBoard logging is always created by this trainer.
        """
        writer = SummaryWriter(log_dir=self.config.log_dir)
        history: dict[str, list[float | int]] = {
            "epoch": [],
            "loss": [],
            "kld_alpha": [],
            "report_epoch": [],
            "train_quality": [],
            "valid_quality": [],
        }
        if test_loader is not None:
            history["test_quality"] = []

        best_valid_quality = float("-inf")
        best_state = None
        best_epoch = None
        epochs_without_improvement = 0

        try:
            for epoch in range(1, self.config.num_epochs + 1):
                kld_alpha = self.kld_schedule(epoch)
                avg_loss = self._train_epoch(train_loader, epoch)
                history["epoch"].append(epoch)
                history["loss"].append(avg_loss)
                history["kld_alpha"].append(kld_alpha)
                writer.add_scalar("Loss/train", avg_loss, epoch)
                writer.add_scalar("KL/alpha", kld_alpha, epoch)
                for name, value in self.last_train_metrics.items():
                    history.setdefault(name, []).append(value)
                    writer.add_scalar(f"Loss/{name}", value, epoch)
                if "kl_loss" in self.last_train_metrics:
                    # Raw KL is measured divergence; alpha scales its contribution to the loss.
                    weighted_kl = kld_alpha * self.last_train_metrics["kl_loss"]
                    history.setdefault("weighted_kl_loss", []).append(weighted_kl)
                    writer.add_scalar("KL/weighted", weighted_kl, epoch)

                if epoch % self.config.report_every != 0 and epoch != self.config.num_epochs:
                    continue

                train_quality = self.evaluate_quality(
                    train_loader,
                    max_batches=self.config.train_quality_batches,
                )
                train_metrics = dict(self.last_metrics)
                valid_quality = self.evaluate_quality(val_loader)
                valid_metrics = dict(self.last_metrics)
                test_quality = None
                if test_loader is not None:
                    test_quality = self.evaluate_quality(test_loader)
                    test_metrics = dict(self.last_metrics)
                    self.last_metrics = valid_metrics  # reports below use validation metrics

                history["report_epoch"].append(epoch)
                history["train_quality"].append(train_quality)
                history["valid_quality"].append(valid_quality)

                writer.add_scalar("Recon/train", train_quality, epoch)
                writer.add_scalar("Recon/valid", valid_quality, epoch)
                splits = [("train", train_metrics), ("valid", valid_metrics)]
                if test_quality is not None:
                    history["test_quality"].append(test_quality)
                    writer.add_scalar("Recon/test", test_quality, epoch)
                    splits.append(("test", test_metrics))
                for split, metrics in splits:
                    for name, value in metrics.items():
                        history.setdefault(f"{split}_{name}", []).append(value)
                        writer.add_scalar(f"Recon/{split}_{name}", value, epoch)

                molecule_report = (
                    f" | molecules {self.last_metrics['molecule_accuracy']:.1f}%"
                    if "molecule_accuracy" in self.last_metrics else ""
                )
                print(
                    f"Epoch {epoch:4d} | "
                    f"loss {avg_loss:.4f} | "
                    f"KL weight {kld_alpha:.4g} | "
                    f"train {train_quality:.1f}% | "
                    f"val tokens {valid_quality:.1f}%{molecule_report}"
                    + (f" | test tokens {test_quality:.1f}%" if test_quality is not None else "")
                )

                if valid_quality > best_valid_quality:
                    best_valid_quality = valid_quality
                    best_epoch = epoch
                    # Clone tensors so later optimizer steps cannot overwrite the best weights.
                    best_state = {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}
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

        if best_state is not None:
            self.model.load_state_dict(best_state)
        print(f"Training complete. Restored best epoch: {best_epoch}")
        return AutoencoderTrainingResult(
            model=self.model, history=history, best_epoch=best_epoch,
            best_valid_quality=best_valid_quality if best_state is not None else None,
        )

    def evaluate_quality(self, loader, max_batches: int | None = None, *, sample: bool = False) -> float:
        """Return reconstruction quality for a data loader.

        Parameters
        ----------
        loader : torch.utils.data.DataLoader
            Iterable of evaluation batches in the format accepted by the batch adapter.
        max_batches : int | None, optional
            Optional maximum number of evaluation batches; None evaluates the full loader.
            Default: ``None``.
        sample : bool, optional
            Reconstruct from a sampled latent (full forward pass) instead of the deterministic
            posterior mean.
            Default: ``False``.

        Returns
        -------
        float
            Reconstruction score across evaluated batches, or zero for no real tokens.

        Notes
        -----
        Mean decoding is deterministic; sample=True measures sampled VAE reconstruction.
        Token scores exclude PAD/EOS. Reconstruction percentages and counts are in last_metrics.
        """
        was_training = self.model.training
        self.model.eval()
        total_quality = 0.0
        total_weight = 0
        num_batches = 0
        metric_totals = {}
        count_metrics = {"sequence_correct", "sequence_total", "molecule_correct", "molecule_total"}
        num_molecules = 0
        device = next(self.model.parameters()).device
        devices = [device.index] if device.type == "cuda" else []
        try:
            # Evaluation must not consume the random stream used by training.
            with torch.no_grad(), torch.random.fork_rng(devices=devices):
                for batch in loader:
                    if max_batches is not None and num_batches >= max_batches:
                        break
                    model_input, batch_x, target_tokens = (
                    self._unpack_prepared_batch(batch)
                    if self.batch_adapter is None
                    else
                    self.batch_adapter(batch, self.config)
                    )
                    if sample:
                        output = self.model(model_input, target_tokens=target_tokens)
                    else:
                        # Use the posterior mean for evaluation; training still samples z.
                        encoded = self.model.encode(model_input)
                        output = AutoencoderOutput(
                            logits=self.model.decode(encoded.embedding, target_tokens=target_tokens),
                            z=encoded.embedding, embedding=encoded.embedding, aux=encoded.aux,
                        )
                    token_metric = self.metric_fn is compute_recon_quality
                    weight = 1
                    if token_metric:
                        mask = batch_x.ne(0).any(dim=-1)
                        if self.config.eos_index is not None:
                            mask &= batch_x.argmax(dim=-1) != self.config.eos_index
                        weight = mask.sum().item()
                    if weight:
                        quality = (
                            compute_recon_quality(batch_x, output.logits, self.config.eos_index)
                            if self.metric_fn is compute_recon_quality
                            else self.metric_fn(batch_x, output.logits)
                        )
                        total_quality += quality * weight
                        total_weight += weight
                    metrics = compute_sequence_metrics(batch_x, output.logits) if token_metric else {}
                    if token_metric and self.config.eos_index is not None and self.config.symbols is not None:
                        targets = batch_x.argmax(dim=-1).masked_fill(~batch_x.ne(0).any(dim=-1), self.config.size_v)
                        metrics.update(compute_molecule_metrics(
                            targets.cpu(), output.logits.argmax(dim=-1).cpu(), self.config.symbols,
                        ))
                    for name, value in metrics.items():
                        # Add raw counts; weight percentages by the number of evaluated rows.
                        contribution = value if name in count_metrics else value * len(batch_x)
                        metric_totals[name] = metric_totals.get(name, 0) + contribution
                    num_molecules += len(batch_x)
                    num_batches += 1
        finally:
            self.model.train(was_training)
        self.last_metrics = {
            name: value if name in count_metrics else value / max(1, num_molecules)
            for name, value in metric_totals.items()
        }

        return total_quality / max(1, total_weight)

    def _train_epoch(self, train_loader, epoch: int) -> float:
        """Optimize the model for one pass over the training loader.

        Parameters
        ----------
        train_loader : torch.utils.data.DataLoader
            Iterable of training batches.
        epoch : int
            Current epoch number, used in non-finite-loss diagnostics.

        Returns
        -------
        float
            Mean scalar loss across training batches.
        """
        self.model.train()
        # Give custom losses the effective weight without overwriting the target
        # in the original config or the saved checkpoint settings.
        epoch_config = replace(self.config, kld_alpha=self.kld_schedule(epoch))
        epoch_loss = 0.0
        num_batches = 0
        loss_terms = {}

        for batch in train_loader:
            model_input, batch_x, target_tokens = (
            self._unpack_prepared_batch(batch)
            if self.batch_adapter is None
            else
            self.batch_adapter(batch, self.config)
            )
            # Decode from the encoder's stable embedding (the posterior mean for VAEs);
            # mu/log_var stay in ``aux`` for the KL term.
            encoded = self.model.encode(model_input)
            output = AutoencoderOutput(
                logits=self.model.decode(encoded.embedding, target_tokens=target_tokens),
                z=encoded.embedding, embedding=encoded.embedding, aux=encoded.aux,
            )
            self.last_loss_terms = {}
            loss = self.loss_fn(batch_x, output, epoch_config)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss ({loss.item()}) at epoch {epoch}, batch {num_batches}"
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
            for name, value in self.last_loss_terms.items():
                loss_terms[name] = loss_terms.get(name, 0.0) + value
            num_batches += 1

        self.last_train_metrics = {name: value / max(1, num_batches) for name, value in loss_terms.items()}
        return epoch_loss / max(1, num_batches)

    def _unpack_prepared_batch(
        self,
        batch: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Validate and move a pre-adapted three-element batch.

        Parameters
        ----------
        batch : Any
            Raw loader batch, or a prepared (model_input, target, target_tokens) triple when no
            adapter is provided.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor or None]
            Model input, targets, and optional tokens moved to the trainer device.
        """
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
            None if target_tokens is None else target_tokens.to(self.config.device)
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
        """Compute the default VAE training objective.

        Parameters
        ----------
        batch_x : torch.Tensor
            Model input or one-hot reconstruction targets, as specified by the method contract;
            targets use shape (batch, sequence, vocabulary).
        output : AutoencoderOutput
            Model forward result, including logits, latent mean, and auxiliary VAE tensors.
        config : AutoencoderTrainingConfig
            Trainer settings including dimensions, device, and loss hyperparameters.

        Returns
        -------
        torch.Tensor
            Scalar reconstruction loss plus the weighted Gaussian KL term.
        """
        loss = compute_elbo(
            batch_x,
            output.logits,
            output.embedding,
            output.aux["log_var"],
            kld_alpha=config.kld_alpha,
        )
        # Separate terms reveal whether KL pressure is overwhelming reconstruction.
        mu, log_var = output.embedding.detach(), output.aux["log_var"].detach()
        kld = (-0.5 * (1 + log_var - mu.square() - log_var.exp()).mean()).item()
        self.last_loss_terms = {
            "reconstruction_loss": loss.detach().item() - config.kld_alpha * kld,
            "kl_loss": kld,
        }
        return loss

    def _build_optimizer(self) -> torch.optim.Optimizer:
        """Construct Adam using the model's parameter-group hook.

        Returns
        -------
        torch.optim.Adam
            Adam optimizer using the model-provided parameter groups.
        """
        parameter_groups = self.model.optimizer_parameter_groups(
            lr_enc=self.config.lr_enc,
            lr_dec=self.config.lr_dec,
        )
        return torch.optim.Adam(parameter_groups)

    def _set_model_sequence_length(self, size_s: int) -> None:
        """Set the sequence length on compatible decoder modules.

        Parameters
        ----------
        size_s : int
            Number of sequence positions decoded per sample.

        Returns
        -------
        None
            Updates decoder.size_s when the model exposes that attribute.
        """
        if hasattr(self.model, "decoder") and hasattr(self.model.decoder, "size_s"):
            self.model.decoder.size_s = size_s

    def _should_stop_early(
        self,
        epochs_without_improvement: int,
        best_valid_quality: float,
    ) -> bool:
        """Evaluate patience and quality conditions for early stopping.

        Parameters
        ----------
        epochs_without_improvement : int
            Number of consecutive validation reports without a new best score.
        best_valid_quality : float
            Best validation reconstruction percentage observed so far.

        Returns
        -------
        bool
            True when patience is exhausted and the best score exceeds the minimum quality.
        """
        patience = self.config.early_stopping_patience
        return (
            patience is not None
            and epochs_without_improvement >= patience
            and best_valid_quality > self.config.early_stopping_min_quality
        )
