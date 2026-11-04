"""Epoch-based schedules for the KL weight in the VAE objective."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class KLDWeightSchedule:
    """Ramp from zero to a target weight, optionally repeating each cycle.

    Epochs are one-based. A warmup of N >= 2 epochs uses zero in its first
    epoch and reaches ``target`` in epoch N. A one-epoch warmup uses the target
    immediately. Zero disables warmup. When supplied, ``cycle_epochs`` includes
    both the ramp and the remaining epochs held at the target.
    """

    target: float
    warmup_epochs: int = 0
    cycle_epochs: int | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.target, bool)
            or not isinstance(self.target, (int, float))
            or not math.isfinite(self.target)
            or self.target < 0
        ):
            raise ValueError("kld_alpha must be a finite nonnegative number")
        if (
            isinstance(self.warmup_epochs, bool)
            or not isinstance(self.warmup_epochs, int)
            or self.warmup_epochs < 0
        ):
            raise ValueError("kld_warmup_epochs must be an integer >= 0")
        if self.cycle_epochs is not None:
            if (
                isinstance(self.cycle_epochs, bool)
                or not isinstance(self.cycle_epochs, int)
                or self.cycle_epochs < 1
            ):
                raise ValueError("kld_cycle_epochs must be a positive integer or null")
            if self.warmup_epochs == 0 or self.cycle_epochs < self.warmup_epochs:
                raise ValueError(
                    "kld_cycle_epochs requires kld_warmup_epochs > 0 "
                    "and must be >= kld_warmup_epochs"
                )

    def __call__(self, epoch: int) -> float:
        """Return the KL weight for a one-based training epoch."""
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
            raise ValueError("epoch must be a positive integer")
        if self.warmup_epochs <= 1:
            return float(self.target)
        position = epoch - 1
        if self.cycle_epochs is not None:
            position %= self.cycle_epochs
        return self.target * min(1.0, position / (self.warmup_epochs - 1))
