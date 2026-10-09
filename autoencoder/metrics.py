"""Losses and metrics for autoencoder training and evaluation."""

from __future__ import annotations

import torch


__all__ = [
    "cross_entropy",
    "compute_elbo",
    "compute_recon_quality",
]


def cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute mean categorical cross-entropy from unnormalized logits.

    Args:
        logits: Unnormalized class scores with shape ``(N, size_v)``, where
            ``N`` is the number of token positions and ``size_v`` is the
            vocabulary size.
        target: Integer target class indices with shape ``(N,)``.

    Returns:
        Scalar tensor containing the mean cross-entropy loss.
    """
    log_probs = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    row_idx = torch.arange(target.numel(), device=target.device)
    return -log_probs[row_idx, target].mean()


def compute_elbo(
    batch_x: torch.Tensor,
    logits: torch.Tensor,
    mus: torch.Tensor,
    log_vars: torch.Tensor,
    kld_alpha: float,
) -> torch.Tensor:
    """Compute the VAE evidence lower bound loss.

    The reconstruction term is categorical cross-entropy over token positions.
    The KL term compares the approximate posterior ``q(z | x)`` against a
    standard normal prior.

    Args:
        batch_x: One-hot encoded target batch with shape ``(size_b, size_s, size_v)``.
        logits: Decoder output logits with shape ``(size_b, size_s, size_v)``.
        mus: Mean of the approximate posterior with shape ``(size_b, size_z)``.
        log_vars: Log variance of the approximate posterior with shape ``(size_b, size_z)``.
        kld_alpha: Weight applied to the KL divergence term.

    Returns:
        Scalar tensor containing reconstruction loss plus weighted KL
        divergence.
    """
    inp = logits.reshape(-1, logits.shape[2])
    target = batch_x.reshape(-1, batch_x.shape[2]).argmax(1)
    recon_loss = cross_entropy(inp, target)
    kld = -0.5 * torch.mean(1.0 + log_vars - mus.pow(2) - log_vars.exp())
    return recon_loss + kld_alpha * kld


def compute_recon_quality(batch_x: torch.Tensor, logits: torch.Tensor) -> float:
    """Compute token-level reconstruction accuracy as a percentage.

    Args:
        batch_x: One-hot encoded target batch with shape ``(size_b, size_s, size_v)``.
        logits: Decoder output logits with shape ``(size_b, size_s, size_v)``.

    Returns:
        Percentage of token positions whose highest-logit prediction matches
        the one-hot target token.
    """
    pred_idx = logits.reshape(-1, logits.shape[2]).argmax(1)
    true_idx = batch_x.reshape(-1, batch_x.shape[2]).argmax(1)
    quality = 100.0 * (pred_idx == true_idx).float().mean()
    return quality.item()
