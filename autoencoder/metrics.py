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

    Parameters
    ----------
    logits : torch.Tensor
        Unnormalized class scores with shape ``(N, size_v)``, where ``N`` is the number of
        token positions and ``size_v`` is the vocabulary size.
    target : torch.Tensor
        Integer target class indices with shape ``(N,)``.

    Returns
    -------
    torch.Tensor
        Scalar tensor containing the mean cross-entropy loss.
    """
    log_probs = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    row_idx = torch.arange(target.numel(), device=target.device)
    return -log_probs[row_idx, target].mean()


def _real_token_mask(batch_x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """Identify non-padding target rows and check reconstruction dimensions."""
    if batch_x.ndim != 3 or batch_x.shape != logits.shape or batch_x.shape[-1] == 0:
        raise ValueError("Targets and logits must have matching (batch, sequence, vocabulary) shapes")
    return batch_x.ne(0).any(dim=-1)


def compute_elbo(
    batch_x: torch.Tensor,
    logits: torch.Tensor,
    mus: torch.Tensor,
    log_vars: torch.Tensor,
    kld_alpha: float,
) -> torch.Tensor:
    """Compute the VAE evidence lower bound loss.

    The reconstruction term is categorical cross-entropy over real token positions.
    The KL term compares the approximate posterior ``q(z | x)`` against a
    standard normal prior.

    Parameters
    ----------
    batch_x : torch.Tensor
        One-hot encoded target batch with shape ``(size_b, size_s, size_v)``.
    logits : torch.Tensor
        Decoder output logits with shape ``(size_b, size_s, size_v)``.
    mus : torch.Tensor
        Mean of the approximate posterior with shape ``(size_b, size_z)``.
    log_vars : torch.Tensor
        Log variance of the approximate posterior with shape ``(size_b, size_z)``.
    kld_alpha : float
        Weight applied to the KL divergence term.

    Returns
    -------
    torch.Tensor
        Scalar tensor containing reconstruction loss plus weighted KL divergence.

    Notes
    -----
    All-zero target rows represent padding and do not contribute to reconstruction loss
    or its gradients. A batch containing only padding has zero reconstruction loss; its
    KL term is still computed normally.
    """
    mask = _real_token_mask(batch_x, logits).reshape(-1)
    inp = logits.reshape(-1, logits.shape[2])
    target = batch_x.reshape(-1, batch_x.shape[2])[mask].argmax(1)
    real_logits = inp[mask]
    # An empty sum is differentiable and gives zero gradients for all padding logits.
    recon_loss = cross_entropy(real_logits, target) if target.numel() else real_logits.sum()
    kld = -0.5 * torch.mean(1.0 + log_vars - mus.pow(2) - log_vars.exp())
    return recon_loss + kld_alpha * kld


def compute_recon_quality(batch_x: torch.Tensor, logits: torch.Tensor) -> float:
    """Compute token-level reconstruction accuracy as a percentage.

    Parameters
    ----------
    batch_x : torch.Tensor
        One-hot encoded target batch with shape ``(size_b, size_s, size_v)``.
    logits : torch.Tensor
        Decoder output logits with shape ``(size_b, size_s, size_v)``.

    Returns
    -------
    float
        Percentage of real token positions whose highest-logit prediction matches the
        one-hot target token. Returns zero when there are no real tokens.

    Notes
    -----
    All-zero target rows are padding and are excluded from the score. This remains token
    accuracy rather than whole-molecule exact-match accuracy.
    """
    mask = _real_token_mask(batch_x, logits)
    if not mask.any():
        return 0.0
    pred_idx = logits.argmax(dim=-1)
    true_idx = batch_x.argmax(dim=-1)
    quality = 100.0 * (pred_idx == true_idx)[mask].float().mean()
    return quality.item()
