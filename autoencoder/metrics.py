"""Losses and metrics for autoencoder training and evaluation."""

from __future__ import annotations

import torch

from autoencoder.tokens import EOS_TOKEN, decode_tokens


__all__ = [
    "cross_entropy",
    "compute_elbo",
    "compute_recon_quality",
    "compute_sequence_quality",
    "compute_sequence_metrics",
    "compute_molecule_metrics",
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


def compute_recon_quality(
    batch_x: torch.Tensor, logits: torch.Tensor, eos_index: int | None = None,
) -> float:
    """Compute token-level reconstruction accuracy as a percentage.

    Parameters
    ----------
    batch_x : torch.Tensor
        One-hot encoded target batch with shape ``(size_b, size_s, size_v)``.
    logits : torch.Tensor
        Decoder output logits with shape ``(size_b, size_s, size_v)``.
    eos_index : int | None, optional
        Vocabulary index of the end-of-sequence token. When given, EOS target positions are
        excluded from the score and a prediction only counts as correct if no EOS was
        predicted earlier in the sequence.
        Default: ``None``.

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
    if eos_index is not None:
        mask &= batch_x.argmax(dim=-1) != eos_index  # Report chemical tokens separately from EOS.
    if not mask.any():
        return 0.0
    pred_idx = logits.argmax(dim=-1)
    true_idx = batch_x.argmax(dim=-1)
    matches = pred_idx == true_idx
    if eos_index is not None:
        matches &= (pred_idx == eos_index).cumsum(dim=1) == 0
    quality = 100.0 * matches[mask].float().mean()
    return quality.item()


def compute_sequence_quality(batch_x, logits):
    """Percentage matching all target tokens, including the learned EOS."""
    return compute_sequence_metrics(batch_x, logits)["sequence_accuracy"]


def compute_sequence_metrics(batch_x, logits):
    """Store exact SELFIES counts as well as their percentage."""
    mask = _real_token_mask(batch_x, logits)
    matches = (logits.argmax(dim=-1) == batch_x.argmax(dim=-1)) | ~mask
    exact = matches.all(dim=1) & mask.any(dim=1)
    correct, total = int(exact.sum().item()), len(exact)
    return {
        "sequence_accuracy": 100.0 * correct / total if total else 0.0,
        "sequence_correct": correct,
        "sequence_total": total,
    }


def compute_molecule_metrics(targets, predictions, symbols):
    """Compare full decoded molecules; invalid or missing-EOS outputs count as failures."""
    import selfies as sf
    from rdkit import Chem, rdBase

    mapping = dict(enumerate(symbols))
    eos_index = symbols.index(EOS_TOKEN)
    canonical = {}

    def molecule(sequence):
        text = decode_tokens(sequence, mapping)
        if text not in canonical:
            try:
                mol = Chem.MolFromSmiles(sf.decoder(text)) if text else None
                canonical[text] = Chem.MolToSmiles(mol) if mol is not None else None
            except (ValueError, sf.DecoderError):
                canonical[text] = None
        return canonical[text]

    correct = valid = terminated = 0
    with rdBase.BlockLogs():  # Invalid predictions are counted, without flooding training logs.
        for target, prediction in zip(targets.tolist(), predictions.tolist()):
            terminated += eos_index in prediction
            reference, decoded = molecule(target), molecule(prediction)
            valid += decoded is not None
            correct += decoded is not None and reference == decoded
    scale = 100.0 / len(targets) if len(targets) else 0.0
    return {
        "molecule_accuracy": correct * scale,
        "molecule_correct": correct,
        "molecule_total": len(targets),
        "decode_rate": valid * scale,
        "termination_rate": terminated * scale,
    }
