"""Regression checks for molecule leakage, sequence endings, and model selection."""

from unittest.mock import patch

import numpy as np
import pytest
import selfies as sf
import torch
import yaml
from torch.utils.data import DataLoader

from autoencoder.metrics import (
    compute_elbo, compute_recon_quality, compute_sequence_quality, compute_molecule_metrics,
)
from autoencoder.models import build_autoencoder_model
from autoencoder.tokens import EOS_TOKEN, decode_tokens
from autoencoder.trainer import AutoencoderTrainer, AutoencoderTrainingConfig
from datasets.db_nhc.pipeline import generate_nhc_ligand_representations
from datasets.db_nhc.tokenizer import build_vocabulary, encode_selfies_to_indices, decode_indices
from preprocessing import load_autoencoder_dataset, token_index_batch_to_flat_one_hot, to_one_hot


@pytest.fixture(autouse=True)
def small_cpu_run():
    torch.set_num_threads(1)


def encoded(smiles):
    selfies = [sf.encoder(s) for s in smiles]
    symbols, mapping, inverse = build_vocabulary(selfies)
    tokens, size_s = encode_selfies_to_indices(selfies, mapping)
    return selfies, symbols, mapping, inverse, tokens, size_s


def test_eos_roundtrip_and_padding_gradients():
    selfies, symbols, mapping, inverse, tokens, _ = encoded(["C", "CO"])
    eos, pad = mapping[EOS_TOKEN], len(symbols)
    assert tokens[0].tolist() == [mapping["[C]"], eos, pad]
    assert [decode_indices(row, inverse) for row in tokens] == selfies
    assert decode_indices([mapping["[C]"], eos, mapping["[O]"]], inverse) == "[C]"
    assert decode_indices([mapping["[C]"]] * 3, inverse) == ""

    targets = to_one_hot(tokens, pad, "cpu")
    logits = torch.zeros_like(targets, requires_grad=True)
    compute_elbo(targets, logits, torch.zeros(2, 2), torch.zeros(2, 2), 0).backward()
    assert torch.count_nonzero(logits.grad[0, 1]) > 0  # EOS must be learned.
    assert torch.count_nonzero(logits.grad[0, 2]) == 0  # PAD must stay ignored.


def test_extra_generated_tokens_fail_molecule_reconstruction():
    _, symbols, mapping, _, tokens, _ = encoded(["CO", "CCC"])
    c, o, eos = mapping["[C]"], mapping["[O]"], mapping[EOS_TOKEN]
    target = tokens[:1].long()
    prediction = torch.tensor([[c, o, c, eos]])
    logits = torch.nn.functional.one_hot(prediction, len(symbols)).float() * 10
    targets = to_one_hot(target, len(symbols), "cpu")
    assert compute_recon_quality(targets, logits, eos) == 100
    assert compute_sequence_quality(targets, logits) == 0
    assert compute_molecule_metrics(target, prediction, symbols) == {
        "molecule_accuracy": 0, "decode_rate": 100, "termination_rate": 100,
    }
    missing_end = torch.tensor([[c, o, c, c]])
    assert compute_molecule_metrics(target, missing_end, symbols)["decode_rate"] == 0
    early_end = torch.tensor([[c, eos, o, c]])
    early_logits = torch.nn.functional.one_hot(early_end, len(symbols)).float()
    assert compute_recon_quality(targets, early_logits, eos) == 50


def test_generation_deduplicates_equivalent_smiles_before_split(tmp_path):
    config = tmp_path / "data.yaml"
    config.write_text(yaml.safe_dump({
        "paths": {"path_output": str(tmp_path / "data.npz"), "path_xyz_dir": None},
        "runtime": {"num_cores": 1},
    }), encoding="utf-8")
    with patch("datasets.db_nhc.data.generate_nhc_smiles", return_value=(
        ["CCO", "OCC", "N", "O", "bad"], ["first", "alias", "n", "o", "invalid"],
    )):
        result = generate_nhc_ligand_representations(config)
    dataset = load_autoencoder_dataset(result.path_output, 42)
    assert result.num_molecules == 5 and result.num_selfies == 3
    assert dataset.metadata["names"].tolist() == ["first", "n", "o"]
    assert len(set(dataset.metadata["molecule_ids"])) == 3
    with np.load(result.path_output) as saved:
        assert saved["tokenizer_version"].item() == 2
        assert saved["eos_index"].item() == dataset.tokenizer["eos_index"]


@pytest.mark.parametrize("with_ids", [False, True])
def test_loader_rejects_content_leakage_between_distinct_rows(tmp_path, with_ids):
    selfies, symbols, _, _, tokens, size_s = encoded(["CO", "OC", "N"])
    path = tmp_path / "leaking.npz"
    extra = {"molecule_ids": ["CO", "CO", "N"]} if with_ids else {}
    np.savez(path, token_indices=tokens.numpy(), unique_symbols=symbols,
             vocab_size=len(symbols), max_seq_len=size_s, smiles=["CO", "OC", "N"],
             selfies=selfies, train_indices=[0], valid_indices=[1], test_indices=[2], **extra)
    with pytest.raises(ValueError, match="Molecule leakage"):
        load_autoencoder_dataset(path, 42)


@pytest.mark.parametrize("problem", ["missing_eos", "wrong_version", "padding_before_eos"])
def test_loader_rejects_incompatible_sequence_formats(tmp_path, problem):
    _, symbols, mapping, _, tokens, size_s = encoded(["C", "CO", "N"])
    version = 99 if problem == "wrong_version" else 2
    if problem == "missing_eos":
        tokens[tokens == mapping[EOS_TOKEN]] = len(symbols)
    if problem == "padding_before_eos":
        tokens[0, 0] = len(symbols)
    path = tmp_path / "invalid.npz"
    np.savez(path, token_indices=tokens.numpy(), unique_symbols=symbols, vocab_size=len(symbols),
             max_seq_len=size_s, tokenizer_version=version)
    with pytest.raises(ValueError, match="EOS|tokenizer_version|PAD"):
        load_autoencoder_dataset(path, 42)


def trainer_for(tmp_path, symbols, size_s, epochs=1):
    model = build_autoencoder_model(
        "mlp_encoder_gru_decoder_vae", size_x=size_s * len(symbols), size_output=len(symbols),
        size_s=size_s, size_z=2, layers=[8], hidden_size=8, num_layers=1,
    )
    config = AutoencoderTrainingConfig(
        size_s=size_s, size_v=len(symbols), num_epochs=epochs, lr_enc=.001, lr_dec=.001,
        kld_alpha=1, device="cpu", log_dir=str(tmp_path / "logs"), report_every=1,
        eos_index=symbols.index(EOS_TOKEN), symbols=symbols,
    )
    return AutoencoderTrainer(model, config, batch_adapter=token_index_batch_to_flat_one_hot)


def test_mean_evaluation_repeats_and_preserves_training_rng(tmp_path):
    _, symbols, _, _, tokens, size_s = encoded(["CO", "CC", "N"])
    trainer = trainer_for(tmp_path, symbols, size_s)
    loader = DataLoader(tokens, batch_size=2)
    trainer.model.train()
    state = torch.get_rng_state().clone()
    first = trainer.evaluate_quality(loader)
    metrics = dict(trainer.last_metrics)
    assert trainer.model.training and torch.equal(state, torch.get_rng_state())
    assert trainer.evaluate_quality(loader) == first
    assert trainer.last_metrics == metrics
    assert set(metrics) == {"sequence_accuracy", "molecule_accuracy", "decode_rate", "termination_rate"}
    with patch.object(trainer.model, "decode", wraps=trainer.model.decode) as decode:
        trainer.evaluate_quality(loader, sample=True)
        sampled = decode.call_args_list[0].args[0].clone()
        trainer.evaluate_quality(loader)
        mean = decode.call_args_list[2].args[0]
    assert not torch.equal(mean, sampled)


@pytest.mark.parametrize("qualities, best_epoch", [([0, 0, 0], 1), ([10, 80, 20], 2)])
def test_fit_restores_best_weights_including_zero_score(tmp_path, qualities, best_epoch):
    trainer = trainer_for(tmp_path, ["[C]", EOS_TOKEN], 2, epochs=3)

    def train_epoch(loader, epoch):
        with torch.no_grad():
            for parameter in trainer.model.parameters():
                parameter.fill_(epoch)
        return 0.5

    with patch.object(trainer, "_train_epoch", side_effect=train_epoch), patch.object(
        trainer, "evaluate_quality", side_effect=[score for quality in qualities for score in (0, quality)],
    ):
        result = trainer.fit([], [])
    assert result.best_epoch == best_epoch and result.best_valid_quality == qualities[best_epoch - 1]
    assert all(torch.all(value == best_epoch) for value in result.model.state_dict().values())


def test_decay_uses_predicted_eos_for_all_molecules(tmp_path):
    from analysis.decay import LatentDistance

    _, symbols, mapping, _, _, size_s = encoded(["CCC"])
    model = trainer_for(tmp_path, symbols, size_s).model
    distance = object.__new__(LatentDistance)
    distance.model, distance.size_s, distance.symbols = model, size_s, symbols
    row = torch.tensor([[mapping["[C]"], mapping[EOS_TOKEN], mapping["[C]"], mapping["[C]"]]])
    logits = torch.nn.functional.one_hot(row, len(symbols)).float()
    with patch.object(model, "decode", return_value=logits):
        assert distance.decode_latents(np.zeros((1, 2))) == ["[C]"]


def test_legacy_decoder_remains_available():
    assert decode_tokens([0, 1, 2], {0: "[C]", 1: "[O]"}) == "[C][O]"
