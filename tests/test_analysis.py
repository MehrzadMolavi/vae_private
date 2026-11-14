"""Analysis artifacts, model pairing, numeric results, and CLI integration."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml

from analysis.data import LatentDataset
from analysis.decay import LatentDistance
from autoencoder.inference import load_autoencoder_checkpoint, model_fingerprint
from autoencoder.models import build_autoencoder_model
from autoencoder.pipeline import encode_latent_statistics, save_autoencoder_checkpoint, save_latent_outputs
from cli import main
from preprocessing import get_batch_adapter, load_autoencoder_dataset


@pytest.fixture(autouse=True)
def isolated_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    torch.set_num_threads(1)


def small_model(size_s=1):
    return build_autoencoder_model(
        "mlp_encoder_gru_decoder_vae", size_x=size_s * 2, size_output=2,
        size_s=size_s, size_z=2, layers=[4], num_layers=1, hidden_size=4,
    )


@pytest.fixture
def constant_case():
    model = small_model()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.decoder.decode_FC.bias[0] = 10
    tokenizer = {"unique_symbols": ["[C]", "[O]"], "symbol_to_index": {"[C]": 0, "[O]": 1}, "size_s": 1, "size_v": 2}
    fingerprint = save_autoencoder_checkpoint(model, "model.pt", tokenizer=tokenizer)
    embeddings = np.asarray([[0., 0.], [1., 0.], [0., 1.]], dtype=np.float32)
    save_latent_outputs(
        "latent.npz", embeddings,
        metadata={"smiles": np.asarray(["C", "O", "C"]), "selfies": np.asarray(["[C]", "[O]", "[C]"]), "names": np.asarray(["c1", "o", "c2"])},
        statistics={"mu": embeddings, "log_var": np.zeros_like(embeddings)},
        split_indices={"train": [0], "valid": [1], "test": [2]},
        tokenizer=tokenizer, fingerprint=fingerprint, path_checkpoint="model.pt",
    )
    return model, tokenizer, LatentDataset.load("latent.npz")


@pytest.fixture
def trained_case():
    sf = pytest.importorskip("selfies")
    from datasets.db_nhc.tokenizer import build_vocabulary, encode_selfies_to_indices

    smiles = ["C", "O", "N", "CC", "CO", "CN", "OC", "NC", "CCC", "CCO", "CNC", "NCO"]
    selfies = [sf.encoder(value) for value in smiles]
    symbols, mapping, _ = build_vocabulary(selfies)
    tokens, size_s = encode_selfies_to_indices(selfies, mapping)
    np.savez_compressed(
        "data.npz", token_indices=tokens.numpy(), unique_symbols=np.asarray(symbols),
        vocab_size=len(symbols), max_seq_len=size_s,
        train_indices=np.arange(8), valid_indices=[8, 9], test_indices=[10, 11],
        smiles=smiles, selfies=selfies, names=[f"m{i}" for i in range(12)],
    )
    config = {
        "data": {"path": "data.npz"}, "paths": {"path_model_save": "trained.pt", "path_latent_output": "trained_latent.npz"},
        "runtime": {"device": "cpu", "seed": 7},
        "autoencoder": {"params": {"size_z": 2, "layers": [8], "hidden_size": 8}},
        "training": {"num_epochs": 1, "batch_size": 4},
    }
    Path("train.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    assert main(["nhc", "train", "--config", "train.yaml"]) == 0
    return tokens


def test_training_exports_matching_statistics_and_row_metadata(trained_case):
    model, checkpoint = load_autoencoder_checkpoint("trained.pt")
    data = LatentDataset.load("trained_latent.npz")
    assert data.model_fingerprint == checkpoint["model"]["fingerprint"] == model_fingerprint(model)
    assert data.log_var.shape == data.mu.shape == data.embeddings.shape == (12, 2)
    np.testing.assert_array_equal(data.mu, data.embeddings)
    assert data.metadata["names"].tolist() == [f"m{i}" for i in range(12)]
    assert data.metadata["split"].tolist() == ["train"] * 8 + ["valid"] * 2 + ["test"] * 2
    np.testing.assert_array_equal(data.row_indices, np.arange(12))
    assert checkpoint["metadata"]["history"]["report_epoch"] == [1]
    assert len(data.metadata["smiles"]) == len(data.metadata["selfies"]) == 12


def test_latent_inference_preserves_rng_mode_and_encoder_values(trained_case):
    model, _ = load_autoencoder_checkpoint("trained.pt")
    dataset = load_autoencoder_dataset("data.npz", 7)
    model.train()
    state = torch.get_rng_state().clone()
    values = encode_latent_statistics(
        model, dataset.data, dataset.size_v, "cpu", 5,
        batch_adapter=get_batch_adapter("token_index_batch_to_flat_one_hot"),
    )
    assert model.training
    assert torch.equal(state, torch.get_rng_state())
    with torch.no_grad():
        one_hot = torch.nn.functional.one_hot(dataset.data, dataset.size_v + 1)[..., :dataset.size_v].float()
        encoded = model.encode(one_hot.flatten(start_dim=1))
    np.testing.assert_allclose(values["mu"], encoded.embedding.numpy(), atol=1e-7)
    np.testing.assert_allclose(values["log_var"], encoded.aux["log_var"].numpy(), atol=1e-7)


def test_export_upgrades_existing_checkpoint_without_retraining(trained_case):
    checkpoint = torch.load("trained.pt", map_location="cpu", weights_only=True)
    del checkpoint["model"]["fingerprint"]
    torch.save(checkpoint, "legacy.pt")
    with patch("autoencoder.trainer.AutoencoderTrainer.fit", side_effect=AssertionError("must not train")):
        assert main(["analysis", "export", "--model", "legacy.pt", "--data", "data.npz", "--out", "upgraded.npz"]) == 0
    upgraded = LatentDataset.load("upgraded.npz")
    original = LatentDataset.load("trained_latent.npz")
    np.testing.assert_array_equal(upgraded.embeddings, original.embeddings)
    np.testing.assert_array_equal(upgraded.log_var, original.log_var)
    assert upgraded.metadata["smiles"].tolist() == original.metadata["smiles"].tolist()
    assert upgraded.model_fingerprint == original.model_fingerprint


def test_export_rejects_mismatched_vocabulary(trained_case):
    with np.load("data.npz") as source:
        changed = {key: source[key] for key in source.files}
    changed["unique_symbols"] = changed["unique_symbols"][::-1]
    np.savez("wrong_data.npz", **changed)
    with pytest.raises(SystemExit) as error:
        main(["analysis", "export", "--model", "trained.pt", "--data", "wrong_data.npz", "--out", "wrong.npz"])
    assert error.value.code == 2
    assert not Path("wrong.npz").exists()


def test_sampling_keeps_rows_and_metadata_aligned(trained_case):
    data = LatentDataset.load("trained_latent.npz")
    selected = data.select(n_sample=4, seed=13, split="train")
    again = data.select(n_sample=4, seed=13, split="train")
    np.testing.assert_array_equal(selected.row_indices, again.row_indices)
    np.testing.assert_array_equal(selected.embeddings, data.embeddings[selected.row_indices])
    np.testing.assert_array_equal(selected.log_var, data.log_var[selected.row_indices])
    assert selected.metadata["names"].tolist() == [f"m{i}" for i in selected.row_indices]
    assert set(selected.metadata["split"]) == {"train"}


@pytest.mark.parametrize("method, extra", [
    ("pca", ["--color-by", "split"]),
    ("tsne", ["--perplexity", "50", "--color-by", "log-variance"]),
    ("umap", ["--n-neighbors", "3", "--min-dist", "0.2"]),
])
def test_projection_cli_saves_figures_coordinates_and_row_ids(trained_case, method, extra):
    if method == "umap":
        pytest.importorskip("umap")
    args = ["analysis", method, "--latent", "trained_latent.npz", "--out", f"plots/{method}.png", "--n-sample", "8", "--seed", "9"]
    assert main(args + extra) == 0
    assert Path(f"plots/{method}.png").stat().st_size > 1000
    with np.load(f"plots/{method}.npz", allow_pickle=False) as result:
        assert result["coordinates"].shape == (8, 2)
        assert np.isfinite(result["coordinates"]).all()
        assert result["names"].tolist() == [f"m{i}" for i in result["row_indices"]]
        if method == "tsne":
            assert result["perplexity"].item() == 7


def test_old_embedding_only_npz_still_supports_geometry():
    np.savez("older.npz", embeddings=np.arange(8, dtype=float).reshape(-1, 1))
    assert main(["analysis", "pca", "--latent", "older.npz", "--out", "pca.png"]) == 0
    with np.load("pca.npz") as result:
        assert result["coordinates"].shape == (8, 2)
        np.testing.assert_array_equal(result["coordinates"][:, 1], 0)
    assert main(["analysis", "t-sne", "--latent", "older.npz", "--out", "tsne.png"]) == 0


@pytest.mark.parametrize("similarity", ["selfies-jaccard", "morgan"])
def test_decay_matches_known_constant_decoder(similarity, constant_case):
    pytest.importorskip("selfies")
    if similarity == "morgan":
        pytest.importorskip("rdkit")
    model, tokenizer, data = constant_case
    result = LatentDistance(data, model, tokenizer).compute(n_pairs=6, n_steps=4, seed=3, similarity=similarity, batch_size=2)
    # The decoder always emits C. Its similarity to original O is zero, and to C is one.
    expected = (result.pair_row_indices[:, 0] != 1).astype(float)
    np.testing.assert_array_equal(result.similarities, np.repeat(expected[:, None], 4, axis=1))
    np.testing.assert_allclose(result.mean_similarity, expected.mean())
    np.testing.assert_array_equal(result.valid_counts, [6] * 4)
    np.testing.assert_array_equal(result.latent_distances[:, 0], 0)
    assert np.all(result.pair_row_indices[:, 0] != result.pair_row_indices[:, 1])
    assert main(["analysis", "decay", "--latent", "latent.npz", "--model", "model.pt", "--out", f"{similarity}.png", "--n-pairs", "6", "--n-steps", "4", "--seed", "3", "--similarity", similarity]) == 0
    with np.load(f"{similarity}.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["similarities"], result.similarities)
        assert saved["decoded_selfies"].shape == (6, 4)


def test_decay_rejects_wrong_checkpoint(constant_case, capsys):
    _, tokenizer, _ = constant_case
    save_autoencoder_checkpoint(small_model(), "other.pt", tokenizer=tokenizer)
    with pytest.raises(SystemExit) as error:
        main(["analysis", "decay", "--latent", "latent.npz", "--model", "other.pt"])
    assert error.value.code == 2
    assert "fingerprints do not match" in capsys.readouterr().err


def test_decay_rejects_reordered_tokenizer_even_with_matching_weights(constant_case):
    model, tokenizer, data = constant_case
    altered = dict(tokenizer, unique_symbols=["[O]", "[C]"], symbol_to_index={"[O]": 0, "[C]": 1})
    with pytest.raises(ValueError, match="vocabulary or sequence length"):
        LatentDistance(data, model, altered)


def test_checkpoint_fingerprint_is_independent_of_path_and_checks_weights(constant_case):
    model, tokenizer, _ = constant_case
    save_autoencoder_checkpoint(model, "copy.pt", tokenizer=tokenizer)
    restored, checkpoint = load_autoencoder_checkpoint("copy.pt")
    assert model_fingerprint(restored) == model_fingerprint(model)
    state = checkpoint["model"]["state_dict"]
    name = next(iter(state))
    state[name] = state[name] + 1
    torch.save(checkpoint, "tampered.pt")
    with pytest.raises(ValueError, match="fingerprint does not match"):
        load_autoencoder_checkpoint("tampered.pt")


def test_invalid_decodes_are_counted_instead_of_becoming_zero(constant_case):
    model, tokenizer, data = constant_case
    analysis = LatentDistance(data, model, tokenizer)
    with patch.object(analysis, "decode_latents", return_value=["[C]", "", "[C]", ""]):
        result = analysis.compute(n_pairs=2, n_steps=2, seed=1)
    np.testing.assert_array_equal(result.valid_counts, [2, 0])
    assert np.isnan(result.mean_similarity[1])
    assert np.isnan(result.similarities[:, 1]).all()


def test_decay_requires_provenance_and_molecules(constant_case):
    model, tokenizer, data = constant_case
    np.savez("older.npz", embeddings=data.embeddings)
    with pytest.raises(ValueError, match="fingerprint"):
        LatentDistance(LatentDataset.load("older.npz"), model, tokenizer)
    np.savez("no_molecules.npz", embeddings=data.embeddings, model_fingerprint=np.asarray(data.model_fingerprint))
    with pytest.raises(ValueError, match="SELFIES or SMILES"):
        LatentDistance(LatentDataset.load("no_molecules.npz"), model, tokenizer).compute()


def test_analysis_cannot_overwrite_its_latent_input(constant_case):
    with pytest.raises(SystemExit) as error:
        main(["analysis", "pca", "--latent", "latent.npz", "--out", "latent.png"])
    assert error.value.code == 2
    assert LatentDataset.load("latent.npz").embeddings.shape == (3, 2)


def test_training_latent_output_cannot_overwrite_representations(trained_case):
    original = Path("data.npz").read_bytes()
    with patch("autoencoder.trainer.AutoencoderTrainer.fit", side_effect=AssertionError("must reject before training")):
        with pytest.raises(SystemExit) as error:
            main(["nhc", "train", "--config", "train.yaml", "--latent-output", "data.npz"])
    assert error.value.code == 2
    assert Path("data.npz").read_bytes() == original


@pytest.mark.parametrize("extra", [
    {"log_var": np.zeros((3, 3))},
    {"names": np.asarray(["only one"])},
    {"row_indices": np.asarray([0, 0, 2])},
    {"mu": np.full((3, 2), np.nan)},
])
def test_bad_latent_metadata_is_rejected(extra):
    np.savez("invalid.npz", embeddings=np.zeros((3, 2)), **extra)
    with pytest.raises(ValueError):
        LatentDataset.load("invalid.npz")


def test_save_rejects_misaligned_molecule_metadata():
    with pytest.raises(ValueError, match="one value per latent row"):
        save_latent_outputs("bad.npz", np.zeros((3, 2)), metadata={"smiles": np.asarray(["C"])})
    assert not Path("bad.npz").exists()
