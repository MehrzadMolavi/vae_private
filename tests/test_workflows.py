"""Checks for the simplified new implementation's configuration and workflows."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml

from cli import main
from config import load_config, load_data_config
from autoencoder.models import build_autoencoder_model
from preprocessing import load_autoencoder_dataset

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def isolated_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    torch.set_num_threads(1)


def write_config(path, values):
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    return str(path)


def make_data(path):
    tokens = np.random.default_rng(4).integers(0, 3, size=(12, 3), dtype=np.int16)
    np.savez_compressed(
        path,
        token_indices=tokens,
        unique_symbols=["[C]", "[N]", "[O]"],
        vocab_size=3,
        max_seq_len=3,
        train_indices=list(range(8)),
        valid_indices=[8, 9],
        test_indices=[10, 11],
        names=[f"mol{i}" for i in range(12)],
    )
    return path


def training_config(tmp_path):
    source = make_data(tmp_path / "input.npz")
    return write_config(
        tmp_path / "train.yaml",
        {
            "data": {"path": str(source)},
            "paths": {"path_model_save": "model.pt"},
            "runtime": {"seed": 7, "device": "cpu"},
            "autoencoder": {"params": {"size_z": 2, "layers": [8], "hidden_size": 8}},
            "training": {"num_epochs": 1, "batch_size": 4},
        },
    )


def test_supplied_yaml_and_flat_settings():
    settings = load_config(ROOT / "configs/autoencoder.yaml")
    generation = load_data_config(ROOT / "configs/data.yaml")
    assert settings.seed == 42 and settings.device == "auto"
    assert settings.data.train_ratio == 0.8
    assert settings.data.batch_adapter == "token_index_batch_to_flat_one_hot"
    assert settings.data.path == generation.path_output
    assert generation.num_cores == 16
    assert settings.autoencoder.params["size_z"] == 16


def test_config_changes_are_read_immediately(tmp_path):
    path = tmp_path / "train.yaml"
    write_config(path, {"training": {"num_epochs": 1}})
    assert load_config(path).training.num_epochs == 1
    write_config(path, {"training": {"num_epochs": 5, "lr_enc": "1e-3"}})
    settings = load_config(path)
    assert settings.training.num_epochs == 5 and settings.training.lr_enc == 0.001


@pytest.mark.parametrize(
    "invalid",
    [
        {"training": {"num_epochs": 0}},
        {"training": {"batch_size": True}},
        {"training": {"lr_enc": "nan"}},
        {"training": {"kld_alpha": -1}},
        {"data": {"split": {"train_ratio": 0.95, "valid_ratio": 0.1}}},
        {"data": {"batch_adapter": "misplaced"}},
        {"training": {"typo": 1}},
        {"runtime": {"seed": 2**32}},
        {"model": {"latent_dim": 2}},
    ],
)
def test_invalid_or_other_schema_is_rejected(tmp_path, invalid):
    with pytest.raises(ValueError):
        load_config(write_config(tmp_path / "invalid.yaml", invalid))


def test_train_export_and_reload(tmp_path):
    config = training_config(tmp_path)
    assert main(["nhc", "train", "--config", config, "--latent-output", "latent.npz"]) == 0
    checkpoint = torch.load("model.pt", map_location="cpu", weights_only=True)
    saved = checkpoint["model"]
    model = build_autoencoder_model(saved["architecture"], **saved["config"])
    model.load_state_dict(saved["state_dict"])
    assert checkpoint["configs"]["experiment"]["seed"] == 7
    assert "runtime" not in checkpoint["configs"]["experiment"]
    assert saved["config"]["size_z"] == 2
    with np.load("latent.npz") as latent:
        assert latent["embeddings"].shape == (12, 2)
        assert latent["names"].tolist() == [f"mol{i}" for i in range(12)]


def test_data_override_and_no_latent_export(tmp_path):
    config = training_config(tmp_path)
    values = yaml.safe_load(Path(config).read_text())
    values["data"]["path"] = "missing.npz"
    write_config(Path(config), values)
    assert (
        main(["nhc", "train", "--config", config, "--data", "input.npz", "--no-latent-export"]) == 0
    )
    assert Path("model.pt").exists() and not Path("practice/latent").exists()


def test_filtered_molecule_names_stay_aligned(tmp_path):
    config = write_config(
        tmp_path / "data.yaml",
        {
            "paths": {"path_output": "data.npz", "path_xyz_dir": None},
            "runtime": {"num_cores": 1},
        },
    )
    with (
        patch(
            "datasets.db_nhc.data.generate_nhc_smiles",
            return_value=(["C", "bad", "O", "C", "N"], ["c1", "bad", "o", "c2", "n"]),
        ),
        patch(
            "datasets.db_nhc.data.smiles_to_selfies_list",
            return_value=(["C", "O", "C", "N"], ["[C]", "[O]", "[C]", "[N]"]),
        ),
    ):
        assert main(["nhc", "representations", "--config", config]) == 0
    bundle = load_autoencoder_dataset("data.npz", 42)
    assert bundle.metadata["names"].tolist() == ["c1", "o", "c2", "n"]
    assert all(
        len(values) for values in (bundle.indices_train, bundle.indices_valid, bundle.indices_test)
    )


def test_real_nhc_generation(tmp_path):
    from datasets.db_nhc import data

    config = write_config(
        tmp_path / "data.yaml",
        {
            "paths": {"path_output": "real.npz", "path_xyz_dir": None},
            "runtime": {"num_cores": 1},
        },
    )
    with (
        patch.object(data, "wingtips", data.wingtips[:2]),
        patch.object(data, "right_wingtips", data.right_wingtips[:2]),
        patch.object(data, "backbones", data.backbones[:1]),
        patch.object(data, "linkers", data.linkers[:1]),
    ):
        assert main(["nhc", "generate-representations", "--config", config]) == 0
    bundle = load_autoencoder_dataset("real.npz", 42)
    assert len(bundle.data) == 4 and bundle.size_v > 1


def test_postprocess_and_model_listing(tmp_path, capsys):
    np.savez("latent.npz", embeddings=np.arange(12, dtype=float).reshape(-1, 1))
    assert main(["nhc", "postprocess", "--latent-output", "latent.npz", "--run-name", "smoke"]) == 0
    assert Path("practice/pca/pca_smoke.png").stat().st_size > 1000
    assert Path("practice/tsne/tsne_smoke.png").stat().st_size > 1000
    assert main(["list-autoencoder-models"]) == 0
    assert "mlp_encoder_gru_decoder_vae" in capsys.readouterr().out


def test_cli_reports_bad_configuration(tmp_path, capsys):
    path = write_config(tmp_path / "bad.yaml", {"training": {"num_epochs": 0}})
    with pytest.raises(SystemExit) as error:
        main(["nhc", "train", "--config", path])
    assert error.value.code == 2
    assert "C2MCI error" in capsys.readouterr().err
