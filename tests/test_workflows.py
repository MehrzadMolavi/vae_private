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
from autoencoder.metrics import compute_elbo, compute_recon_quality
from autoencoder.trainer import AutoencoderTrainer, AutoencoderTrainingConfig
from autoencoder.schedules import KLDWeightSchedule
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
    assert checkpoint["metadata"]["history"]["kld_alpha"] == [1.0]
    assert checkpoint["metadata"]["history"]["train_sequence_total"] == [8]
    assert checkpoint["metadata"]["history"]["valid_sequence_total"] == [2]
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
    assert Path("model.pt").exists() and not Path("latents").exists()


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
    assert bundle.metadata["names"].tolist() == ["c1", "o", "n"]
    assert all(
        len(values) for values in (bundle.indices_train, bundle.indices_valid, bundle.indices_test)
    )


def _small_ligand_library(tmp_path):
    """Write a ligand library with the first fragments of the built-in one."""
    from ligands import load_ligand_library

    library = load_ligand_library()
    sizes = {"wingtip": 2, "right_wingtip": 2, "backbone": 1, "linker": 1}
    fragments = {
        role: {"tag": spec["tag"], **({"mirror": True} if spec["mirror"] else {}),
               "items": [list(i) for i in spec["items"][: sizes[role]]]}
        for role, spec in library["fragments"].items()
    }
    templates = {k: dict(v) for k, v in library["templates"].items()}
    path = tmp_path / "ligands.yaml"
    path.write_text(yaml.safe_dump({"fragments": fragments, "templates": templates}), encoding="utf-8")
    return str(path)


def test_real_nhc_generation(tmp_path):
    config = write_config(
        tmp_path / "data.yaml",
        {
            "paths": {"path_output": "real.npz", "path_xyz_dir": None},
            "runtime": {"num_cores": 1},
            "ligands": {"path": _small_ligand_library(tmp_path), "templates": ["bidentate"]},
        },
    )
    assert main(["data", config]) == 0
    bundle = load_autoencoder_dataset("real.npz", 42)
    # Swapping the two ends produces one chemical duplicate, despite different SELFIES.
    assert len(bundle.data) == 3 and bundle.size_v > 1


def test_postprocess_and_model_listing(tmp_path, capsys):
    np.savez("latent.npz", embeddings=np.arange(12, dtype=float).reshape(-1, 1))
    assert main(["nhc", "postprocess", "--latent-output", "latent.npz", "--run-name", "smoke"]) == 0
    assert Path("analysis/pca/pca_smoke.png").stat().st_size > 1000
    assert Path("analysis/tsne/tsne_smoke.png").stat().st_size > 1000
    assert main(["list-autoencoder-models"]) == 0
    assert "mlp_encoder_gru_decoder_vae" in capsys.readouterr().out


def test_cli_reports_bad_configuration(tmp_path, capsys):
    path = write_config(tmp_path / "bad.yaml", {"training": {"num_epochs": 0}})
    with pytest.raises(SystemExit) as error:
        main(["nhc", "train", "--config", path])
    assert error.value.code == 2
    assert "C2MCI error" in capsys.readouterr().err


@pytest.mark.parametrize(
    "splits, message",
    [
        (([0, 1], [1], [2]), "overlap"),
        (([0, 1], [2], [1]), "overlap"),
        (([0], [1, 2], [2]), "overlap"),
        (([0, 0], [1], [2]), "duplicate"),
        (([0], [1, 1], [2]), "duplicate"),
        (([0], [1], [2, 2]), "duplicate"),
        (([0], [1], [12]), "outside"),
        (([0], [1.5], [2]), "integer"),
        (([0], [[1]], [2]), "one-dimensional"),
    ],
)
def test_invalid_saved_splits_are_rejected(tmp_path, splits, message):
    path = tmp_path / "invalid_splits.npz"
    np.savez(
        path,
        token_indices=np.zeros((12, 2), dtype=np.int16),
        vocab_size=2,
        train_indices=splits[0],
        valid_indices=splits[1],
        test_indices=splits[2],
    )
    with pytest.raises(ValueError, match=message):
        load_autoencoder_dataset(path, 42, split_source="file")


def test_valid_saved_splits_preserve_order_and_allow_unused_rows(tmp_path):
    path = tmp_path / "selected_splits.npz"
    np.savez(
        path,
        token_indices=np.zeros((6, 2), dtype=np.int16),
        vocab_size=2,
        train_indices=[2, 0],
        valid_indices=[3],
        test_indices=[1],
    )
    dataset = load_autoencoder_dataset(path, 42, split_source="file")
    assert dataset.indices_train == [2, 0]
    assert dataset.indices_valid == [3]
    assert dataset.indices_test == [1]


def test_padding_has_no_effect_on_reconstruction_loss_or_gradient():
    targets = torch.tensor([[[1., 0., 0.], [0., 1., 0.], [0., 0., 0.]]])
    logits = torch.tensor([[[2., 0., -1.], [1., 3., 0.], [-100., 100., 0.]]], requires_grad=True)
    mu = torch.tensor([[1., -1.]])
    log_var = torch.zeros_like(mu)
    loss = compute_elbo(targets, logits, mu, log_var, kld_alpha=0.3)
    # Two real targets, with KL = 0.5 for these means and unit variances.
    expected = torch.nn.functional.cross_entropy(logits[0, :2], torch.tensor([0, 1])) + 0.15
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.count_nonzero(logits.grad[0, :2]) > 0
    assert torch.count_nonzero(logits.grad[0, 2]) == 0


def test_padding_does_not_inflate_token_accuracy():
    targets = torch.tensor([[[1., 0.], [0., 1.], [0., 0.], [0., 0.]]])
    logits = torch.tensor([[[10., 0.], [10., 0.], [10., 0.], [10., 0.]]])
    assert compute_recon_quality(targets, logits) == 50.0
    logits[:, 2:] = torch.tensor([0., 10.])
    assert compute_recon_quality(targets, logits) == 50.0


def test_all_padding_has_finite_loss_and_no_reconstruction_gradient():
    targets = torch.zeros(1, 2, 3)
    logits = torch.randn(1, 2, 3, requires_grad=True)
    loss = compute_elbo(targets, logits, torch.ones(1, 2), torch.zeros(1, 2), kld_alpha=0.3)
    torch.testing.assert_close(loss, torch.tensor(0.15))
    loss.backward()
    assert torch.count_nonzero(logits.grad) == 0
    assert compute_recon_quality(targets, logits) == 0.0


def make_trainer(tmp_path, epochs):
    model = build_autoencoder_model(
        "mlp_encoder_gru_decoder_vae",
        size_x=4, size_output=2, size_s=2, size_z=2,
        layers=[4], hidden_size=4, num_layers=1,
    )
    config = AutoencoderTrainingConfig(
        size_s=2, size_v=2, num_epochs=epochs,
        lr_enc=0.001, lr_dec=0.001, kld_alpha=1.0,
        device="cpu", log_dir=str(tmp_path / "logs"),
    )
    return AutoencoderTrainer(model, config)


@pytest.mark.parametrize("epochs, reports", [(1, [1]), (3, [3]), (10, [10]), (11, [10, 11])])
def test_validation_includes_final_epoch(tmp_path, epochs, reports):
    trainer = make_trainer(tmp_path, epochs)
    with (
        patch.object(trainer, "_train_epoch", return_value=0.25),
        patch.object(trainer, "evaluate_quality", return_value=75.0) as evaluate,
    ):
        result = trainer.fit([], [])
    assert result.history["report_epoch"] == reports
    assert result.history["valid_quality"] == [75.0] * len(reports)
    assert evaluate.call_count == 2 * len(reports)


def test_validation_accuracy_weights_real_tokens_across_batches(tmp_path):
    from types import SimpleNamespace

    trainer = make_trainer(tmp_path, epochs=1)
    first = torch.tensor([[[1., 0.], [0., 1.]], [[0., 1.], [1., 0.]]])
    last = torch.tensor([[[0., 1.], [0., 0.]]])
    batches = [
        (first, SimpleNamespace(logits=first * 10)),
        (last, SimpleNamespace(logits=torch.tensor([[[10., 0.], [10., 0.]]]))),
    ]
    with patch.object(trainer, "_run_model_on_batch", side_effect=batches):
        # Four correct tokens in the first batch, one incorrect token in the last.
        assert trainer.evaluate_quality([None, None]) == 80.0


def test_custom_metric_can_evaluate_non_sequence_targets(tmp_path):
    from types import SimpleNamespace

    trainer = make_trainer(tmp_path, epochs=1)
    trainer.metric_fn = lambda target, logits: 12.5
    batch = (torch.ones(2, 3), SimpleNamespace(logits=torch.ones(2, 3)))
    with patch.object(trainer, "_run_model_on_batch", return_value=batch):
        assert trainer.evaluate_quality([None]) == 12.5


@pytest.mark.parametrize(
    "target, warmup, cycle, expected",
    [
        (0.6, 0, None, [0.6] * 7),
        (0.6, 1, None, [0.6] * 7),
        (0.6, 3, None, [0.0, 0.3, 0.6, 0.6, 0.6, 0.6, 0.6]),
        (0.9, 10, None, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
        (0.6, 3, 5, [0.0, 0.3, 0.6, 0.6, 0.6, 0.0, 0.3]),
        (0.6, 3, 3, [0.0, 0.3, 0.6, 0.0, 0.3, 0.6, 0.0]),
        (0.6, 1, 1, [0.6] * 7),
        (0.0, 3, 5, [0.0] * 7),
    ],
)
def test_kl_schedule_boundaries(target, warmup, cycle, expected):
    schedule = KLDWeightSchedule(target, warmup, cycle)
    assert [schedule(epoch) for epoch in range(1, 8)] == pytest.approx(expected)


@pytest.mark.parametrize(
    "values",
    [
        {"kld_warmup_epochs": -1},
        {"kld_warmup_epochs": True},
        {"kld_warmup_epochs": 2.5},
        {"kld_cycle_epochs": 5},  # A cycle requires enabled warmup.
        {"kld_warmup_epochs": 5, "kld_cycle_epochs": 4},
        {"kld_warmup_epochs": 3, "kld_cycle_epochs": 0},
        {"kld_warmup_epochs": 3, "kld_cycle_epochs": False},
        {"kld_warmup_epochs": 3, "kld_cycle_epochs": 3.5},
    ],
)
def test_invalid_kl_schedule_configuration_is_rejected(tmp_path, values):
    with pytest.raises(ValueError, match="kld_"):
        load_config(write_config(tmp_path / "invalid.yaml", {"training": values}))
    trainer = make_trainer(tmp_path, epochs=1)
    for key, value in values.items():
        setattr(trainer.config, key, value)
    with pytest.raises(ValueError, match="kld_"):
        AutoencoderTrainer(trainer.model, trainer.config)


@pytest.mark.parametrize("cycle", [None, 3, 5])
def test_kl_warmup_reaches_loss_logs_and_checkpoint(tmp_path, cycle):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    path = Path(training_config(tmp_path))
    values = yaml.safe_load(path.read_text())
    values["training"].update(
        num_epochs=7, kld_alpha="0.6", kld_warmup_epochs=3, kld_cycle_epochs=cycle
    )
    write_config(path, values)
    settings = load_config(path)
    expected = [KLDWeightSchedule(0.6, 3, cycle)(epoch) for epoch in range(1, 8)]
    assert settings.training.kld_warmup_epochs == 3
    assert settings.training.kld_cycle_epochs == cycle
    assert "_warmup3" in settings.run_name
    if cycle is not None:
        assert f"_cycle{cycle}" in settings.run_name

    with patch("autoencoder.trainer.compute_elbo", wraps=compute_elbo) as loss:
        assert main(["nhc", "train", "--config", str(path), "--no-latent-export"]) == 0
    # The fixture has eight training rows and batch_size=4: two calls per epoch.
    weights = [call.kwargs["kld_alpha"] for call in loss.call_args_list]
    assert weights == pytest.approx([weight for weight in expected for _ in range(2)])

    checkpoint = torch.load("model.pt", map_location="cpu", weights_only=True)
    history = checkpoint["metadata"]["history"]
    assert history["kld_alpha"] == pytest.approx(expected)
    assert np.isfinite(history["loss"]).all()
    for key in ("experiment", "training"):
        saved = checkpoint["configs"][key]
        saved_training = saved["training"] if key == "experiment" else saved
        assert saved_training["kld_alpha"] == 0.6
        assert saved_training["kld_warmup_epochs"] == 3
        # The checkpoint serializer omits None-valued optional fields.
        assert saved_training.get("kld_cycle_epochs") == cycle

    events = EventAccumulator(settings.tensorboard_log_dir).Reload()
    logged = events.Scalars("KL/alpha")
    assert [event.step for event in logged] == list(range(1, 8))
    assert [event.value for event in logged] == pytest.approx(expected)
    weighted = events.Scalars("KL/weighted")
    assert [event.step for event in weighted] == list(range(1, 8))
    assert [event.value for event in weighted] == pytest.approx(history["weighted_kl_loss"])
    np.testing.assert_allclose(history["weighted_kl_loss"], np.asarray(expected) * history["kl_loss"])
    np.testing.assert_allclose(
        history["loss"], np.asarray(history["reconstruction_loss"]) + history["weighted_kl_loss"],
    )


def test_custom_loss_receives_warmup_weight_without_changing_target(tmp_path):
    trainer = make_trainer(tmp_path, epochs=4)
    trainer.config.kld_warmup_epochs = 3
    trainer.config.kld_cycle_epochs = 3
    received = []

    def custom_loss(target, output, config):
        received.append(config.kld_alpha)
        return trainer._default_vae_loss(target, output, config)

    trainer = AutoencoderTrainer(trainer.model, trainer.config, loss_fn=custom_loss)
    target = torch.tensor([[[1., 0.], [0., 1.]]])
    batches = [(target.flatten(1), target, None)]
    result = trainer.fit(batches, batches)
    assert received == pytest.approx([0.0, 0.5, 1.0, 0.0])
    assert result.history["kld_alpha"] == pytest.approx(received)
    assert trainer.config.kld_alpha == 1.0


def test_ligand_templates_build_expected_names(tmp_path):
    from datasets.db_nhc.data import generate_nhc_smiles
    from ligands import load_ligand_library

    library = load_ligand_library(_small_ligand_library(tmp_path))
    smiles, names = generate_nhc_smiles(None, 1, library, ["WW", "BLB"])
    assert len(smiles) == len(names) == 4 + 1
    assert names[0] == "WW_W0_isopropyl_RW0_isopropyl"
    assert names[-1].startswith("BLB_B0_") and "_L0_" in names[-1]
    _, bi_names = generate_nhc_smiles(None, 1, library, ["bidentate"])
    assert bi_names[0].startswith("bi_Bsym_W0_") and "_RW0_" in bi_names[0]
    with pytest.raises(ValueError, match="Unknown ligand template"):
        generate_nhc_smiles(None, 1, library, ["missing"])


def test_ligand_library_validation(tmp_path):
    from ligands import load_ligand_library

    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({
        "fragments": {"wingtip": {"tag": "W", "items": [["C", "x"]]}},
        "templates": {"t": {"slots": ["wingtip", "missing"]}},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="slots"):
        load_ligand_library(bad)
