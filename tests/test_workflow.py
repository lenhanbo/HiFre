import json
from pathlib import Path

from lib.alphabet import Alphabets
from lib.utils import yaml2config
from networks.model import training_time_limit_reached


ROOT = Path(__file__).parents[1]


def test_spisgan_configuration_dimensions():
    cfg = yaml2config(ROOT / "configs" / "config.yaml")
    assert len(Alphabets["spisgan_iam"]) == 81
    assert cfg.GenModel.n_class == cfg.DiscModel.n_class == cfg.OcrModel.n_class == 81
    assert cfg.WidModel.n_writer == 339
    assert cfg.EncModel.style_dim == 32
    assert cfg.GenModel.style_dim == 128
    assert cfg.training.max_hours >= 0
    assert "cutoff" not in cfg.frequency
    assert "precompute_train" not in cfg.frequency
    assert cfg.frequency.encoder_variant == "single_gate_band_fusion_v5"
    assert cfg.frequency.band_encoders.low_kernel_sizes == [3, 5]
    assert cfg.frequency.band_encoders.high_directional_lengths == [3, 5, 7]
    assert cfg.frequency.band_encoders.fusion_heads == 4
    assert cfg.supcon.enabled is False
    assert cfg.supcon.weight == 0.1
    assert cfg.training.batch_size == 2 * cfg.supcon.writers_per_batch


def test_training_hour_limit_is_optional_and_uses_elapsed_wall_time():
    assert not training_time_limit_reached(100.0, 0.0, now=100000.0)
    assert not training_time_limit_reached(100.0, 2.0, now=7299.9)
    assert training_time_limit_reached(100.0, 2.0, now=7300.0)


def test_kaggle_notebook_exposes_runtime_controls_and_learned_splitter():
    notebook = json.loads(
        (ROOT / "kaggle" / "higan_frequency.ipynb").read_text(encoding="utf-8"))
    source = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"])
    for name in ("MAX_HOURS", "PREVIEW_EVERY_STEPS", "PREVIEW_ITEMS",
                 "SUPCON_ENABLED",
                 "LearnedFrequencyBandSplitter"):
        assert name in source
    assert "CUTOFF" not in source
    assert "PRECOMPUTE_FREQUENCY" not in source
    assert "'restore', '--', 'configs/config.yaml'" in source
    assert "subprocess.run(['git', 'clone'" in source
    assert "|| git clone" not in source


def test_training_has_no_validation_best_or_test_dataset_path():
    source = (ROOT / "networks" / "model.py").read_text(encoding="utf-8")
    assert 'SpiSGANHDF5Dataset(self.dataset_root, "train")' in source
    assert 'SpiSGANHDF5Dataset(self.dataset_root, "test")' not in source
    assert 'save("best"' not in source
    assert "validate(" not in source
    assert "FID" not in source and "KID" not in source


def test_final_test_is_last_checkpoint_only_and_after_train():
    training = (ROOT / "train.py").read_text(encoding="utf-8")
    evaluation = (ROOT / "evaluate.py").read_text(encoding="utf-8")
    assert training.index("model.train") < training.index("from evaluate import evaluate")
    assert 'checkpoint_path.name != "last.pth"' in evaluation
    assert 'SpiSGANHDF5Dataset(dataset_root, "test")' in evaluation


def test_style_reconstruction_disabled_removes_info_term_and_logs_zero():
    source = (ROOT / "networks" / "model.py").read_text(encoding="utf-8")
    assert "if self.style_reconstruction:" in source
    assert "info_loss = adv_loss.new_zeros(())" in source
    assert "gp_info = adv_loss.new_zeros(())" in source
    assert "generator_loss = generator_loss + gp_info * info_loss" in source


def test_supcon_is_opt_in_and_checkpointed():
    source = (ROOT / "networks" / "model.py").read_text(encoding="utf-8")
    assert "if self.supcon_enabled:" in source
    assert 'self.print("SupCon disabled; using the baseline shuffled DataLoader")' in source
    assert '"supcon": {' in source
    assert "effective_supcon_weight * supcon_loss" in source
