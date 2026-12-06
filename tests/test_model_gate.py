import json

import pytest

from src.model.train import check_accuracy_gate, save_metrics, ModelGateError


@pytest.fixture
def metrics_file(tmp_path):
    path = tmp_path / "model_metrics.json"
    save_metrics(0.665, 0.645, 13000, path)
    return path


@pytest.mark.parametrize("accuracy", [0.62, 0.66, 0.70])
def test_first_model_within_bounds_accepted(accuracy, tmp_path):
    check_accuracy_gate(accuracy, tmp_path / "none.json")


@pytest.mark.parametrize("accuracy, reason", [
    (0.55, "below floor"),
    (0.81, "data leakage"),
])
def test_out_of_bounds_rejected(accuracy, reason, tmp_path):
    with pytest.raises(ModelGateError, match=reason):
        check_accuracy_gate(accuracy, tmp_path / "none.json")


def test_small_dip_accepted(metrics_file):
    check_accuracy_gate(0.650, metrics_file)   # 1.5 points down, within the 2-point tolerance


def test_large_drop_rejected(metrics_file):
    with pytest.raises(ModelGateError, match="dropped more than"):
        check_accuracy_gate(0.640, metrics_file)


def test_metrics_file_contents(metrics_file):
    saved = json.loads(metrics_file.read_text())
    assert saved["val_accuracy"] == 0.665
    assert saved["cv_accuracy"] == 0.645
    assert saved["training_rows"] == 13000
    assert "trained_at" in saved
