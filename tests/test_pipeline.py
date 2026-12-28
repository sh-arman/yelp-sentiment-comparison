import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from yelp_sentiment import confusion_analysis as ca
from yelp_sentiment.data import TEST_FILE, TRAIN_FILE, make_splits, stratified_indices
from yelp_sentiment.metrics import paired_bootstrap, summarize
from yelp_sentiment.models import ReviewCNN, ReviewLSTM, ReviewMLP
from yelp_sentiment.reconstruct import Reconstruction
from yelp_sentiment.run import run

ROOT = Path(__file__).resolve().parents[1]


def test_validation_reviews_do_not_depend_on_the_task(data_dir):
    (_, val5, _), (_, val3, _) = make_splits(data_dir, "5class"), make_splits(data_dir, "3class")
    assert (val5.text == val3.text).all()
    assert (np.bincount(val5.labels) == 20).all()
    assert (np.bincount(val3.labels) == [40, 20, 40]).all()


def test_stratified_indices_keeps_shares():
    picked = stratified_indices(np.repeat([0, 1, 2], [80, 40, 80]), 50, seed=1)
    assert len(set(picked)) == 50
    assert (np.bincount(np.repeat([0, 1, 2], [80, 40, 80])[picked]) == [20, 10, 20]).all()


def test_sparse_first_layer_equals_dense_product():
    model = ReviewMLP(50, 3, hidden=(8,)).eval()
    x = torch.zeros(2, 50)
    x[0, [1, 7]], x[1, 3] = torch.tensor([0.5, 2.0]), 1.5
    out = model(torch.tensor([1, 7, 3]), torch.tensor([0, 2]), torch.tensor([0.5, 2.0, 1.5]))
    assert torch.allclose(out, model.head(x @ model.input_layer.weight + model.input_bias), atol=1e-6)


@pytest.mark.parametrize("network", [ReviewCNN, ReviewLSTM])
def test_padding_does_not_change_predictions(network):
    model = network(100, 3).eval()
    ids, lengths = torch.randint(2, 100, (1, 12)), torch.tensor([12])
    padded = torch.cat([ids, torch.zeros(1, 30, dtype=torch.long)], 1)
    longer = torch.randint(2, 100, (1, 42))
    batch = model(torch.cat([padded, longer]), torch.tensor([12, 42]))
    assert torch.allclose(model(ids, lengths)[0], batch[0], atol=1e-5)


# None runs the grid search too; a fixed setting keeps the slow networks quick to test.
CONFIGS = {"logreg": None, "mlp": None, "distilbert": None,
           "cnn": {"lr": 1e-3, "dropout": 0.3, "kernels": (3, 4, 5), "weight_decay": 1e-5, "class_weights": True},
           "lstm": {"lr": 1e-3, "dropout": 0.2, "weight_decay": 1e-5, "class_weights": True}}


@pytest.mark.parametrize("model", CONFIGS)
def test_every_model_runs_end_to_end(model, data_dir, tiny_transformer, tmp_path):
    result = run(model, "3class", data_dir, tmp_path, transformer_name=tiny_transformer, config=CONFIGS[model])
    saved = np.load(tmp_path / f"{model}_3class.npz")
    assert summarize(saved["test_label"], saved["test_prob"]) == result["test"]
    assert json.loads((tmp_path / f"{model}_3class.json").read_text())["test"] == result["test"]
    if model in ("logreg", "mlp"):
        assert result["test"]["macro_f1"] > 0.45


def test_merging_and_reweighting():
    cm = np.arange(25).reshape(5, 5)
    merged = ca.merge_stars(cm)
    assert merged.sum() == cm.sum() and merged[0, 0] == cm[:2, :2].sum() and merged[1, 1] == cm[2, 2]
    shifted = ca.reweight([[8, 2], [1, 9]], [100, 10])
    assert np.allclose(shifted, [[80, 20], [1, 9]])


def test_reconstruction_matches_the_printed_metrics():
    cm = np.array([[523, 21, 6], [40, 91, 19], [13, 88, 1199]])
    support, total = cm.sum(1), cm.sum()
    distance = np.abs(np.subtract.outer(range(3), range(3)))
    r = Reconstruction(support)
    r.accuracy(round(np.trace(cm) / total, 4))
    r.recall(np.round(np.diag(cm) / support, 4))
    r.precision(np.round(np.diag(cm) / cm.sum(0), 4))
    r.mae(round((cm * distance).sum() / total, 4))
    found = r.matrix()
    assert (np.diag(found) == np.diag(cm)).all() and (found.sum(0) == cm.sum(0)).all()
    low, high = r.bounds(np.outer([1, 0, 0], [0, 0, 1]))
    assert low <= cm[0, 2] <= high
    r.row_percent(np.rint(100 * cm / support[:, None]))
    assert np.abs(r.matrix() - cm).max() <= 3


def test_paired_bootstrap_is_zero_for_identical_models():
    y = np.random.default_rng(0).integers(0, 3, 500)
    assert paired_bootstrap(y, y, y, 3, n_boot=50) == (0.0, 0.0, 0.0)
    diff, low, high = paired_bootstrap(y, y, (y + 1) % 3, 3, n_boot=50)
    assert diff == low == high == 1.0


def test_dataset_builder(data_dir, tmp_path):
    raw = tmp_path / "raw.json"
    raw.write_text((data_dir / TRAIN_FILE).read_text() + (data_dir / TEST_FILE).read_text())
    command = [sys.executable, ROOT / "data_prep/build_datasets.py", raw, "--out-dir", tmp_path / "out",
               "--per-star", "50", "--test-size"]
    done = subprocess.run([*command, "300"], capture_output=True, text=True, check=True)
    assert "Training: 250 reviews" in done.stdout
    assert (tmp_path / "out" / TEST_FILE).read_text() == (data_dir / TEST_FILE).read_text()
    clash = subprocess.run([*command, "700"], capture_output=True, text=True)
    assert clash.returncode != 0 and "overlap" in clash.stderr
