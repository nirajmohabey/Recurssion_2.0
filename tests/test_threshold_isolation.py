"""The test labels must not influence the model, the threshold or the predictions."""
import copy

import numpy as np
import pandas as pd
import pytest

import run
from models.train import out_of_fold_probabilities
from pipeline.data_io import feature_matrix, load_dataset
from pipeline.split import stratified_train_val_test


@pytest.fixture(scope="module")
def cfg():
    cfg = run.load_config(run.ROOT / "configs" / "default.yaml")
    cfg["models"]["random_forest"]["n_estimators"] = 30
    return cfg


def run_in(tmp_path, cfg):
    cfg = copy.deepcopy(cfg)
    cfg["output"] = {k: str(tmp_path / v) for k, v in cfg["output"].items()}
    return run.main(cfg), pd.read_csv(cfg["output"]["predictions_csv"])


@pytest.mark.parametrize("change", ["permute", "flip"])
def test_test_labels_cannot_move_the_threshold(tmp_path, monkeypatch, cfg, change):
    report, predictions = run_in(tmp_path / "a", cfg)

    def relabelled(*args, **kwargs):
        train, val, test = stratified_train_val_test(*args, **kwargs)
        labels = test["target"].to_numpy()
        labels = np.random.default_rng(0).permutation(labels) if change == "permute" else 1 - labels
        return train, val, test.assign(target=labels)

    monkeypatch.setattr(run, "stratified_train_val_test", relabelled)
    other, other_predictions = run_in(tmp_path / "b", cfg)

    assert other["model_performance"] != report["model_performance"]
    assert other["primary_classification_threshold"] == report["primary_classification_threshold"]
    assert other["threshold_optimization"] == report["threshold_optimization"]
    assert other["selected_model"] == report["selected_model"]
    pd.testing.assert_frame_equal(predictions, other_predictions)


def test_out_of_fold_scores_cover_every_row_and_are_not_in_sample(cfg):
    X, y = feature_matrix(load_dataset(run.ROOT / "heart.csv"), "target")
    proba = out_of_fold_probabilities("random_forest", X, y, cfg)
    assert np.isfinite(proba).all()
    # An in-sample forest separates these labels almost perfectly.
    assert ((proba >= 0.5) == y).mean() < 0.95


def test_duplicate_records_never_cross_splits():
    df = load_dataset(run.ROOT / "heart.csv")
    copies = df.sample(40, random_state=1)
    df = pd.concat([df, copies], ignore_index=True)
    df["patient_id"] = range(len(df))
    columns = [c for c in df.columns if c != "patient_id"]
    for seed in range(10):
        parts = stratified_train_val_test(df, "target", 0.2, 0.2, seed)
        assert sorted(np.concatenate([p.index for p in parts])) == list(df.index)
        keys = [set(p[columns].itertuples(index=False, name=None)) for p in parts]
        assert not (keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2])


def test_bundled_duplicate_is_kept_in_one_split():
    df = load_dataset(run.ROOT / "heart.csv")
    train, val, test = stratified_train_val_test(df, "target", 0.2, 0.2, 42)
    assert (len(train), len(val), len(test)) == (194, 49, 60)
    assert {163, 164} <= set(train.index)
    assert df.drop(columns="patient_id").duplicated().sum() == 1
