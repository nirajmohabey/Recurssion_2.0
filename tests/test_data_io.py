from pathlib import Path

import pandas as pd
import pytest

from pipeline.data_io import EXPECTED_COLUMNS, load_dataset, validate_schema


def test_validate_schema_ok(tmp_path):
    p = tmp_path / "h.csv"
    pd.DataFrame([{c: 0 for c in EXPECTED_COLUMNS}]).to_csv(p, index=False)
    df = pd.read_csv(p)
    validate_schema(df)


def test_validate_schema_missing_column(tmp_path):
    cols = [c for c in EXPECTED_COLUMNS if c != "age"]
    p = tmp_path / "bad.csv"
    pd.DataFrame([{c: 0 for c in cols}]).to_csv(p, index=False)
    df = pd.read_csv(p)
    with pytest.raises(ValueError, match="Missing"):
        validate_schema(df)


def test_load_dataset_adds_patient_id(tmp_path):
    p = tmp_path / "h.csv"
    pd.DataFrame([{c: (1 if c == "target" else 0) for c in EXPECTED_COLUMNS} for _ in range(5)]).to_csv(
        p, index=False
    )
    df = load_dataset(p)
    assert "patient_id" in df.columns
    assert list(df["patient_id"]) == list(range(5))


def test_bundled_file_marks_sicker_patients_as_disease():
    """heart.csv stores 1 for healthy patients. After loading, 1 must mean disease."""
    df = load_dataset(Path(__file__).resolve().parents[1] / "heart.csv")
    assert df["target"].value_counts().to_dict() == {0: 165, 1: 138}
    healthy, disease = df[df["target"] == 0], df[df["target"] == 1]
    for column in ("ca", "exang", "oldpeak"):  # Blocked vessels, exercise angina, ST depression.
        assert disease[column].mean() > healthy[column].mean() * 2
    assert disease["thalach"].mean() < healthy["thalach"].mean()  # Lower peak heart rate.


def test_healthy_label_can_describe_other_files(tmp_path):
    p = tmp_path / "h.csv"
    pd.DataFrame([{c: 0 for c in EXPECTED_COLUMNS} | {"target": t} for t in (0, 1, 1)]).to_csv(p, index=False)
    assert load_dataset(p, healthy_label=0)["target"].tolist() == [0, 1, 1]
    assert load_dataset(p, healthy_label=1)["target"].tolist() == [1, 0, 0]
    with pytest.raises(ValueError, match="healthy_label"):
        load_dataset(p, healthy_label=2)


@pytest.mark.parametrize("bad", [2, None])
def test_unexpected_labels_are_rejected(tmp_path, bad):
    p = tmp_path / "h.csv"
    pd.DataFrame([{c: 0 for c in EXPECTED_COLUMNS} | {"target": t} for t in (0, bad)]).to_csv(p, index=False)
    with pytest.raises(ValueError, match="only 0 and 1"):
        load_dataset(p)
