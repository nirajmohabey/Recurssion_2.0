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
