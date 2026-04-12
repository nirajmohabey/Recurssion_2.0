import pandas as pd

from pipeline.data_io import EXPECTED_COLUMNS, load_dataset
from pipeline.split import stratified_train_val_test


def test_splits_disjoint_and_cover_all(tmp_path):
    rows = []
    for i in range(60):
        row = {c: (i % 2 if c == "target" else (i % 3)) for c in EXPECTED_COLUMNS}
        rows.append(row)
    p = tmp_path / "h.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    df = load_dataset(p)
    tr, va, te = stratified_train_val_test(
        df, target_column="target", test_size=0.2, val_size=0.25, random_state=0
    )
    idx_tr = set(tr.index)
    idx_va = set(va.index)
    idx_te = set(te.index)
    assert idx_tr.isdisjoint(idx_va)
    assert idx_tr.isdisjoint(idx_te)
    assert idx_va.isdisjoint(idx_te)
    assert idx_tr | idx_va | idx_te == set(df.index)
