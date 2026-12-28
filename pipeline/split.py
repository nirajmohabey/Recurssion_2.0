"""Stratified train / validation / test splits."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def stratified_train_val_test(
    df: pd.DataFrame,
    target_column: str,
    test_size: float,
    val_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    First hold out test_size (stratified). From remainder, hold out val_size as fraction
    of (train+val) for validation. No overlap; stratification on target_column.
    """
    idx = df.index
    y = df[target_column]
    train_val_idx, test_idx = train_test_split(
        idx,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    train_val = df.loc[train_val_idx]
    test_df = df.loc[test_idx]

    y_tv = train_val[target_column]
    train_idx, val_idx = train_test_split(
        train_val.index,
        test_size=val_size,
        stratify=y_tv,
        random_state=random_state,
    )
    return _keep_duplicates_together(df, df.loc[train_idx], df.loc[val_idx], test_df)


def _keep_duplicates_together(
    df: pd.DataFrame, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Identical records may be one patient entered twice, and nothing in the data says
    otherwise. Rows are kept, but a duplicate set that crosses splits moves to training.
    """
    columns = [c for c in df.columns if c != "patient_id"]
    group = df.groupby(columns, sort=False, dropna=False).ngroup()
    side = pd.Series("train", index=df.index)
    side[val_df.index] = "val"
    side[test_df.index] = "test"
    crossing = side.groupby(group).transform("nunique") > 1
    moved = side.index[crossing & (side != "train")]
    if moved.empty:
        return train_df, val_df, test_df
    return (
        df.loc[train_df.index.append(moved)],
        val_df.drop(moved, errors="ignore"),
        test_df.drop(moved, errors="ignore"),
    )
