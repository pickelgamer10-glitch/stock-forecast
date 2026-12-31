"""Parquet helpers: atomic writes and keyed upserts."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd


def write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    """Write to a temporary file, then replace, so a failed run never leaves a torn file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)


def upsert(existing: pd.DataFrame | None, new: pd.DataFrame, keys: list[str],
           order_col: str) -> pd.DataFrame:
    """Combine rows, keeping the row with the largest order_col for each key.

    order_col is the ingestion timestamp, so a later pull replaces an earlier
    one for the same key and a restatement is never silently dropped.
    """
    frames = [f for f in (existing, new) if f is not None and not f.empty]
    if not frames:
        return new.iloc[0:0].copy()
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(order_col, kind="stable")
    combined = combined.drop_duplicates(subset=keys, keep="last")
    return combined.sort_values(keys).reset_index(drop=True)
