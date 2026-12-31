"""Daily price ingestion, stored as monthly Parquet partitions.

Both the raw close and the dividend/split-adjusted close are kept, so later
analysis can see how the vendor restated history.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import yfinance as yf

from .config import PRICE_CHUNK_SIZE, PRICES_DIR
from .storage import upsert, write_parquet_atomic

log = logging.getLogger(__name__)

KEYS = ["date", "ticker"]
COLUMNS = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "ingested_at"]


def _normalize(raw: pd.DataFrame, tickers: list[str], ingested_at: str) -> pd.DataFrame:
    """Turn yfinance's wide, per-ticker frame into long rows with one schema."""
    frames = []
    level0 = raw.columns.get_level_values(0) if isinstance(raw.columns, pd.MultiIndex) else []
    for t in tickers:
        if t not in level0:
            continue
        sub = raw[t].dropna(how="all")
        if sub.empty:
            continue
        sub = sub.rename(columns={"Open": "open", "High": "high", "Low": "low",
                                  "Close": "close", "Adj Close": "adj_close",
                                  "Volume": "volume"})
        sub = sub.reset_index().rename(columns={"Date": "date", "index": "date"})
        sub["date"] = pd.to_datetime(sub["date"]).dt.date
        sub["ticker"] = t
        sub["ingested_at"] = ingested_at
        frames.append(sub[[c for c in COLUMNS if c in sub.columns]])
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    out = pd.concat(frames, ignore_index=True)
    return out.dropna(subset=["close"])


def fetch_prices(tickers: list[str], start: date, end: date) -> pd.DataFrame:
    ingested_at = datetime.now(timezone.utc).isoformat()
    parts = []
    for i in range(0, len(tickers), PRICE_CHUNK_SIZE):
        chunk = tickers[i:i + PRICE_CHUNK_SIZE]
        raw = yf.download(chunk, start=start.isoformat(), end=end.isoformat(),
                          auto_adjust=False, group_by="ticker", progress=False,
                          threads=True)
        parts.append(_normalize(raw, chunk, ingested_at))
        log.info("fetched chunk %d-%d", i, i + len(chunk))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)


def write_partitioned(new_rows: pd.DataFrame) -> list[str]:
    """Merge rows into YYYY-MM partitions. Returns the partitions written."""
    if new_rows.empty:
        return []
    PRICES_DIR.mkdir(parents=True, exist_ok=True)
    new_rows = new_rows.assign(_month=pd.to_datetime(new_rows["date"]).dt.strftime("%Y-%m"))
    written = []
    for month, part in new_rows.groupby("_month"):
        path = PRICES_DIR / f"{month}.parquet"
        existing = pd.read_parquet(path) if path.exists() else None
        merged = upsert(existing, part.drop(columns="_month"), KEYS, "ingested_at")
        write_parquet_atomic(merged, path)
        written.append(path.name)
    return written


def run(tickers: list[str], start: date | None = None, lookback_days: int = 15) -> list[str]:
    """Daily mode pulls a short lookback to pick up vendor corrections.
    Backfill mode pulls from an explicit start date."""
    end = date.today() + timedelta(days=1)  # yfinance end is exclusive
    begin = start or (date.today() - timedelta(days=lookback_days))
    rows = fetch_prices(tickers, begin, end)
    log.info("price rows fetched: %d", len(rows))
    return write_partitioned(rows)
