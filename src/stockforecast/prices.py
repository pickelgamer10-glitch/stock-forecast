"""Daily prices, stored as monthly Parquet partitions.

Yahoo rescales a stock's whole history after every split and dividend, so price
levels from two downloads cannot be mixed. Each row therefore stores `ret`, the
total return since the previous trading day computed inside a single download.
Analysis chains `ret`; it never compares price levels across rows.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, time, timedelta, timezone

import pandas as pd
import yfinance as yf

from .config import HISTORY_START, MARKET_PATH, MARKET_TICKERS, PRICE_CHUNK_SIZE, PRICES_DIR
from .storage import upsert, write_parquet_atomic

log = logging.getLogger(__name__)
UNPRICED_PATH = PRICES_DIR.parent / "unpriced.txt"
KEYS = ["date", "ticker"]
COLUMNS = ["date", "ticker", "close", "volume", "ret", "ingested_at"]


def normalize(raw: pd.DataFrame, tickers: list[str], ingested_at: str) -> pd.DataFrame:
    frames = []
    have = set(raw.columns.get_level_values(0)) if isinstance(raw.columns, pd.MultiIndex) else set()
    for t in tickers:
        if t not in have:
            continue
        sub = raw[t].dropna(subset=["Close", "Adj Close"])
        sub = sub[sub["Adj Close"] > 0].sort_index()
        if sub.empty:
            continue
        frames.append(pd.DataFrame({
            "date": pd.to_datetime(sub.index).tz_localize(None).normalize(),
            "ticker": t,
            "close": sub["Close"].to_numpy("float32"),
            "volume": sub["Volume"].to_numpy("float32"),
            "ret": sub["Adj Close"].pct_change().to_numpy("float32"),
            "ingested_at": ingested_at,
        }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)


def fetch(tickers: list[str], start: date) -> pd.DataFrame:
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    end = date.today() + timedelta(days=1)  # exclusive
    parts = []
    for i in range(0, len(tickers), PRICE_CHUNK_SIZE):
        chunk = tickers[i:i + PRICE_CHUNK_SIZE]
        raw = yf.download(chunk, start=start.isoformat(), end=end.isoformat(), auto_adjust=False,
                          group_by="ticker", progress=False, threads=True)
        if len(raw) and i == 0:
            closes = raw.xs("Close", axis=1, level=1).iloc[-1]
            log.info("newest raw row %s: %d of %d closes present", raw.index[-1].date(),
                     closes.notna().sum(), len(closes))
        parts.append(normalize(raw, chunk, stamp))
    parts = [p for p in parts if not p.empty]
    return drop_unfinished(pd.concat(parts, ignore_index=True), datetime.now(timezone.utc)) if parts \
        else pd.DataFrame(columns=COLUMNS)


def drop_unfinished(rows: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """Remove today's bar while the US market may still be open."""
    if now.time() >= time(21, 10):
        return rows
    return rows[rows["date"] < pd.Timestamp(now.date())]


def write_partitioned(rows: pd.DataFrame) -> int:
    n = 0
    for month, part in rows.groupby(rows["date"].dt.strftime("%Y-%m")):
        path = PRICES_DIR / f"{month}.parquet"
        existing = pd.read_parquet(path) if path.exists() else None
        write_parquet_atomic(upsert(existing, part, KEYS, "ingested_at"), path)
        n += 1
    return n


def load() -> pd.DataFrame:
    files = sorted(PRICES_DIR.glob("*.parquet"))
    if not files:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


def run(all_tickers: list[str], live_tickers: list[str], lookback_days: int = 20) -> None:
    """Backfill any ticker never seen before; refresh the live ones over a short lookback."""
    known = set(load()["ticker"].unique())
    unpriced = set(UNPRICED_PATH.read_text().split()) if UNPRICED_PATH.exists() else set()
    # Delisted names Yahoo no longer serves are recorded once, not retried every day.
    fresh = [t for t in all_tickers if t not in known and (t not in unpriced or t in live_tickers)]
    if fresh:
        rows = fetch(fresh, date.fromisoformat(HISTORY_START))
        got = rows["ticker"].nunique()
        log.info("backfill: asked %d tickers, got %d (%d rows)", len(fresh), got, len(rows))
        write_partitioned(rows)
        unpriced |= set(fresh) - set(rows["ticker"])
        UNPRICED_PATH.write_text("\n".join(sorted(unpriced)) + "\n")

    update = [t for t in live_tickers if t in known]
    if update:
        last = load().groupby("ticker")["date"].max().reindex(update).min().date()
        start = min(date.today() - timedelta(days=lookback_days), last - timedelta(days=7))
        rows = fetch(update, start)
        got = rows["ticker"].nunique()
        if got < 0.9 * len(update):
            raise RuntimeError(f"only {got}/{len(update)} tickers returned; not writing")
        # The first row of a short download has no previous day, so its return is unknown.
        write_partitioned(rows.dropna(subset=["ret"]))
        log.info("update: %d tickers from %s, latest bar %s", got, start, rows["date"].max().date())


def run_market() -> None:
    raw = yf.download(MARKET_TICKERS, start=HISTORY_START, auto_adjust=False,
                      group_by="ticker", progress=False, threads=True)
    df = drop_unfinished(normalize(raw, MARKET_TICKERS, ""), datetime.now(timezone.utc))[["date", "ticker", "close", "ret"]]
    if set(df["ticker"]) != set(MARKET_TICKERS):
        raise RuntimeError(f"market series missing: {set(MARKET_TICKERS) - set(df['ticker'])}")
    write_parquet_atomic(df, MARKET_PATH)
