"""Build the investable universe: US large caps at or above the market-cap floor."""

from __future__ import annotations

import io
import logging
from datetime import datetime, timezone

import pandas as pd
import requests
import yfinance as yf

from .config import MIN_MARKET_CAP_USD, UNIVERSE_PATH, UNIVERSE_SOURCE_URL
from .storage import write_parquet_atomic

log = logging.getLogger(__name__)


def parse_holdings_csv(text: str) -> pd.DataFrame:
    """Parse an iShares-style holdings CSV. Keeps only equity rows.

    The file has a preamble of metadata lines before the header row, so find the
    header by its 'Ticker' column rather than assuming a fixed offset.
    """
    text = text.lstrip("\ufeff")  # some vendors prepend a UTF-8 byte-order mark
    lines = text.splitlines()
    header_idx = next(
        (i for i, line in enumerate(lines) if line.strip().startswith("Ticker,")), None
    )
    if header_idx is None:
        preview = " | ".join(lines[:5])
        raise ValueError(f"no 'Ticker,' header in holdings file; first lines: {preview[:300]}")
    df = pd.read_csv(io.StringIO("\n".join(lines[header_idx:])), dtype=str)
    df.columns = [c.strip() for c in df.columns]
    if "Asset Class" in df.columns:
        df = df[df["Asset Class"].str.strip() == "Equity"]
    df = df.rename(columns={"Ticker": "ticker", "Name": "name"})
    df["ticker"] = df["ticker"].str.strip().str.upper()
    # Share classes and special tickers (e.g. BRK.B) pass through unchanged for now.
    df = df[df["ticker"].str.fullmatch(r"[A-Z][A-Z.\-]{0,9}", na=False)]
    return df[["ticker", "name"]].drop_duplicates("ticker").reset_index(drop=True)


def fetch_market_cap(ticker: str) -> float | None:
    try:
        cap = yf.Ticker(ticker).fast_info.get("marketCap")
        return float(cap) if cap else None
    except Exception as exc:  # network or missing data; skip, don't crash the run
        log.warning("market cap unavailable for %s: %s", ticker, exc)
        return None


def build_universe(source_url: str = UNIVERSE_SOURCE_URL) -> pd.DataFrame:
    resp = requests.get(source_url, timeout=60)
    resp.raise_for_status()
    candidates = parse_holdings_csv(resp.text)
    log.info("holdings candidates: %d", len(candidates))

    caps = {t: fetch_market_cap(t) for t in candidates["ticker"]}
    candidates["market_cap_usd"] = candidates["ticker"].map(caps)
    kept = candidates[candidates["market_cap_usd"] >= MIN_MARKET_CAP_USD].copy()
    kept["as_of"] = datetime.now(timezone.utc).date().isoformat()
    log.info("universe after $%.0fB floor: %d", MIN_MARKET_CAP_USD / 1e9, len(kept))
    return kept.sort_values("market_cap_usd", ascending=False).reset_index(drop=True)


def run() -> pd.DataFrame:
    universe = build_universe()
    if universe.empty:
        raise RuntimeError("universe is empty; refusing to overwrite the existing file")
    write_parquet_atomic(universe, UNIVERSE_PATH)
    return universe


def load_universe() -> pd.DataFrame:
    if not UNIVERSE_PATH.exists():
        raise FileNotFoundError(f"{UNIVERSE_PATH} missing; run the universe job first")
    return pd.read_parquet(UNIVERSE_PATH)
