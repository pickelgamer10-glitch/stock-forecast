"""Build the investable universe: S&P 500 constituents at or above the market-cap floor."""

from __future__ import annotations

import io
import logging
from datetime import datetime, timezone

import pandas as pd
import requests
import yfinance as yf

from .config import MIN_MARKET_CAP_USD, SEC_USER_AGENT, UNIVERSE_PATH, UNIVERSE_SOURCE_URL
from .storage import write_parquet_atomic

log = logging.getLogger(__name__)


def parse_constituents_html(html: str) -> pd.DataFrame:
    """Parse the S&P 500 constituents table (id 'constituents') into ticker and name."""
    tables = pd.read_html(io.StringIO(html), attrs={"id": "constituents"})
    if not tables:
        raise ValueError("constituents table not found in source page")
    df = tables[0]
    df = df.rename(columns={"Symbol": "ticker", "Security": "name"})
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper().str.replace(".", "-", regex=False)
    df = df[df["ticker"].str.fullmatch(r"[A-Z][A-Z\-]{0,9}", na=False)]
    return df[["ticker", "name"]].drop_duplicates("ticker").reset_index(drop=True)


def fetch_market_cap(ticker: str) -> float | None:
    try:
        cap = yf.Ticker(ticker).fast_info.get("marketCap")  # Yahoo uses BRK-B form
        return float(cap) if cap else None
    except Exception as exc:  # network or missing data; skip this name, keep the run going
        log.warning("market cap unavailable for %s: %s", ticker, exc)
        return None


def build_universe(source_url: str = UNIVERSE_SOURCE_URL) -> pd.DataFrame:
    resp = requests.get(source_url, timeout=60,
                        headers={"User-Agent": SEC_USER_AGENT})
    resp.raise_for_status()
    candidates = parse_constituents_html(resp.text)
    log.info("candidates: %d", len(candidates))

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
