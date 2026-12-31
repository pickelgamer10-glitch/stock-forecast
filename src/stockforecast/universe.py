"""Universe: today's investable list, and who was in the S&P 500 on any past date.

The live list is current S&P 500 members at or above the market-cap floor.
Backtests must not use it: it contains only companies that ended up large.
They use the dated membership table instead.
"""

from __future__ import annotations

import io
import logging
from datetime import datetime, timezone

import pandas as pd
import requests
import yfinance as yf

from .config import (CHANGES_URL, CONSTITUENTS_URL, HISTORY_START, INTERVALS_URL, MEMBERSHIP_PATH, MIN_MARKET_CAP_USD,
                     UNIVERSE_PATH, USER_AGENT)
from .storage import write_parquet_atomic

log = logging.getLogger(__name__)
TICKER_RE = r"[A-Z][A-Z\-]{0,9}"
FAR_FUTURE = pd.Timestamp("2100-01-01")


def _clean(s: pd.Series) -> pd.Series:
    """Yahoo form: BRK-B, not BRK.B."""
    return s.astype("string").str.strip().str.upper().str.replace(".", "-", regex=False)


def parse_constituents(html: str) -> pd.DataFrame:
    df = pd.read_html(io.StringIO(html), attrs={"id": "constituents"})[0]
    df = df.rename(columns={"Symbol": "ticker", "Security": "name", "GICS Sector": "sector"})
    df["ticker"] = _clean(df["ticker"])
    df = df[df["ticker"].str.fullmatch(TICKER_RE, na=False)]
    return df[["ticker", "name", "sector"]].drop_duplicates("ticker").reset_index(drop=True)


def build_membership(intervals: pd.DataFrame, changes: pd.DataFrame,
                     start: str = HISTORY_START) -> pd.DataFrame:
    """Dated membership, [start, end), keyed by the ticker each company trades under now.

    Yahoo files a company's full history under its latest ticker (FB's is under META),
    so old tickers are followed through every later rename.
    """
    renames = changes[(changes["action"] == "remove") & (changes["reason"] == "rename")]
    renames = renames.assign(date=pd.to_datetime(renames["date"])).sort_values("date")

    def latest(ticker: str, when: pd.Timestamp) -> str:
        for r in renames[renames["date"] >= when].itertuples():
            if r.ticker == ticker:
                ticker = r.related
        return ticker

    df = pd.DataFrame({"original": intervals["ticker"],
                       "start": pd.to_datetime(intervals["start_date"]),
                       "end": pd.to_datetime(intervals["end_date"]).fillna(FAR_FUTURE)})
    df = df[df["end"] > pd.Timestamp(start)]
    df["ticker"] = _clean(pd.Series([latest(r.original, r.start) for r in df.itertuples()], index=df.index))
    return df[["ticker", "original", "start", "end"]].sort_values(["ticker", "start"]).reset_index(drop=True)


def fetch_market_cap(ticker: str) -> float | None:
    try:
        cap = yf.Ticker(ticker).fast_info.get("marketCap")
        return float(cap) if cap else None
    except Exception as exc:
        log.warning("market cap unavailable for %s: %s", ticker, exc)
        return None


def run() -> pd.DataFrame:
    resp = requests.get(CONSTITUENTS_URL, timeout=60, headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()
    current = parse_constituents(resp.text)
    if len(current) < 450:
        raise RuntimeError(f"only {len(current)} constituents parsed; refusing to overwrite")

    # "NA" is a real ticker-like string, so do not let pandas read it as missing.
    read = lambda url: pd.read_csv(url, dtype=str, keep_default_na=False, na_values=[""])
    membership = build_membership(read(INTERVALS_URL), read(CHANGES_URL))
    now = set(membership.loc[membership["end"] == FAR_FUTURE, "ticker"])
    drift = now ^ set(current["ticker"])
    if len(drift) > 20:
        raise RuntimeError(f"membership history disagrees with the current list: {sorted(drift)}")
    log.info("history vs current list differ by: %s", sorted(drift))
    write_parquet_atomic(membership, MEMBERSHIP_PATH)

    current["market_cap_usd"] = [fetch_market_cap(t) for t in current["ticker"]]
    missing = current.loc[current["market_cap_usd"].isna(), "ticker"].tolist()
    if len(missing) > 25:
        raise RuntimeError(f"market cap missing for {len(missing)} names; refusing to overwrite")
    current["eligible"] = current["market_cap_usd"] >= MIN_MARKET_CAP_USD
    current["as_of"] = datetime.now(timezone.utc).date().isoformat()
    current = current.sort_values("market_cap_usd", ascending=False).reset_index(drop=True)
    write_parquet_atomic(current, UNIVERSE_PATH)
    log.info("members now %d, eligible %d, ever since %s: %d, no market cap: %s", len(current),
             current["eligible"].sum(), HISTORY_START, membership["ticker"].nunique(), missing)
    return current


def load_universe() -> pd.DataFrame:
    return pd.read_parquet(UNIVERSE_PATH)


def load_membership() -> pd.DataFrame:
    return pd.read_parquet(MEMBERSHIP_PATH)


def member_mask(membership: pd.DataFrame, dates: pd.DatetimeIndex, tickers: list[str]) -> pd.DataFrame:
    """Boolean dates x tickers: was this ticker in the index on this date?"""
    mask = pd.DataFrame(False, index=dates, columns=tickers)
    for r in membership.itertuples():
        if r.ticker in mask.columns:
            mask.loc[(dates >= r.start) & (dates < r.end), r.ticker] = True
    return mask
