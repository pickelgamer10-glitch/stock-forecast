"""Wide dates x tickers matrices, features, and forward-return labels.

Timing convention used everywhere:
  signal computed after the close of day t, trade at the close of t+1,
  exit at the close of t+1+h. No feature may use a row later than t.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import BENCHMARK, MARKET_PATH

MIN_HISTORY = 252


@dataclass
class Panel:
    ret: pd.DataFrame       # daily total return, NaN when the stock did not trade
    tri: pd.DataFrame       # total-return index, NaN outside the stock's life
    dollar_vol: pd.DataFrame
    bench: pd.Series        # benchmark daily total return

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.ret.index


def build(prices: pd.DataFrame, bench: pd.Series) -> Panel:
    """bench is indexed by the trading calendar, which defines the rows."""
    cal = bench.index
    prices = prices[prices["date"].isin(cal)]
    seen = prices.pivot(index="date", columns="ticker", values="close").reindex(cal).notna()
    ret = prices.pivot(index="date", columns="ticker", values="ret").reindex(cal).astype("float64")
    alive = seen.cummax() & seen[::-1].cummax()[::-1]
    tri = (1 + ret.fillna(0)).cumprod().where(alive)
    dv = (prices.assign(dv=prices["close"].astype("float64") * prices["volume"])
          .pivot(index="date", columns="ticker", values="dv").reindex(cal))
    return Panel(ret=ret.where(alive), tri=tri, dollar_vol=dv, bench=bench)


def load() -> Panel:
    from . import prices
    m = pd.read_parquet(MARKET_PATH)
    bench = m[m["ticker"] == BENCHMARK].set_index("date")["ret"].sort_index()
    bench.index = pd.to_datetime(bench.index)
    df = prices.load()
    cal = bench.index[bench.index <= df["date"].max()]
    return build(df, bench.reindex(cal).fillna(0).astype("float64"))


FEATURES = {
    "ret_5d": "1-week return",
    "ret_21d": "1-month return",
    "ret_63d": "3-month return",
    "ret_126d": "6-month return",
    "mom_12_1": "12-month momentum (skipping last month)",
    "vol_21d": "1-month volatility",
    "vol_252d": "1-year volatility",
    "vol_ratio": "volatility change",
    "beta_252d": "market sensitivity (beta)",
    "dist_52w_high": "closeness to 52-week high",
    "ma_50_200": "50-day vs 200-day trend",
    "max_day_21d": "biggest one-day jump this month",
    "dvol_ratio": "trading activity vs normal",
    "dvol_level": "size and liquidity",
}


def raw_features(p: Panel) -> dict[str, pd.DataFrame]:
    t, r = p.tri, p.ret
    vol21, vol252 = r.rolling(21, min_periods=15).std(), r.rolling(252, min_periods=200).std()
    b = p.bench
    mb, mr = b.rolling(252, min_periods=200).mean(), r.rolling(252, min_periods=200).mean()
    cov = r.mul(b, axis=0).rolling(252, min_periods=200).mean().sub(mr.mul(mb, axis=0))
    dv21, dv252 = p.dollar_vol.rolling(21, min_periods=15).mean(), p.dollar_vol.rolling(252, min_periods=200).mean()
    return {
        "ret_5d": t / t.shift(5) - 1,
        "ret_21d": t / t.shift(21) - 1,
        "ret_63d": t / t.shift(63) - 1,
        "ret_126d": t / t.shift(126) - 1,
        "mom_12_1": t.shift(21) / t.shift(252) - 1,
        "vol_21d": vol21,
        "vol_252d": vol252,
        "vol_ratio": vol21 / vol252,
        "beta_252d": cov.div(b.rolling(252, min_periods=200).var(), axis=0),
        "dist_52w_high": t / t.rolling(252, min_periods=200).max(),
        "ma_50_200": t.rolling(50, min_periods=40).mean() / t.rolling(200, min_periods=160).mean(),
        "max_day_21d": r.rolling(21, min_periods=15).max(),
        "dvol_ratio": dv21 / dv252,
        "dvol_level": dv252,
    }


def tradable(p: Panel, members: pd.DataFrame) -> pd.DataFrame:
    """In the index that day, priced that day, with a full year of history."""
    return members & p.tri.notna() & p.tri.shift(MIN_HISTORY).notna()


def ranked_features(raw: dict[str, pd.DataFrame], ok: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Percentile rank within each day's universe, centred on 0. Unknown values become 0."""
    return {k: (v.where(ok).rank(axis=1, pct=True) - 0.5).fillna(0).where(ok).astype("float32")
            for k, v in raw.items()}


def forward_returns(p: Panel, h: int) -> pd.DataFrame:
    """Return from the close of t+1 to the close of t+1+h.

    A stock that stops trading mid-window keeps its last price, so companies that
    were bought or failed stay in the sample. Rows whose window has not finished are NaN.
    """
    filled = p.tri.ffill()
    entry = p.tri.shift(-1)
    fwd = filled.shift(-(1 + h)) / entry - 1
    fwd.iloc[len(fwd) - (1 + h):] = np.nan
    return fwd
