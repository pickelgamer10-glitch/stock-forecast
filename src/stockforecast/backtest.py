"""Portfolio simulation and statistics, all out of sample and after costs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import COST_PER_SIDE, TOP_N


def newey_west_t(x: np.ndarray, lag: int) -> float:
    """t-statistic of the mean, allowing for overlap between neighbouring observations."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 10:
        return float("nan")
    e = x - x.mean()
    lag = min(lag, n - 1)
    var = e @ e / n
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(var / n)) if var > 0 else float("nan")


def information_coefficient(score: pd.DataFrame, fwd: pd.DataFrame) -> pd.Series:
    """Daily rank correlation between score and realised forward return."""
    both = score.notna() & fwd.notna()
    a, b = score.where(both).rank(axis=1), fwd.where(both).rank(axis=1)
    a, b = a.sub(a.mean(axis=1), axis=0), b.sub(b.mean(axis=1), axis=0)
    ic = (a * b).sum(axis=1) / np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    return ic[both.sum(axis=1) >= 50].dropna()


def simulate(score: pd.DataFrame, ret: pd.DataFrame, h: int, step: int,
             top_n: int = TOP_N, cost: float = COST_PER_SIDE) -> pd.DataFrame:
    """Hold the top_n names for h days, opening a new tranche every `step` days.

    score holds rows only for signal days. A signal on row t buys at the close of
    t+1, so it first earns the return of row t+2 and last earns that of t+1+h.
    """
    dates = ret.index
    pos = dates.get_indexer(score.index)
    first = pos[0]
    signal_rows = [i for i in range(len(pos)) if (pos[i] - first) % step == 0]
    tranches = h // step
    w = np.zeros((len(dates) + 1, ret.shape[1]))
    s = score.to_numpy()
    for i in signal_rows:
        row = s[i]
        n_ok = np.isfinite(row).sum()
        if n_ok < 2 * top_n:
            continue
        pick = np.argsort(-np.where(np.isfinite(row), row, -np.inf), kind="stable")[:top_n]
        w[pos[i] + 2: pos[i] + 2 + h, pick] += 1 / (top_n * tranches)
    w = w[:len(dates)]
    gross = np.nansum(w * ret.fillna(0).to_numpy(), axis=1)
    turnover = np.abs(np.diff(w, axis=0, prepend=np.zeros((1, w.shape[1])))).sum(axis=1)
    out = pd.DataFrame({"gross": gross, "turnover": turnover, "net": gross - turnover * cost}, index=dates)
    # Start once every tranche is invested, so ramp-up cash does not distort results.
    return out.iloc[first + 2 + (tranches - 1) * step:]


def summarize(net: pd.Series, reference: pd.Series, lag: int) -> dict:
    ref = reference.reindex(net.index)
    ann = lambda r: float((1 + r).prod() ** (252 / len(r)) - 1)
    curve = (1 + net).cumprod()
    diff = (net - ref).to_numpy()
    return {
        "annual_return": ann(net), "reference_return": ann(ref), "excess": ann(net) - ann(ref),
        "excess_t": newey_west_t(diff, lag),
        "volatility": float(net.std() * np.sqrt(252)),
        "sharpe": float(net.mean() / net.std() * np.sqrt(252)),
        "max_drawdown": float((curve / curve.cummax() - 1).min()),
        "days": int(len(net)),
    }


def calibration(score: pd.DataFrame, excess: pd.DataFrame, bins: int = 10) -> list[dict]:
    """What actually happened, out of sample, to stocks in each score decile."""
    pct = score.rank(axis=1, pct=True)
    d = pd.DataFrame({"b": np.minimum((pct.to_numpy() * bins).ravel(), bins - 1e-9),
                      "x": excess.reindex_like(score).to_numpy().ravel()}).dropna()
    d["b"] = d["b"].astype(int)
    g = d.groupby("b")["x"]
    q = g.quantile([.1, .5, .9]).unstack()
    return [{"bin": int(b), "p10": float(q.loc[b, .1]), "p50": float(q.loc[b, .5]),
             "p90": float(q.loc[b, .9]), "mean": float(g.mean()[b]),
             "beat": float((d.loc[d["b"] == b, "x"] > 0).mean()), "n": int(g.size()[b])}
            for b in q.index]
