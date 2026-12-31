"""Compare logged forecasts with what happened. Recomputed from the log every time."""

from __future__ import annotations

import pandas as pd

from . import backtest as bt
from . import panel as pn
from .config import HORIZONS, PREDICTIONS_DIR, TOP_N


def load_log() -> pd.DataFrame:
    files = sorted(PREDICTIONS_DIR.glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def on_time(as_of: str, logged_at: str) -> bool:
    """The forecast must exist before the close it assumes it buys at (the next trading day)."""
    entry = pd.Timestamp(as_of) + pd.offsets.BDay(1) + pd.Timedelta(hours=20)  # earliest US close, UTC
    return pd.Timestamp(logged_at).tz_convert("UTC").tz_localize(None) < entry


def grade(logged: pd.DataFrame, p: pn.Panel) -> list[dict]:
    """One row per logged date and horizon. Excess is against the average ranked stock."""
    out = []
    if logged.empty:
        return out
    fwd = {h: pn.forward_returns(p, d) for h, d in HORIZONS.items()}
    for (as_of, h), g in logged.groupby(["as_of", "horizon"]):
        t = pd.Timestamp(as_of)
        if not on_time(as_of, g["logged_at"].iloc[0]):
            continue  # kept in the log, never counted
        due = t + pd.offsets.BDay(HORIZONS[h] + 1)  # holidays can push this slightly later
        row = {"as_of": as_of, "horizon": h, "due": str(due.date()), "graded": False}
        if t in p.dates:
            g = g.assign(actual=g["ticker"].map(fwd[h].loc[t]))
            done = g.dropna(subset=["actual"])
            if len(done) >= 50:
                excess = done["actual"] - done["actual"].mean()
                pick = done[done["eligible"]].nlargest(TOP_N, "score").index
                ic = bt.information_coefficient(done.set_index("ticker")[["score"]].T,
                                                done.set_index("ticker")[["actual"]].T.set_axis(["score"]))
                row |= {"graded": True, "ic": float(ic.iloc[0]),
                        "pick_excess": float(excess[pick].mean()),
                        "pick_beat": float((excess[pick] > 0).mean()),
                        "expected_beat": float(done.loc[pick, "beat"].mean())}
        out.append(row)
    return out
