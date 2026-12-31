"""Score today's universe and log the forecast once. Logged files are never rewritten."""

from __future__ import annotations

import json
import logging
from datetime import datetime, time, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import panel as pn
from . import universe
from .config import HORIZONS, MODELS_DIR, PREDICTIONS_DIR
from .storage import write_parquet_atomic
from .train import BASELINES

log = logging.getLogger(__name__)
MAX_STALE_DAYS = 6


def last_complete_row(dates: pd.DatetimeIndex, now: datetime) -> int:
    """Index of the newest finished trading day. Today's bar only counts after the close."""
    if dates[-1].date() == now.date() and now.time() < time(21, 10):
        return len(dates) - 2
    return len(dates) - 1


def score(entry: dict, X: np.ndarray, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Scores plus each feature's contribution to them."""
    if entry["kind"] == "lgbm":
        m = lgb.Booster(model_file=str(MODELS_DIR / entry["file"]))
        c = np.asarray(m.predict(X, pred_contrib=True))[:, :-1]
        return m.predict(X), c
    if entry["kind"] == "ridge":
        c = X * np.asarray(entry["coef"])
    else:
        f, sign = BASELINES[entry["kind"]]
        c = np.zeros_like(X, dtype="float64")
        c[:, names.index(f)] = sign * X[:, names.index(f)]
    return c.sum(axis=1), c


def forecast(p: pn.Panel, members: pd.DataFrame, eligible: set[str], meta: dict, row: int) -> pd.DataFrame:
    ok = pn.tradable(p, members)
    # A year of extra rows is enough for every rolling window.
    lo = max(0, row - 600)
    cut = pn.Panel(p.ret.iloc[lo:row + 1], p.tri.iloc[lo:row + 1], p.dollar_vol.iloc[lo:row + 1], p.bench.iloc[lo:row + 1])
    feats = pn.ranked_features(pn.raw_features(cut), ok.iloc[lo:row + 1])
    names = meta["features"]
    tick = ok.columns[ok.iloc[row].to_numpy()]
    X = np.column_stack([feats[k].iloc[-1][tick].to_numpy("float64") for k in names])
    parts = []
    for name in HORIZONS:
        e = meta["horizons"][name]
        s, contrib = score(e, X, names)
        df = pd.DataFrame({"horizon": name, "ticker": tick, "score": s})
        df["pct"] = df["score"].rank(pct=True)
        calib = {c["bin"]: c for c in e["calibration"]}
        bins = np.minimum((df["pct"] * 10).astype(int), 9)
        for col in ("p10", "p50", "p90", "beat"):
            df[col] = [calib[b][col] for b in bins]
        top = np.argsort(-np.abs(contrib), axis=1)[:, :3]
        df["drivers"] = [json.dumps([[names[j], round(float(X[i, j] + .5), 3), int(np.sign(contrib[i, j]))]
                                     for j in top[i] if contrib[i, j] != 0]) for i in range(len(df))]
        df["eligible"] = df["ticker"].isin(eligible)
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out.insert(0, "as_of", str(p.dates[row].date()))
    out["model_version"] = meta["version"]
    return out


def run(now: datetime | None = None) -> None:
    now = now or datetime.now(timezone.utc)
    p = pn.load()
    row = last_complete_row(p.dates, now)
    as_of = p.dates[row]
    age = (now.date() - as_of.date()).days
    if age > MAX_STALE_DAYS:
        raise RuntimeError(f"latest prices are {age} days old; refusing to predict")
    path = PREDICTIONS_DIR / f"{as_of.date()}.parquet"
    if path.exists():
        log.info("forecast for %s already logged; leaving it untouched", as_of.date())
        return
    u = universe.load_universe()
    members = universe.member_mask(universe.load_membership(), p.dates, list(p.ret.columns))
    meta = json.loads((MODELS_DIR / "current.json").read_text())
    out = forecast(p, members, set(u.loc[u["eligible"], "ticker"]), meta, row)
    out["logged_at"] = now.isoformat(timespec="seconds")
    write_parquet_atomic(out, path)
    log.info("logged forecast for %s: %d rows", as_of.date(), len(out))
