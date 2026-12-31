"""Write the JSON files the dashboard reads. site/index.html is static and hand written."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from . import grade as gr
from . import news, universe
from . import panel as pn
from .config import (COST_PER_SIDE, FUNDAMENTALS_PATH, HORIZONS, MARKET_PATH, MIN_MARKET_CAP_USD,
                     PRICES_DIR, RESULTS_DIR, SITE_DIR, TOP_N)

log = logging.getLogger(__name__)


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 5) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def company(name: str) -> str:
    """Same company, whichever share class."""
    return re.sub(r"\s*\(class [a-z]\)", "", name, flags=re.I).strip()


def pick_list(day: pd.DataFrame, names: dict[str, str], n: int | None = None) -> pd.DataFrame:
    """Eligible stocks, best first, one share class per company."""
    d = day[day["eligible"]].sort_values("score", ascending=False, kind="stable")
    d = d[~d["ticker"].map(lambda t: company(names.get(t, t))).duplicated()]
    return d.head(n) if n else d


def regime() -> dict:
    m = pd.read_parquet(MARKET_PATH)
    w = m.pivot(index="date", columns="ticker", values="close").ffill()
    spy = (1 + m[m["ticker"] == "SPY"].set_index("date")["ret"].fillna(0)).cumprod()
    return {"spy_vs_200d": float(spy.iloc[-1] / spy.iloc[-200:].mean() - 1), "vix": float(w["^VIX"].iloc[-1]),
            "vix_pct": float((w["^VIX"].iloc[-756:] <= w["^VIX"].iloc[-1]).mean()),
            "ten_year": float(w["^TNX"].iloc[-1]), "curve": float(w["^TNX"].iloc[-1] - w["^IRX"].iloc[-1])}


def news_summary(n: pd.DataFrame, now: datetime) -> dict[str, dict]:
    """Average tone per ticker over a week, with recent headlines counting more."""
    if n.empty:
        return {}
    age = (now - pd.to_datetime(n["published"], utc=True)).dt.total_seconds() / 86400
    n = n.assign(w=np.exp(-age / 3))[age <= 7]
    return {t: {"tone": float(np.average(g["tone"], weights=g["w"])), "count": int(len(g))}
            for t, g in n.groupby("ticker")}


def run() -> None:
    now = datetime.now(timezone.utc)
    p = pn.load()
    u = universe.load_universe()
    names, sectors = dict(zip(u["ticker"], u["name"])), dict(zip(u["ticker"], u["sector"]))
    caps = dict(zip(u["ticker"], u["market_cap_usd"]))
    results = json.loads((RESULTS_DIR / "backtest.json").read_text())
    logged = gr.load_log()
    n = news.load(now - timedelta(days=8))
    tones = news_summary(n, now)
    last = logged[logged["as_of"] == logged["as_of"].max()]
    raw = pn.raw_features(pn.Panel(*(x.iloc[-600:] for x in (p.ret, p.tri, p.dollar_vol, p.bench))))
    now_f = {k: v.loc[pd.Timestamp(last["as_of"].iloc[0])] for k, v in raw.items()}
    vol_cut = now_f["vol_252d"].reindex(u.loc[u["eligible"], "ticker"]).quantile(0.8)

    picks = {}
    for h in HORIZONS:
        rows = []
        for r in pick_list(last[last["horizon"] == h], names).itertuples():
            flags = []
            if now_f["vol_252d"].get(r.ticker, 0) > vol_cut:
                flags.append("Swings a lot")
            t = tones.get(r.ticker)
            if t and t["count"] >= 3 and t["tone"] < -0.25:
                flags.append("Negative news")
            rows.append({"t": r.ticker, "name": names.get(r.ticker, r.ticker), "sector": sectors.get(r.ticker, ""),
                         "cap": caps.get(r.ticker), "pct": r.pct, "drivers": json.loads(r.drivers),
                         "r21": now_f["ret_21d"].get(r.ticker), "vol": now_f["vol_252d"].get(r.ticker, np.nan) * np.sqrt(252),
                         "tone": t["tone"] if t else None, "flags": flags})
        top = last[(last["horizon"] == h) & (last["pct"] >= 0.9)].iloc[0]
        picks[h] = {"rows": rows, "p10": top["p10"], "p50": top["p50"], "p90": top["p90"], "beat": top["beat"]}

    mtime = pd.to_datetime(pd.read_parquet(max(PRICES_DIR.glob("*.parquet")))["ingested_at"]).max()
    lastbar = p.dates[-1]
    big = p.ret.iloc[-30:].stack()
    big = big[big.abs() > 0.35]
    live = [t for t in u["ticker"] if t in p.tri.columns]
    health = {
        "prices": {"through": str(lastbar.date()), "fetched": str(mtime), "tickers": len(live),
                   "missing_today": sorted(t for t in live if pd.isna(p.tri[t].iloc[-1]))},
        "news": {"headlines_7d": int(len(n)), "latest": n["first_seen"].max() if len(n) else None,
                 "tickers": len(tones)},
        "universe": {"as_of": u["as_of"].iloc[0], "members": int(len(u)), "eligible": int(u["eligible"].sum())},
        "fundamentals": {"available": FUNDAMENTALS_PATH.exists()},
        "model": {"trained": results["generated"], "data_through": results["data_through"]},
        "big_moves": [{"date": str(d.date()), "t": t, "ret": v} for (d, t), v in big.items()],
        "coverage": results["coverage"],
    }
    data = {"generated": now.isoformat(timespec="seconds"), "as_of": last["as_of"].iloc[0],
            "top_n": TOP_N, "cost_bps": COST_PER_SIDE * 1e4, "floor": MIN_MARKET_CAP_USD,
            "features": pn.FEATURES, "picks": picks, "regime": regime(),
            "backtest": results, "track": gr.grade(logged, p), "health": health,
            "news": n.sort_values("published", ascending=False).drop_duplicates("id").head(600)
                     [["ticker", "title", "link", "published", "event", "tone"]].to_dict("records")}

    weekly = p.tri.iloc[-756:].iloc[::-5].iloc[::-1]
    ranks = {k: v.reindex(live).rank(pct=True) for k, v in now_f.items()}
    stocks = {}
    for t in u.loc[u["eligible"], "ticker"]:
        if t not in p.tri.columns:
            continue
        s = weekly[t].dropna()
        mine = last[last["ticker"] == t].set_index("horizon")["pct"]
        stocks[t] = {"name": names[t], "sector": sectors[t], "cap": caps[t],
                     "d": [str(x.date()) for x in s.index], "v": [round(float(x), 2) for x in s / s.iloc[0] * 100],
                     "pct": {h: float(mine[h]) for h in mine.index},
                     "f": {k: ranks[k].get(t) for k in ranks},
                     "news": n[n["ticker"] == t].sort_values("published", ascending=False).head(12)
                              [["title", "link", "published", "event", "tone"]].to_dict("records")}
    SITE_DIR.mkdir(exist_ok=True)
    for name, obj in (("data.json", data), ("stocks.json", stocks)):
        (SITE_DIR / name).write_text(json.dumps(_clean(obj), allow_nan=False, separators=(",", ":")))
    log.info("site data written: %d stocks, %d headlines", len(stocks), len(data["news"]))
