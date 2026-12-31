"""Walk-forward evaluation, model choice, and fitting of the live models.

The selection rule is fixed in advance: among the candidates, take the one with
the highest IC t-statistic in the development years. The later years are only
used to report how that choice held up. Hyperparameters were set once, by hand,
and never tuned against results.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import backtest as bt
from . import panel as pn
from . import universe
from .config import HORIZONS, MODELS_DIR, REBALANCE_DAYS, RESULTS_DIR

log = logging.getLogger(__name__)

SAMPLE_EVERY = 5
FIRST_TEST_YEAR = 2015
HOLDOUT_START = pd.Timestamp("2023-01-01")
LGB_PARAMS = dict(objective="regression", learning_rate=0.03, num_leaves=15, min_data_in_leaf=500,
                  feature_fraction=0.6, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0,
                  verbosity=-1, seed=7, deterministic=True, force_row_wise=True)
LGB_ROUNDS = 300
RIDGE_PENALTY = 0.01  # relative to the number of rows
BASELINES = {"momentum": ("mom_12_1", 1), "reversal": ("ret_21d", -1), "low_vol": ("vol_252d", -1)}
LABELS = {"lgbm": "Gradient-boosted trees", "ridge": "Linear model", "momentum": "12-month momentum rule",
          "reversal": "1-month reversal rule", "low_vol": "Low-volatility rule"}


def fit_ridge(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    A = X.T @ X + RIDGE_PENALTY * len(X) * np.eye(X.shape[1])
    return np.linalg.solve(A.astype("float64"), (X.T @ y).astype("float64"))


def fit_lgbm(X: np.ndarray, y: np.ndarray) -> lgb.Booster:
    return lgb.train(LGB_PARAMS, lgb.Dataset(X, y, feature_name=list(pn.FEATURES)), LGB_ROUNDS)


class Cube:
    """Ranked features as one dates x tickers x features array."""

    def __init__(self, feats: dict[str, pd.DataFrame], ok: pd.DataFrame):
        self.dates, self.tickers = ok.index, ok.columns
        self.x = np.stack([feats[k].to_numpy() for k in pn.FEATURES], axis=2)
        self.ok = ok.to_numpy()

    def rows(self, positions: np.ndarray, target: np.ndarray | None = None):
        mask = self.ok[positions]
        if target is not None:
            mask = mask & np.isfinite(target[positions])
        return self.x[positions][mask], (None if target is None else target[positions][mask]), mask


def training_positions(n: int, h: int, test_start: int) -> np.ndarray:
    """Weekly sample rows whose label window closes strictly before test_start."""
    p = np.arange(0, n, SAMPLE_EVERY)
    return p[p + 1 + h < test_start]


def rank_target(fwd: pd.DataFrame, ok: pd.DataFrame) -> np.ndarray:
    return (fwd.where(ok).rank(axis=1, pct=True) - 0.5).to_numpy("float32")


def walk_forward(cube: Cube, target: np.ndarray, h: int, step: int) -> dict[str, pd.DataFrame]:
    """Scores for each candidate, each year predicted by models trained only on earlier labels."""
    n, dates = len(cube.dates), cube.dates
    first = int(np.argmax(dates.year >= FIRST_TEST_YEAR))
    want = np.array([p for p in range(first, n) if (p - first) % SAMPLE_EVERY == 0 or (p - first) % step == 0])
    out = {k: np.full((len(want), len(cube.tickers)), np.nan) for k in ["lgbm", "ridge"]}
    for year in range(FIRST_TEST_YEAR, dates[-1].year + 1):
        start = int(np.argmax(dates.year >= year))
        sel = np.flatnonzero(dates.year[want] == year)
        if not len(sel):
            continue
        X, y, _ = cube.rows(training_positions(n, h, start), target)
        Xt, _, mask = cube.rows(want[sel])
        for name, pred in (("lgbm", fit_lgbm(X, y).predict(Xt)), ("ridge", Xt @ fit_ridge(X, y))):
            block = np.full(mask.shape, np.nan)
            block[mask] = pred
            out[name][sel] = block
    res = {k: pd.DataFrame(v, index=dates[want], columns=cube.tickers) for k, v in out.items()}
    names = list(pn.FEATURES)
    for k, (f, sign) in BASELINES.items():
        res[k] = pd.DataFrame(np.where(cube.ok[want], sign * cube.x[want][:, :, names.index(f)], np.nan),
                              index=dates[want], columns=cube.tickers)
    return res


def evaluate(scores: dict[str, pd.DataFrame], p: pn.Panel, fwd: pd.DataFrame, ok: pd.DataFrame,
             h: int, step: int) -> tuple[dict, dict]:
    ew = p.ret.where(ok.shift(1, fill_value=False)).mean(axis=1)
    stats, curves = {}, {}
    for name, s in scores.items():
        weekly = s.iloc[[i for i, q in enumerate(p.dates.get_indexer(s.index) - p.dates.get_loc(s.index[0]))
                         if q % SAMPLE_EVERY == 0]]
        f = fwd.reindex(weekly.index)
        ic = bt.information_coefficient(weekly, f)
        sim = bt.simulate(s, p.ret, h, step)
        ex = f.sub(f.where(ok.reindex(f.index)).mean(axis=1), axis=0)
        top = weekly.rank(axis=1, ascending=False) <= bt.TOP_N
        beat = (ex > 0).where(top & ex.notna())
        stats[name] = {}
        for seg, lo, hi in (("development", pd.Timestamp("2000"), HOLDOUT_START),
                            ("holdout", HOLDOUT_START, pd.Timestamp("2100")),
                            ("all", pd.Timestamp("2000"), pd.Timestamp("2100"))):
            c = ic[(ic.index >= lo) & (ic.index < hi)]
            d = sim[(sim.index >= lo) & (sim.index < hi)]
            b = beat[(beat.index >= lo) & (beat.index < hi)]
            stats[name][seg] = {
                "ic": float(c.mean()), "ic_t": bt.newey_west_t(c.to_numpy(), int(np.ceil(h / SAMPLE_EVERY))),
                "hit_rate": float(np.nanmean(b.to_numpy(dtype="float64"))),
                "annual_turnover": float(d["turnover"].mean() * 252),
                **bt.summarize(d["net"], ew, lag=21),
                "spy_return": float((1 + p.bench.reindex(d.index)).prod() ** (252 / len(d)) - 1),
            }
        curves[name] = sim["net"]
    curves["equal_weight"], curves["spy"] = ew, p.bench
    return stats, curves


def verdict(stats: dict, chosen: str) -> dict:
    """'edge' needs all three checks in the holdout years."""
    s = stats[chosen]["holdout"]
    rivals = [stats[k]["holdout"]["excess"] for k in BASELINES if k != chosen]
    checks = {
        "Ranking skill is statistically clear (t above 2)": bool(s["ic_t"] > 2),
        "Top 20 beat the average large stock after costs": bool(s["excess"] > 0),
        "Beat every simple rule after costs": bool(s["excess"] > max(rivals)),
    }
    return {"edge": all(checks.values()), "checks": checks}


def monthly(curves: dict[str, pd.Series], start: pd.Timestamp) -> dict:
    df = pd.DataFrame(curves)
    df = df[df.index >= start].fillna(0)
    c = (1 + df).cumprod().resample("ME").last()
    return {"dates": [d.strftime("%Y-%m") for d in c.index],
            **{k: [round(float(v), 4) for v in c[k]] for k in c}}


def coverage(p: pn.Panel, membership: pd.DataFrame) -> list[dict]:
    """How much of the true index we have prices for. The gap is remaining survivorship bias."""
    out = []
    for y in range(FIRST_TEST_YEAR, p.dates[-1].year + 1):
        d = p.dates[p.dates.year == y][0]
        m = membership[(membership["start"] <= d) & (membership["end"] > d)]["ticker"].unique()
        priced = p.tri.loc[d].reindex(m).notna().sum()
        out.append({"year": y, "members": int(len(m)), "priced": int(priced)})
    return out


def run() -> None:
    p = pn.load()
    membership = universe.load_membership()
    ok = pn.tradable(p, universe.member_mask(membership, p.dates, list(p.ret.columns)))
    cube = Cube(pn.ranked_features(pn.raw_features(p), ok), ok)
    version = datetime.now(timezone.utc).strftime("%Y%m%d")
    results = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "data_through": str(p.dates[-1].date()), "holdout_start": str(HOLDOUT_START.date()),
               "labels": LABELS, "coverage": coverage(p, membership), "horizons": {}}
    meta = {"version": version, "features": list(pn.FEATURES), "horizons": {}}
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for name, h in HORIZONS.items():
        step = REBALANCE_DAYS[name]
        fwd = pn.forward_returns(p, h)
        target = rank_target(fwd, ok)
        scores = walk_forward(cube, target, h, step)
        stats, curves = evaluate(scores, p, fwd, ok, h, step)
        chosen = max(stats, key=lambda k: stats[k]["development"]["ic_t"])
        v = verdict(stats, chosen)
        ex = fwd.sub(fwd.where(ok).mean(axis=1), axis=0).where(ok)
        calib = bt.calibration(scores[chosen], ex)
        start = max(c.index[0] for k, c in curves.items() if k in stats)
        results["horizons"][name] = {"days": h, "chosen": chosen, "verdict": v, "stats": stats,
                                     "calibration": calib, "curves": monthly(curves, start)}

        X, y, _ = cube.rows(training_positions(len(p.dates), h, len(p.dates)), target)
        entry = {"kind": chosen, "edge": v["edge"], "calibration": calib, "rows": int(len(X))}
        if chosen == "lgbm":
            text = fit_lgbm(X, y).model_to_string()
            entry["file"] = f"{version}-{name}.txt"
            (MODELS_DIR / entry["file"]).write_text(text)
            entry["sha"] = hashlib.sha256(text.encode()).hexdigest()[:12]
        elif chosen == "ridge":
            entry["coef"] = [float(c) for c in fit_ridge(X, y)]
        meta["horizons"][name] = entry
        for k in stats:
            a, b = stats[k]["development"], stats[k]["holdout"]
            log.info("%s %-9s dev IC %.4f (t %.1f) excess %+.1f%% | holdout IC %.4f (t %.1f) excess %+.1f%% (t %.1f)%s",
                     name, k, a["ic"], a["ic_t"], 100 * a["excess"], b["ic"], b["ic_t"], 100 * b["excess"],
                     b["excess_t"], "  <- chosen" if k == chosen else "")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "backtest.json").write_text(json.dumps(results, allow_nan=True).replace("NaN", "null"))
    (MODELS_DIR / "current.json").write_text(json.dumps(meta, indent=1))
