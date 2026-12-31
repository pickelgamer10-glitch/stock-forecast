"""Tests that would fail if any part of the pipeline could see the future."""

import json

import numpy as np
import pandas as pd
import pytest

from stockforecast import backtest as bt
from stockforecast import panel as pn
from stockforecast import predict as pr
from stockforecast import train as tr


def make_panel(n=700, k=60, seed=0, ret=None):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=n)
    r = rng.normal(0, 0.02, (n, k)) if ret is None else ret
    long = pd.DataFrame({
        "date": np.repeat(dates, k), "ticker": np.tile([f"T{i:02d}" for i in range(k)], n),
        "close": 50.0, "volume": rng.uniform(1e6, 2e6, n * k), "ret": r.ravel()})
    return long, pd.Series(r.mean(axis=1), index=dates)


def test_features_do_not_change_when_the_future_changes():
    long, bench = make_panel()
    p = pn.build(long, bench)
    cut = p.dates[500]
    tampered = long.copy()
    later = tampered["date"] > cut
    tampered.loc[later, "ret"] = 0.5
    tampered.loc[later, "volume"] = 1.0
    bench2 = bench.copy()
    bench2[bench2.index > cut] = -0.3
    q = pn.build(tampered, bench2)
    a, b = pn.raw_features(p), pn.raw_features(q)
    for name in pn.FEATURES:
        pd.testing.assert_frame_equal(a[name].loc[:cut], b[name].loc[:cut], obj=name)


def test_forward_return_skips_the_day_after_the_signal():
    r = np.zeros((300, 3))
    r[101, 0] = 0.10   # the day after a signal on row 100: must not be captured
    r[102, 1] = 0.20   # first day actually held
    r[107, 2] = 0.30   # first day after a 5-day hold ends
    p = pn.build(*make_panel(300, 3, ret=r))
    assert pn.forward_returns(p, 5).iloc[100].tolist() == pytest.approx([0.0, 0.20, 0.0])


def test_unfinished_windows_have_no_label():
    p = pn.build(*make_panel(300, 3))
    f = pn.forward_returns(p, 5)
    assert f.iloc[-6:].isna().all().all()
    assert f.iloc[-7].notna().all()


def test_delisted_stock_keeps_its_label():
    long, bench = make_panel(300, 3, ret=np.full((300, 3), 0.01))
    long = long[~((long["ticker"] == "T00") & (long["date"] > bench.index[103]))]
    f = pn.forward_returns(pn.build(long, bench), 5)
    assert f.iloc[100, 0] == pytest.approx(1.01 ** 2 - 1)


def test_training_labels_close_before_the_test_period():
    for h in (5, 21, 252):
        pos = tr.training_positions(2000, h, 1000)
        assert pos.max() + 1 + h < 1000


def test_simulation_earns_the_same_window_as_the_label():
    r = np.zeros((300, 60))
    r[102:107, 0] = 0.01
    p = pn.build(*make_panel(300, 60, ret=r))
    score = pd.DataFrame(-1.0, index=[p.dates[100]], columns=p.ret.columns)
    score.iloc[0, 0] = 1.0
    out = bt.simulate(score, p.ret, 5, 5, top_n=1, cost=0.0)
    assert (1 + out["gross"]).prod() - 1 == pytest.approx(pn.forward_returns(p, 5).iloc[100, 0], rel=1e-5)


def test_costs_are_charged_on_entry_and_exit():
    p = pn.build(*make_panel(300, 60, ret=np.zeros((300, 60))))
    score = pd.DataFrame(np.arange(60.0)[None, :], index=[p.dates[100]], columns=p.ret.columns)
    assert bt.simulate(score, p.ret, 5, 5, top_n=20, cost=0.001)["net"].sum() == pytest.approx(-0.002)


def test_random_data_shows_no_skill():
    """On pure noise the whole walk-forward must find nothing. Leakage would show up here."""
    long, bench = make_panel(1500, 80, seed=3)
    p = pn.build(long, bench)
    ok = pn.tradable(p, pd.DataFrame(True, index=p.dates, columns=p.ret.columns))
    cube = tr.Cube(pn.ranked_features(pn.raw_features(p), ok), ok)
    fwd = pn.forward_returns(p, 5)
    old = tr.FIRST_TEST_YEAR
    tr.FIRST_TEST_YEAR = 2018
    try:
        scores = tr.walk_forward(cube, tr.rank_target(fwd, ok), 5, 5)
    finally:
        tr.FIRST_TEST_YEAR = old
    for name in ("lgbm", "ridge"):
        ic = bt.information_coefficient(scores[name], fwd.reindex(scores[name].index))
        assert len(ic) > 50 and abs(bt.newey_west_t(ic.to_numpy(), 1)) < 3


def test_live_scores_match_a_full_history_computation():
    long, bench = make_panel(900, 60, seed=5)
    p = pn.build(long, bench)
    members = pd.DataFrame(True, index=p.dates, columns=p.ret.columns)
    names = list(pn.FEATURES)
    calib = [dict(bin=i, p10=0, p50=0, p90=0, beat=.5) for i in range(10)]
    e = {"kind": "ridge", "coef": list(np.linspace(-1, 1, len(names))), "calibration": calib}
    meta = {"version": "t", "features": names, "horizons": {h: e for h in ("7d", "30d", "1y")}}
    out = pr.forecast(p, members, set(p.ret.columns), meta, row=850)
    ok = pn.tradable(p, members)
    feats = pn.ranked_features(pn.raw_features(p), ok)
    want = sum(c * feats[k].iloc[850].astype(float) for c, k in zip(e["coef"], names))
    got = out[out["horizon"] == "7d"].set_index("ticker")["score"]
    np.testing.assert_allclose(got, want[got.index], atol=1e-5)
    assert len(json.loads(out["drivers"].iloc[0])) == 3


def test_todays_unfinished_bar_is_ignored():
    d = pd.DatetimeIndex(["2026-12-28", "2026-12-29"])
    assert pr.last_complete_row(d, pd.Timestamp("2026-12-29 18:00").to_pydatetime()) == 0
    assert pr.last_complete_row(d, pd.Timestamp("2026-12-29 22:00").to_pydatetime()) == 1


def test_track_record_ignores_forecasts_logged_after_their_entry_price():
    from stockforecast.grade import on_time
    assert on_time("2026-12-29", "2026-12-30T10:00:00+00:00")
    assert on_time("2026-12-24", "2026-12-25T10:00:00+00:00")
    assert not on_time("2026-12-29", "2026-12-31T01:24:00+00:00")


def test_grading_counts_only_finished_forecasts():
    from stockforecast.grade import grade
    long, bench = make_panel(400, 60, seed=1)
    p = pn.build(long, bench)
    fwd = pn.forward_returns(p, 5)
    rows = []
    for i in (300, 398):
        d = p.dates[i]
        rows.append(pd.DataFrame({"as_of": str(d.date()), "horizon": "7d", "ticker": p.ret.columns,
                                  "score": fwd.iloc[300].to_numpy(), "eligible": True, "beat": 0.5,
                                  "logged_at": f"{d.date()}T22:00:00+00:00"}))
    a, b = grade(pd.concat(rows), p)
    assert a["graded"] and a["ic"] == pytest.approx(1.0) and a["pick_excess"] > 0
    assert not b["graded"]
