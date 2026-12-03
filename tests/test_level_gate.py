"""Scoring-level correction, market gate and the gate's effect on selections."""
import numpy as np
import pandas as pd
import pytest

import nba_model as nm
import nba_picks


def _oos(n=400, bias=4.0, start="2026-10-21", line_noise=6.0, model_noise=12.0, seed=1):
    """Fake out-of-sample projections: the model runs `bias` points high on totals."""
    rng = np.random.default_rng(seed)
    d = pd.Timestamp(start) + pd.to_timedelta(np.arange(n) // 8, unit="D")
    true_tot, true_m = 224 + rng.normal(0, 8, n), rng.normal(0, 6, n)
    act_tot = true_tot + rng.normal(0, 17, n)
    act_m = np.round(true_m + rng.normal(0, 12, n))
    hs = np.round((act_tot + act_m) / 2)
    return pd.DataFrame({
        "game_date": d, "season": 2027, "game_type": 2,
        "mu_tot": true_tot + bias + rng.normal(0, model_noise, n), "act_tot_reg": act_tot,
        "mu_m": true_m + rng.normal(0, model_noise / 2, n), "home_score": hs, "away_score": hs - act_m,
        "total_line": np.round(true_tot + rng.normal(0, line_noise / 3, n)) + 0.5,
        "spread_home": -np.round(true_m + rng.normal(0, line_noise / 3, n)) - 0.5,
        "ml_home": -150.0, "ml_away": 130.0})


def test_level_correction_is_causal_and_shrunk():
    r = _oos(bias=4.0)
    as_of = r["game_date"].iloc[200]
    lv = nm.level_correction(r, as_of)
    assert lv["n"] == int((r["game_date"] < as_of).sum())
    assert -5.5 < lv["total"] < -1.5                          # pulls the total down, shrunk toward 0
    later = r.copy()
    later.loc[later["game_date"] >= as_of, "act_tot_reg"] += 100   # future games must not matter
    assert nm.level_correction(later, as_of)["total"] == pytest.approx(lv["total"])
    assert nm.level_correction(r, r["game_date"].min())["total"] == 0.0
    other = r.assign(season=2026)                            # last season's misses don't carry over
    assert nm.level_correction(other, as_of)["n"] == 0


def test_market_gate_closes_when_line_is_better():
    r = nm.with_level(_oos(model_noise=12.0, line_noise=3.0))
    sig, mw = {"margin_reg": 13.0}, None
    g = nm.market_gate(r, r["game_date"].max() + pd.Timedelta(days=1), sig, mw, 0.5, 0.0)
    assert not g["Total"]["open"] and not g["Spread"]["open"]
    assert g["Team Total"]["follows"] == "Total" and g["1H Total"]["open"] == g["Total"]["open"]
    few = nm.market_gate(r.head(50), r["game_date"].max() + pd.Timedelta(days=1), sig, mw, 0.5, 0.0)
    assert not few["Total"]["open"] and few["Total"]["n"] == 50     # not enough evidence -> closed


def test_market_gate_opens_when_model_is_better():
    r = nm.with_level(_oos(bias=0.0, model_noise=0.5, line_noise=30.0))
    g = nm.market_gate(r, r["game_date"].max() + pd.Timedelta(days=1), {"margin_reg": 13.0}, None, 0.5, 0.0)
    assert g["Total"]["open"] and g["Spread"]["open"]


def test_market_open_defaults():
    assert nba_picks.market_open({}, "Total")                  # old artifact: no gate -> open
    art = {"market_gate": {"Total": {"open": False}}}
    assert not nba_picks.market_open(art, "Total")
    assert nba_picks.market_open(art, "Live 2H Total")
