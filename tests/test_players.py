import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nba_model as nm  # noqa: E402
import nba_players as npm  # noqa: E402
from synthetic import make_league  # noqa: E402


@pytest.fixture(scope="module")
def league(tmp_path_factory):
    d = tmp_path_factory.mktemp("league")
    make_league(d)
    return d


def test_walk_never_uses_the_games_it_predicts(league):
    """Changing results from a date on must not change any prediction made on that date or earlier."""
    D = nm.load_data(league, log=lambda *a: None)
    cut = D["fin"]["game_date"].max() - pd.Timedelta(days=20)
    start = cut - pd.Timedelta(days=30)
    a = npm.walk(npm.prepare(D), start, cut + pd.Timedelta(days=1), refit_days=1)
    late = D["fin"]["game_date"] >= cut
    assert late.any()
    D["fin"].loc[late, "home_reg"] += 40
    pl = D["players"]
    late_ids = set(D["fin"].loc[late, "game_id"].astype(str))
    # regulars only: fringe players set one league-wide constant (replacement level) that uses the whole file
    regular = pl[pl["minutes"] > 0].groupby("player_id")["minutes"].mean().loc[lambda m: m >= 12].index
    pl.loc[pl["game_id"].astype(str).isin(late_ids) & pl["player_id"].isin(regular), "pts"] = 60
    b = npm.walk(npm.prepare(D), start, cut + pd.Timedelta(days=1), refit_days=1)
    assert a.notna().sum() > 50
    pd.testing.assert_series_equal(a, b)


def test_player_model_beats_team_ratings_when_players_drive_results(league):
    pm = nm.walk_forward(league, log=lambda *a: None)["player_model"]
    assert pm["margin_mae"] < pm["team_only_same_games"]["margin_mae"]
    assert pm["win_brier"] < pm["team_only_same_games"]["win_brier"]


def test_live_margin_falls_back_without_the_player_model(league, monkeypatch):
    on = nm.Predictor(nm.train_artifact(league, as_of="2026-03-25", log=lambda *a: None))
    assert on.uses_players("BOS", "NY")
    r = on.predict_game("BOS", "NY")
    assert np.isfinite(r["exp_margin"]) and r["exp_h1_home"] > 0
    off = dict(on.art)
    off.pop("player_model")                                  # a model file from before this feature
    old = nm.Predictor(off)
    assert not old.uses_players("BOS", "NY")
    q = old.predict_game("BOS", "NY")
    assert abs(r["reg_home"] + r["reg_away"] - q["reg_home"] - q["reg_away"]) < 1e-6    # totals don't change
    monkeypatch.setattr(nm, "USE_PLAYER_MODEL", False)
    assert not nm.train_artifact(league, as_of="2026-03-25", log=lambda *a: None)["player_model"]["on"]


def test_strength_moves_minutes_to_teammates():
    ps = [{"player_id": str(i), "r": 10.0 if i == 0 else 2.0, "um": 30.0, "base": 30.0, "p_play": 1.0} for i in range(8)]
    full, out = npm.strength(ps), npm.strength(ps, {"0": "sits"})
    assert full == pytest.approx((10 + 7 * 2) * 30 / 48)
    assert out == pytest.approx(2.0 * 240 / 48)                # 210 minutes left, rescaled to 240
    assert npm.strength(ps, usual=True) == pytest.approx(full)
