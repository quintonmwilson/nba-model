"""Leg ladder, parlay probabilities (incl. same-game), suggestions, grading and log merging."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

import nba_parlays as npl
from nba_model import GameDist, default_ot_pmf

SIG = {"total_reg": 18.5, "margin_reg": 13.0}
ART = {"sigma": SIG, "margin_weights": None, "ot_pmf": default_ot_pmf(), "ot_rate": 0.05, "ot_mean_total": 21.0}


def _game(gid="1", spread=-5.5, total=224.5, date="2026-12-03", start="2026-12-04T00:00Z", home="BOS", away="NY"):
    return {"game_id": gid, "date": date, "start_utc": start, "home": home, "away": away,
            "spread_home": spread, "total_line": total}


def _legs(game, exp_margin=5.5, exp_total=224.5):
    r = {"exp_margin": exp_margin, "exp_total": exp_total,
         "reg_home": (exp_total - 1 + exp_margin) / 2, "reg_away": (exp_total - 1 - exp_margin) / 2}
    ga = npl.anchored_dist(ART, r, game["spread_home"], game["total_line"])
    return npl.game_legs(game, ga, npl.model_dist(ART, r)), ga


def test_ladder_is_coherent():
    legs, _ = _legs(_game())
    sp = legs[legs["market"] == "Spread"]
    home = sp[sp["side"] == "home"].set_index("line")["p"]
    away = sp[sp["side"] == "away"].set_index("line")["p"]
    for hl, p in home.items():                     # BOS +x and NY -x cover everything (.5 lines: no pushes)
        assert p + away[-hl] == pytest.approx(1.0, abs=1e-6)
    assert (home.sort_index().diff().dropna() >= -1e-12).all()   # more points never less likely (±0.5 = ML: no ties)
    tot = legs[(legs["market"] == "Total") & (legs["side"] == "under")].set_index("line")["p"]
    assert (tot.sort_index().diff().dropna() >= -1e-12).all()
    # at the posted line the anchored distribution is close to a coin flip
    assert home[-5.5] == pytest.approx(0.5, abs=0.04)
    assert (legs["line"].dropna() % 1 == 0.5).all()


def test_same_game_parlay_uses_joint_grid():
    legs, ga = _legs(_game())
    h_cover = legs[(legs["market"] == "Spread") & (legs["side"] == "home") & (legs["line"] == -5.5)]
    a_cover = legs[(legs["market"] == "Spread") & (legs["side"] == "away") & (legs["line"] == 5.5)]
    both = pd.concat([h_cover, a_cover])
    assert npl.parlay_prob(both, {"1": ga}) == pytest.approx(0.0, abs=1e-9)   # can't both cover
    assert npl.parlay_prob(both) == pytest.approx(h_cover["p"].iloc[0] * a_cover["p"].iloc[0])
    ml = legs[(legs["market"] == "Moneyline") & (legs["side"] == "home")]
    alt = legs[(legs["market"] == "Spread") & (legs["side"] == "home") & (legs["line"] == 3.5)]
    joint = npl.parlay_prob(pd.concat([ml, alt]), {"1": ga})
    assert joint == pytest.approx(ml["p"].iloc[0], abs=1e-6)   # winning implies covering +3.5


def test_suggest_one_leg_per_game_and_cap():
    frames = [_legs(_game(gid=str(i), spread=-2.5 - i, total=220.5 + i))[0] for i in range(5)]
    board = pd.concat(frames, ignore_index=True)
    s = npl.suggest(board, max_p=0.75)["2026-12-03"]
    assert set(s) == {2, 3, 4}
    four = s[4]
    assert four["game_id"].is_unique and (four["p"] <= 0.75).all()
    assert list(s[2]["label"]) == list(four["label"][:2])          # nested: the 2-leg is the top two legs
    rows = npl.parlay_rows({"2026-12-03": s})
    assert rows.groupby("parlay_id")["p_parlay"].first()["2026-12-03|3"] == pytest.approx(np.prod(s[3]["p"]))


def test_grading_and_merge():
    leg = {"market": "Spread", "side": "away", "line": 6.5}
    assert npl.grade_leg(leg, 110, 104) == "W" and npl.grade_leg(leg, 112, 104) == "L"
    assert npl.grade_leg({"market": "Total", "side": "under", "line": 214.5}, 100, 110) == "W"
    assert npl.parlay_status(["W", "pending"]) == "pending"
    assert npl.parlay_status(["W", "L", "pending"]) == "L"
    assert npl.parlay_status(["W", "P"]) == "W"          # a push with the rest winning is a win
    assert npl.parlay_status(["P", "P"]) == "W"          # graded win or fail only
    assert npl.parlay_status(["P", "L"]) == "L"

    frames = [_legs(_game(gid=str(i), start=f"2026-12-04T0{i}:00Z"))[0] for i in range(3)]
    rows = npl.parlay_rows(npl.suggest(pd.concat(frames, ignore_index=True)))
    graded = npl.grade_parlays(rows, pd.DataFrame({"home_score": [120], "away_score": [100]}, index=["0"]))
    assert (graded.loc[graded["game_id"] == "0", "leg_status"] != "pending").all()

    before = datetime(2026, 12, 3, 12, tzinfo=timezone.utc)
    new = rows.assign(label=rows["label"] + " (new)")
    assert (npl.merge_parlays(rows, new, now=before)["label"].str.endswith("(new)")).all()   # not started: replaced
    after = datetime(2026, 12, 4, 1, 30, tzinfo=timezone.utc)                                # game 0 has tipped
    merged = npl.merge_parlays(rows, new, now=after)
    assert not merged["label"].str.endswith("(new)").any()                                    # locked: kept


def test_hard_rock_ladder_limits_lines_and_prices():
    game = _game()
    game["lines"] = {"spread_home_price": -110, "spread_away_price": -110, "total_over_price": -112,
                     "total_under_price": -108, "ml_home": -230, "ml_away": 190,
                     "alt_spreads": [{"side": "home", "point": -1.5, "price": -175},
                                     {"side": "away", "point": 9.5, "price": -320}],
                     "alt_totals": [{"side": "under", "point": 232.5, "price": -250},
                                    {"side": "over", "point": 216.5, "price": -270}]}
    legs, _ = _legs(game)
    sp = legs[legs["market"] == "Spread"]
    assert set(zip(sp["side"], sp["line"])) == {("home", -5.5), ("away", 5.5), ("home", -1.5), ("away", 9.5)}
    tot = legs[legs["market"] == "Total"]
    assert set(tot["line"]) == {224.5, 232.5, 216.5}              # nothing deeper than Hard Rock posts
    assert legs.set_index("label").loc["NY +9.5", "price"] == -320
    assert legs["hard_rock_ladder"].all()
    rows = npl.parlay_rows({"2026-12-03": {2: legs[legs["label"].isin(["NY +9.5", "BOS ML"])]}})
    assert rows["book_parlay_dec"].iloc[0] == pytest.approx((1 + 100 / 320) * (1 + 100 / 230))


def test_fallback_range_and_offered_only_suggestions():
    plain, _ = _legs(_game(gid="2"))
    tot = plain[plain["market"] == "Total"]["line"]
    assert tot.max() - 224.5 <= npl.TOTAL_ALT + 0.5 and 224.5 - tot.min() <= npl.TOTAL_ALT + 0.5
    assert plain.loc[plain["alt"], "price"].isna().all()
    laddered = _game(gid="1")
    laddered["lines"] = {"alt_totals": [{"side": "under", "point": 236.5, "price": -300}]}
    board = pd.concat([_legs(laddered)[0], plain], ignore_index=True)
    best = npl.best_legs(board, max_p=0.9)
    other = best[best["game_id"] == "2"]
    assert (~other["alt"]).all()                       # no made-up alternates once a ladder is loaded


def test_parse_hard_rock_alts():
    import nba_odds
    ev = {"home_team": "Boston Celtics", "away_team": "New York Knicks", "bookmakers": [
        {"key": "draftkings", "markets": [{"key": "alternate_totals", "outcomes": [
            {"name": "Over", "point": 200.5, "price": -900}]}]},
        {"key": "hardrockbet", "markets": [
            {"key": "alternate_spreads", "outcomes": [{"name": "New York Knicks", "point": 10.5, "price": -300},
                                                      {"name": "Boston Celtics", "point": -2.5, "price": -160}]},
            {"key": "alternate_totals", "outcomes": [{"name": "Under", "point": 235.5, "price": -280}]}]}]}
    a = nba_odds.parse_alts(ev)
    assert a["alt_book"] == "hardrockbet"
    assert {"side": "away", "point": 10.5, "price": -300} in a["alt_spreads"]
    assert a["alt_totals"] == [{"side": "under", "point": 235.5, "price": -280}]
