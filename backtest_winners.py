"""
backtest_winners.py
--------------------
Who picks winners best this season? Scores every settled game in model/prediction_log.csv three ways on the same
games: the logged projections, the player blend (nba_players.py) and the sportsbook favorite. The blend weights
and score spread are fitted on EARLIER seasons only, and injuries come from that day's saved injury list.
Then builds each night's 2-, 3- and 4-leg parlays with different weights on the model.

  python backtest_winners.py          # ~1 min
"""
from pathlib import Path

import numpy as np
import pandas as pd

import nba_availability as nav
import nba_model as M
import nba_parlays as NP
import nba_players as npm
from nba_common import season_of

ROOT = Path(__file__).resolve().parent


def implied(us):
    us = np.asarray(us, float)
    return np.where(us > 0, 100, -us) / (np.abs(us) + 100)


def load():
    D = M.load_data(ROOT / "data", log=lambda *a: None)
    fin, last = D["fin"], D["fin"]["game_date"].max()
    season = season_of(last)
    first_test = sorted(fin["season"].astype(int).unique())[1]        # the first season has nothing before it
    start = fin.loc[fin["season"].astype(int) == first_test, "game_date"].min()
    r = M.project_window(D, start, last + pd.Timedelta(days=1), dict(
        half_life_days=M.DEFAULT_HALF_LIFE, prior_games=M.DEFAULT_PRIOR_GAMES, carryover=M.DEFAULT_CARRYOVER,
        travel=M.DEFAULT_TRAVEL), refit_days=7, game_types=(2,))
    S = npm.prepare(D, nav.build(fin, D["players"]))                  # default play rates: nothing fitted on this season
    r = npm.add_margin(r, npm.walk(S, start, last + pd.Timedelta(days=1), game_types=(2,)))
    past = r[r["season"].astype(int) < season]
    blend = npm.fit_blend(past)
    sig, mw = M.calibrate(npm.apply_blend(past, blend))
    now = M.with_level(npm.apply_blend(r[r["season"].astype(int) == season], blend))
    now["p_new"] = M.p_home_win_fast(now["mu_m"].values, sig["margin_reg"], mw, D["home_ot_win"])
    log = pd.read_csv(ROOT / "model" / "prediction_log.csv", dtype={"game_id": str}).drop_duplicates("game_id", keep="last")
    log = log.dropna(subset=["home_score", "ml_home", "ml_away", "spread_home", "total_line", "reg_home"])
    log = log.merge(now.assign(game_id=now["game_id"].astype(str))[["game_id", "mu_m", "mu_tot", "level", "p_new"]], on="game_id")
    h, a = implied(log["ml_home"]), implied(log["ml_away"])
    log["p_book"], log["won"] = h / (h + a), (log["home_score"] > log["away_score"]).astype(float)
    return D, log.sort_values(["date", "game_id"]).reset_index(drop=True), blend


def parlays(art, log, weight, cap):
    """Hit rate by size: legs chosen as the app does, with `weight` on the model."""
    hits = {k: [] for k in NP.PARLAY_SIZES}
    for _, day in log.groupby("date"):
        boards = []
        for g in day.itertuples():
            tot = g.mu_tot + g.level
            rr = {"exp_margin": g.mu_m, "exp_total": tot + NP._ot_extra(art), "reg_home": (tot + g.mu_m) / 2,
                  "reg_away": (tot - g.mu_m) / 2}
            b = NP.game_legs({"game_id": g.game_id, "date": g.date, "start_utc": g.start_utc, "home": g.home, "away": g.away,
                              "spread_home": g.spread_home, "total_line": g.total_line},
                             NP.anchored_dist(art, rr, g.spread_home, g.total_line, weight), NP.model_dist(art, rr))
            b["st"] = [NP.grade_leg(l, g.home_score, g.away_score) for _, l in b.iterrows()]
            boards.append(b)
        best = NP.best_legs(pd.concat(boards, ignore_index=True), cap)
        for k in hits:
            if len(best) >= k:
                hits[k].append(NP.parlay_status(best.head(k)["st"]) == "W")
    return {f"{k} legs": f"{np.mean(v):.0%} of {len(v)}" for k, v in hits.items()}


def main():
    D, log, blend = load()
    print(f"{len(log)} settled games, {log['date'].min()} to {log['date'].max()} | blend {blend['team']:.2f} team + "
          f"{blend['player']:.2f} players (fitted on {blend['n_fit']:,} earlier games)\n")
    rows = []
    for name, p in (("logged model", log["p_home_win"]), ("team + players", log["p_new"]), ("sportsbook", log["p_book"]),
                    ("50/50 players + book", (log["p_new"] + log["p_book"]) / 2)):
        pick = np.maximum(p, 1 - p)
        ok = (p > 0.5) == (log["won"] == 1)
        d = log.assign(pick=pick, ok=ok).sort_values(["date", "pick"], ascending=[True, False])
        top = {k: d.groupby("date").head(k).groupby("date")["ok"].agg(["all", "size"]) for k in (1, 2, 3)}
        rows.append({"picks from": name, "winners": f"{ok.mean():.1%}", "Brier": round(float(((p - log["won"]) ** 2).mean()), 4),
                     **{f"top {k} all win": f"{t.loc[t['size'] == k, 'all'].mean():.0%}" for k, t in top.items()}})
    print(pd.DataFrame(rows).to_string(index=False))
    fav = (log["p_book"] > 0.5) == (log["won"] == 1)
    for name, p in (("logged model", log["p_home_win"]), ("team + players", log["p_new"])):
        agree = (p > 0.5) == (log["p_book"] > 0.5)
        print(f"{name}: agrees with the favorite in {agree.sum()} games (favorite won {fav[agree].mean():.1%}), "
              f"disagrees in {(~agree).sum()} (favorite won {fav[~agree].mean():.1%})")
    art = M.load_artifact(ROOT / "model" / "model_artifact.json")
    print("\nParlays (legs up to 80 %)")
    print(pd.DataFrame([{"model weight": w, **parlays(art, log, w, NP.LEG_MAX_PROB)}
                        for w in (0.0, 0.1, 0.25, 0.5, 1.0)]).to_string(index=False))


if __name__ == "__main__":
    main()
