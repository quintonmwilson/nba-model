"""
backtest_parlays.py
--------------------
Replays the leg board and the suggested parlays on every settled game in model/prediction_log.csv:
  * leg calibration - legs rated X % should win about X % (every leg on every ladder)
  * suggested 2/3/4-leg parlays per night at several leg-strength caps: expected vs actual hit rate
Uses the logged pre-game projections (with that day's injury news), the posted spread and total, the current
artifact's score spreads, and each day's scoring-level correction from games finished before it.

  python backtest_parlays.py            # ~2-3 min
  python backtest_parlays.py --weight 0  # model weight in the leg probabilities (default nba_parlays.MODEL_WEIGHT)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import nba_model as M  # noqa: E402
import nba_parlays as NP  # noqa: E402


def board_for_log(art, log, r, weight):
    lv = {d: M.level_correction(r, d)["total"] for d in log["date"].unique()}
    frames = []
    for g in log.itertuples():
        x = lv[g.date]
        rr = {"exp_margin": g.exp_margin, "exp_total": g.exp_total + x,
              "reg_home": g.reg_home + x / 2, "reg_away": g.reg_away + x / 2}
        game = {"game_id": str(g.game_id), "date": g.date, "start_utc": g.start_utc, "home": g.home,
                "away": g.away, "spread_home": g.spread_home, "total_line": g.total_line}
        b = NP.game_legs(game, NP.anchored_dist(art, rr, g.spread_home, g.total_line, weight), NP.model_dist(art, rr))
        b["st"] = [NP.grade_leg(l, g.home_score, g.away_score) for _, l in b.iterrows()]
        frames.append(b)
    b = pd.concat(frames, ignore_index=True)
    return b.assign(won=(b["st"] == "W").astype(float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weight", type=float, default=NP.MODEL_WEIGHT)
    a = ap.parse_args()
    art = M.load_artifact(ROOT / "model" / "model_artifact.json")
    m = art["meta"]
    D = M.load_data(ROOT / "data", log=lambda *x: None)
    r = M.project_window(D, pd.Timestamp("2025-10-01"), pd.Timestamp.today().normalize() + pd.Timedelta(days=1),
                         dict(half_life_days=m["half_life_days"], prior_games=m["prior_games"],
                              carryover=m["carryover"], travel=m.get("travel", 0)))
    log = pd.read_csv(ROOT / "model" / "prediction_log.csv", dtype={"game_id": str}).drop_duplicates("game_id", keep="last")
    log = log.dropna(subset=["home_score", "spread_home", "total_line", "reg_home"]).sort_values("date")
    b = board_for_log(art, log, r, a.weight)
    print(f"{len(log)} settled games, {log['date'].min()} to {log['date'].max()} | model weight {a.weight:.2f}\n")

    x = b[(b["st"] != "P") & b["p"].between(0.55, 0.92)]
    cal = x.assign(band=pd.cut(x["p"], [.55, .65, .75, .85, .92])).groupby(["market", "band"], observed=True).agg(
        legs=("won", "size"), said=("p", "mean"), won=("won", "mean")).round(3)
    print("Leg calibration\n" + cal.to_string() + "\n")

    rows = []
    for cap in (0.70, 0.75, 0.80, 0.85):
        for k in NP.PARLAY_SIZES:
            said, hit = [], []
            for _, day in b.groupby("date"):
                legs = NP.best_legs(day, cap).head(k)
                if len(legs) < k:
                    continue
                said.append(legs["p"].prod())
                hit.append(float(NP.parlay_status(legs["st"]) == "W"))
            rows.append({"leg cap": cap, "legs": k, "nights": len(said), "expected hit": np.mean(said) if said else np.nan,
                         "actual hit": np.mean(hit) if hit else np.nan})
    print("Suggested parlays\n" + pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
