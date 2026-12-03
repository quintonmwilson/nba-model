"""
nba_parlays.py
---------------
Leg probabilities and parlay suggestions. Shared by refresh.py (log + grade), the app (Parlay Picks tab)
and backtest_parlays.py.

Leg probabilities are MARKET-ANCHORED. Each game's final-score distribution is centred on a blend of the
posted line and the model (MODEL_WEIGHT on the model), with the model's out-of-sample score spreads. Every
leg - moneyline, posted or alternate spread, posted or alternate total - is read off that one distribution,
so a 75 % leg should win about 75 % of the time. On the 322 logged games of 2026-27 (about 24,000 legs)
legs rated 60 / 70 / 80 % won 61 / 72 / 80 %. Anchoring on the line was the best-calibrated choice (model
weight 0-0.1); the model on its own was less accurate than the line. Raise MODEL_WEIGHT once it isn't
(the market gate in the artifact reports this after every retrain).

Suggested parlays: one leg per game (legs in different games are close to independent, and most books
restrict same-game alt combinations), the most likely leg in each game that
is no more likely than LEG_MAX_PROB (deeper alternate lines pay almost nothing), then the most likely of
those across the slate: a 2-, 3- and 4-leg parlay (they share their top legs). Backtest (2026-27, 37-42
nights): 2 legs said 64 % / hit 74 %, 3 legs 51 % / 55 %, 4 legs 41 % / 41 %. Letting the model choose
among near-equal legs ("legs the model agrees with") did worse, so it's off by default (AGREE_TOL = None).
"""

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from nba_model import GameDist

MODEL_WEIGHT = 0.10          # share of the game's projected margin/total that comes from the model (rest: line)
LEG_MIN_PROB = 0.60          # legs board: hide legs below this
LEG_MAX_PROB = 0.80          # suggested parlays: legs at most this likely (~-400 fair)
AGREE_TOL = None             # e.g. 0.05: suggested legs only where the model alone is at most 5 pts less sure
# Which lines a leg can use. With Hard Rock's alternate ladders (nba_odds.py, lines["alt_spreads"/"alt_totals"])
# only the lines Hard Rock posts are used, with its prices. Without them: posted line +/- these many points,
# kept inside what books usually post, and those legs carry no price.
SPREAD_ALT = 10
TOTAL_ALT = 10
PARLAY_SIZES = (2, 3, 4)


# ------------------------------------------------------------------ distributions
def _ot_extra(art):
    return float(art["ot_rate"]) * float(art["ot_mean_total"])


def anchored_dist(art, r, spread_home, total_line, weight=MODEL_WEIGHT):
    """GameDist centred on weight * model + (1 - weight) * posted line. r = Predictor.predict_game(...)."""
    mm = weight * r["exp_margin"] + (1 - weight) * (-float(spread_home))
    tt = weight * r["exp_total"] + (1 - weight) * float(total_line)
    reg = tt - _ot_extra(art)
    return GameDist((reg + mm) / 2, (reg - mm) / 2, art["sigma"], art["margin_weights"], art["ot_pmf"])


def model_dist(art, r):
    return GameDist(r["reg_home"], r["reg_away"], art["sigma"], art["margin_weights"], art["ot_pmf"])


def _half(x):
    """Nearest .5 line (alt lines at whole numbers can push; books post .5 alternates)."""
    return np.floor(x) + 0.5


def leg_probs(gd):
    """Functions giving P(win) for spread/total/ML legs on one distribution (pushes count as not winning)."""
    d, pm = gd.margin_pmf()
    tv, tp = gd.total_pmf()
    return {
        "spread": lambda side, line: float(pm[(d + line > 0) if side == "home" else (-d + line > 0)].sum()),
        "total": lambda side, line: float(tp[(tv > line) if side == "over" else (tv < line)].sum()),
        "ml": lambda side: gd.p_home_win if side == "home" else 1 - gd.p_home_win,
    }


# ------------------------------------------------------------------ legs
def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(x) else x


def offered_lines(game, spread_alt=SPREAD_ALT, total_alt=TOTAL_ALT):
    """{("Spread"|"Total", side, line): price or None} - the lines legs may use, with the book's price.
    Hard Rock's ladder when the game has one (plus the posted lines), else a range around the posted lines."""
    L = game.get("lines") or {}
    sh, tl = float(game["spread_home"]), float(game["total_line"])
    out = {("Spread", "home", sh): _num(L.get("spread_home_price")), ("Spread", "away", -sh): _num(L.get("spread_away_price")),
           ("Total", "over", tl): _num(L.get("total_over_price")), ("Total", "under", tl): _num(L.get("total_under_price"))}
    if L.get("alt_spreads"):
        for o in L["alt_spreads"]:
            out[("Spread", o["side"], float(o["point"]))] = _num(o.get("price"))
    else:
        for hl in {float(_half(sh) + k) for k in range(-spread_alt, spread_alt + 1)}:
            out.setdefault(("Spread", "home", hl), None)
            out.setdefault(("Spread", "away", -hl), None)
    if L.get("alt_totals"):
        for o in L["alt_totals"]:
            out[("Total", o["side"], float(o["point"]))] = _num(o.get("price"))
    else:
        for ln in {float(_half(tl) + k) for k in range(-total_alt, total_alt + 1)}:
            out.setdefault(("Total", "over", ln), None)
            out.setdefault(("Total", "under", ln), None)
    return out


def game_legs(game, gd_anchor, gd_model, spread_alt=SPREAD_ALT, total_alt=TOTAL_ALT):
    """Every leg for one game. game: dict with game_id, date, start_utc, home, away, spread_home, total_line and
    optionally lines (prices, Hard Rock's alt ladders). price = the book's American price, NaN if unknown."""
    A, Mo = leg_probs(gd_anchor), leg_probs(gd_model)
    home, away = game["home"], game["away"]
    L = game.get("lines") or {}
    base = {k: game.get(k) for k in ("game_id", "date", "start_utc", "home", "away")}
    base["matchup"] = f"{away} @ {home}"
    sh, tl = float(game["spread_home"]), float(game["total_line"])
    ladder = bool(L.get("alt_spreads") or L.get("alt_totals"))
    rows = []
    for (market, side, line), price in sorted(offered_lines(game, spread_alt, total_alt).items(),
                                              key=lambda x: (x[0][0], x[0][1], x[0][2])):
        if market == "Spread":
            team = home if side == "home" else away
            label, f = f"{team} {line:+g}", "spread"
            alt = line != (sh if side == "home" else -sh)
        else:
            team, label, f = None, f"{away}/{home} {side.title()} {line:g}", "total"
            alt = line != tl
        rows.append({**base, "market": market, "side": side, "team": team, "line": line, "label": label,
                     "p": A[f](side, line), "model_p": Mo[f](side, line), "alt": alt,
                     "price": price if price is not None else np.nan, "hard_rock_ladder": ladder})
    for side, team in (("home", home), ("away", away)):
        price = _num(L.get(f"ml_{side}"))
        rows.append({**base, "market": "Moneyline", "side": side, "team": team, "line": None, "label": f"{team} ML",
                     "p": A["ml"](side), "model_p": Mo["ml"](side), "alt": False,
                     "price": price if price is not None else np.nan, "hard_rock_ladder": ladder})
    return pd.DataFrame(rows)


def to_decimal(us):
    us = _num(us)
    if us is None or abs(us) < 100:
        return np.nan
    return 1 + (us / 100 if us > 0 else 100 / -us)


def slate_board(pred, slate=None, now=None, weight=MODEL_WEIGHT):
    """Legs for every slate game with a posted spread and total that hasn't started."""
    from nba_picks import game_lines_args
    now = now or datetime.now(timezone.utc)
    frames = []
    for g in (slate if slate is not None else pred.slate):
        L = g.get("lines") or {}
        if L.get("spread_home") is None or L.get("total_line") is None:
            continue
        if started(g.get("start_utc"), now):
            continue
        try:
            r = pred.predict_game(g["home"], g["away"], g.get("home_b2b", False), g.get("away_b2b", False),
                                  g.get("neutral", False), **game_lines_args(L), travel=g.get("travel"))
        except ValueError:
            continue
        ga = anchored_dist(pred.art, r, L["spread_home"], L["total_line"], weight)
        game = {"game_id": str(g["game_id"]), "date": g["date"], "start_utc": g.get("start_utc"), "home": g["home"],
                "away": g["away"], "spread_home": L["spread_home"], "total_line": L["total_line"], "lines": L}
        frames.append(game_legs(game, ga, model_dist(pred.art, r)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def started(start_utc, now=None):
    if not start_utc or (isinstance(start_utc, float) and np.isnan(start_utc)):
        return False
    now = now or datetime.now(timezone.utc)
    try:
        return datetime.fromisoformat(str(start_utc).replace("Z", "+00:00")) <= now
    except ValueError:
        return False


# ------------------------------------------------------------------ parlays
def best_legs(board, max_p=LEG_MAX_PROB, agree_tol=AGREE_TOL):
    """The suggested leg in each game, most likely first."""
    if board.empty:
        return board
    c = board[board["p"] <= max_p]
    if "hard_rock_ladder" in c and c["hard_rock_ladder"].any():
        # once Hard Rock's ladder is loaded, games without one only use their posted lines and moneylines
        c = c[c["hard_rock_ladder"] | ~c["alt"]]
    if agree_tol is not None:
        c = c[c["model_p"] >= c["p"] - agree_tol]
    return (c.sort_values(["p", "model_p"], ascending=False).drop_duplicates("game_id")
             .reset_index(drop=True))


def suggest(board, sizes=PARLAY_SIZES, max_p=LEG_MAX_PROB, agree_tol=AGREE_TOL):
    """{n_legs: DataFrame of legs} per date in the board, most likely legs across that date's games."""
    out = {}
    for date, b in board.groupby("date"):
        best = best_legs(b, max_p, agree_tol)
        out[date] = {k: best.head(k) for k in sizes if len(best) >= k}
    return out


def parlay_prob(legs, dists=None):
    """Chance every leg wins. Legs in the same game are evaluated jointly on that game's score grid
    (dists: {game_id: GameDist}); without a grid for a game its legs are multiplied (independent)."""
    p = 1.0
    for gid, gl in legs.groupby("game_id"):
        gd = (dists or {}).get(str(gid))
        if gd is None or len(gl) == 1:
            p *= float(np.prod(gl["p"].values))
            continue
        I, J = gd._I, gd._J
        h, a = gd.pts[I], gd.pts[J]
        mask = np.ones(gd.F.shape, bool)
        for _, l in gl.iterrows():
            mask &= leg_mask(l, h, a)
        p *= float(gd.F[mask].sum())
    return p


def leg_mask(l, h, a):
    if l["market"] == "Moneyline":
        return (h > a) if l["side"] == "home" else (a > h)
    if l["market"] == "Spread":
        return (h - a + l["line"] > 0) if l["side"] == "home" else (a - h + l["line"] > 0)
    return (h + a > l["line"]) if l["side"] == "over" else (h + a < l["line"])


def american(p):
    if p is None or not (0.0005 < p < 0.9995):
        return None
    return -100 * p / (1 - p) if p >= 0.5 else 100 * (1 - p) / p


# ------------------------------------------------------------------ logging + grading
def parlay_rows(sugg, logged_at=None):
    """Rows for model/parlays.csv: one row per leg."""
    logged_at = logged_at or datetime.now().isoformat(timespec="seconds")
    rows = []
    for date, by_size in sugg.items():
        for k, legs in by_size.items():
            pp = float(np.prod(legs["p"].values))
            decs = [to_decimal(x) for x in legs.get("price", pd.Series(np.nan, index=legs.index))]
            book_dec = float(np.prod(decs)) if decs and not any(np.isnan(decs)) else np.nan
            for i, (_, l) in enumerate(legs.iterrows(), 1):
                rows.append({"parlay_id": f"{date}|{k}", "date": date, "n_legs": k, "leg_no": i,
                             "game_id": str(l["game_id"]), "start_utc": l["start_utc"], "matchup": l["matchup"],
                             "market": l["market"], "side": l["side"], "team": l["team"], "line": l["line"],
                             "label": l["label"], "p": float(l["p"]), "model_p": float(l["model_p"]),
                             "p_parlay": pp, "fair_parlay_dec": 1 / pp if pp > 0 else np.nan,
                             "price": l.get("price", np.nan), "book_parlay_dec": book_dec,
                             "leg_status": "pending", "status": "pending", "logged_at": logged_at})
    return pd.DataFrame(rows)


def grade_leg(l, home_score, away_score):
    h, a = float(home_score), float(away_score)
    if l["market"] == "Moneyline":
        x = (h - a) if l["side"] == "home" else (a - h)
    elif l["market"] == "Spread":
        x = (h - a + l["line"]) if l["side"] == "home" else (a - h + l["line"])
    else:
        x = (h + a - l["line"]) if l["side"] == "over" else (l["line"] - h - a)
    return "P" if x == 0 else ("W" if x > 0 else "L")


def parlay_status(leg_statuses):
    """A parlay is W or L only: any losing leg loses it; otherwise, once every leg is settled, it wins.
    A pushed leg doesn't fail the parlay (W + P = W, even all pushes = W)."""
    s = list(leg_statuses)
    if "L" in s:
        return "L"
    return "pending" if "pending" in s else "W"


def grade_parlays(parlays, finished):
    """Fill leg_status and status. finished: DataFrame indexed by game_id with home_score, away_score."""
    if parlays.empty:
        return parlays
    p = parlays.copy()
    for i, l in p[p["leg_status"] == "pending"].iterrows():
        if l["game_id"] in finished.index:
            f = finished.loc[l["game_id"]]
            p.loc[i, "leg_status"] = grade_leg(l, f["home_score"], f["away_score"])
    p["status"] = p.groupby("parlay_id")["leg_status"].transform(parlay_status)
    return p


def merge_parlays(old, new, now=None):
    """Replace pending suggestions whose games haven't started; keep anything locked or graded."""
    if old is None or old.empty:
        return new
    if new is None or new.empty:
        return old
    locked = old.groupby("parlay_id").apply(
        lambda x: (x["status"] != "pending").any() or any(started(s, now) for s in x["start_utc"]),
        include_groups=False)
    keep = old[old["parlay_id"].isin(locked[locked].index)]
    new = new[~new["parlay_id"].isin(keep["parlay_id"])]
    return pd.concat([keep, new], ignore_index=True).sort_values(["date", "n_legs", "leg_no"]).reset_index(drop=True)

