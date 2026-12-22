"""
nba_players.py
---------------
Player-based margin model. Rates every player, then adds up who is expected to play tonight, so injuries,
trades and returns move the projection directly. Everything is leak-free: each game uses earlier games only.

  rating      weighted ridge regression of each game's margin per 100 possessions on the minutes every player
              logged (home +, away -), plus home court, back-to-backs and box-score value (Game Score per
              minute, from nba_availability). A player's rating = value effect + his own ridge term.
  luck        half of each team's 3-point and free-throw makes above/below the league rate is removed from the
              margin before fitting: hot shooting is mostly noise and doesn't carry over (LUCK).
  tonight     chance he plays x his usual minutes when available, rescaled to 240 team minutes.
  blend       final margin = team x (team-ratings margin) + player x (this model's margin), with both weights
              fitted on out-of-sample games.

Totals, pace and first-half share still come from the team ratings (nba_model.py).
Settings were chosen on 2024-25 + 2025-26 only; 2026-27 was held out. Nearby values score almost the same.
"""

import numpy as np
import pandas as pd

import nba_availability as nav

HALF_LIFE = 400          # days
RIDGE = 10.0             # ridge strength on each player's own term
LUCK = 0.5               # share of 3P/FT shooting luck removed from past margins
MIN_HALF_LIFE = 5        # games: usual minutes when available
NEW_PLAYER_MIN = 8.0     # minutes for a player with no history
LOOKBACK = 900           # days of games used in a fit
REFIT_DAYS = 7
MIN_BLEND_GAMES = 500    # out-of-sample games needed before the blend is used
SCALE = (0.8, 1.5)       # limits on rescaling a short-handed team's minutes to 240
N_BASE = 3               # home court, home b2b, away b2b


def _luck(D):
    """Points of shooting luck per game (home - away, regulation), vs the league rate up to the day before."""
    fin, box = D["fin"], D.get("box")
    need = ["fg3m", "fg3a", "ftm", "fta"]
    if box is None or not set(need) <= set(box.columns):
        return np.zeros(len(fin))
    b = box.assign(game_id=box["game_id"].astype(str)).drop_duplicates(["game_id", "team"]).set_index(["game_id", "team"])
    b = b[need].apply(pd.to_numeric, errors="coerce")
    s = {side: b.reindex(list(zip(fin["game_id"].astype(str), fin[f"{side}_team"]))).reset_index(drop=True)
         for side in ("home", "away")}
    luck = np.zeros(len(fin))
    for made, att, pts in (("fg3m", "fg3a", 3.0), ("ftm", "fta", 1.0)):
        day = pd.DataFrame({"d": fin["game_date"].values, "m": (s["home"][made] + s["away"][made]).values,
                            "a": (s["home"][att] + s["away"][att]).values}).groupby("d").sum().cumsum().shift(1)
        rate = fin["game_date"].map((day["m"] / day["a"])).values     # NaN on the first day: no adjustment
        for side, sign in (("home", 1), ("away", -1)):
            luck += np.nan_to_num(sign * pts * (s[side][made].values - rate * s[side][att].values))
    return luck * 48 / (48 + 5 * fin["n_ot"].values)


def usual_minutes(minutes, available, player):
    """EWMA of minutes over the games a player was available for (coach's-decision DNPs count as 0,
    games missed through injury are skipped). Post-game state; shift(1) per player for pre-game."""
    return minutes.where(available).groupby(player).transform(
        lambda s: s.ewm(halflife=MIN_HALF_LIFE, ignore_na=True).mean())


def prepare(D, av=None, rates=None):
    """Panel + matrices shared by the walk-forward and the live fit."""
    fin = D["fin"]
    av = av or nav.build(fin, D["players"])
    p = av["panel"].copy()
    p["game_id"], p["player_id"] = p["game_id"].astype(str), p["player_id"].astype(str)
    raw = D["players"].copy()
    raw["game_id"], raw["player_id"] = raw["game_id"].astype(str), raw["player_id"].astype(str)
    if {"did_not_play", "reason"} <= set(raw.columns):
        dnp = raw["did_not_play"].fillna(False).astype(bool)
        raw["cd"] = dnp & raw["reason"].fillna("").astype(str).str.upper().str.contains("COACH")
    else:
        raw["cd"] = False
    p = p.merge(raw[["game_id", "team", "player_id", "cd"]].drop_duplicates(["game_id", "team", "player_id"]),
                on=["game_id", "team", "player_id"], how="left")
    p["available"] = (p["reg_min"] > 0) | p["cd"].eq(True)
    p = p.sort_values(["player_id", "game_date", "tg"]).reset_index(drop=True)
    p["um_post"] = usual_minutes(p["reg_min"], p["available"], p["player_id"])
    p["um"] = p.groupby("player_id")["um_post"].shift(1).fillna(NEW_PLAYER_MIN)

    # chance of playing: that day's injury list where we saved one, otherwise who was actually available
    p["p_play"] = p["available"].astype(float)
    snaps = D.get("snapshots")
    if snaps is not None and len(snaps):
        rates = {**nav.DEFAULT_PLAY_RATES, **(rates or {})}
        s = snaps.assign(player_id=snaps["player_id"].astype(str)).drop_duplicates(["date", "team", "player_id"], keep="last")
        date = p["game_date"].dt.strftime("%Y-%m-%d")
        st = p.assign(date=date).merge(s[["date", "team", "player_id", "status"]], on=["date", "team", "player_id"],
                                       how="left")["status"]
        covered = date.isin(set(s["date"])).values
        p.loc[covered, "p_play"] = st.map(rates).fillna(st.isna().map({True: 1.0, False: 0.6})).values[covered].astype(float)

    e = p["p_play"] * p["um"]
    tot = e.groupby([p["game_id"], p["team"]]).transform("sum")
    p["tonight"] = e * (nav.TEAM_MIN / tot.where(tot > 0)).fillna(1.0).clip(*SCALE)

    row = {g: i for i, g in enumerate(fin["game_id"].astype(str))}
    p = p[p["game_id"].isin(row)]
    pids = {q: i for i, q in enumerate(p["player_id"].unique())}
    g, k = p["game_id"].map(row).values, p["player_id"].map(pids).values
    sign = np.where(p["team"].values == fin["home_team"].values[g], 1.0, -1.0)
    n = len(fin)

    def matrix(minutes):
        X = np.zeros((n, len(pids)), np.float32)
        np.add.at(X, (g, k), sign * minutes / 48)
        return X, np.bincount(g, sign * minutes * p["v"].values / 48, n)

    Xa, Va = matrix(p["reg_min"].values)
    Xt, Vt = matrix(p["tonight"].values)
    base = np.column_stack([(~fin["neutral"].astype(bool)).astype(float), fin["home_b2b"], fin["away_b2b"]]).astype(float)
    y = 100 * (fin["home_reg"].values - fin["away_reg"].values - LUCK * _luck(D)) / fin["poss_reg"].values.astype(float)
    has = np.abs(Xa).sum(1) > 0
    y[~has] = np.nan
    return {"fin": fin, "av": av, "panel": p, "pids": pids, "Xa": Xa, "Xt": Xt, "Va": Va, "Vt": Vt, "base": base,
            "y": y, "has": has}


def _fit(S, as_of):
    """Ridge fit on games before as_of. Returns (coefs [home, b2b, b2b, value], active player columns, their terms)."""
    fin = S["fin"]
    age = (pd.Timestamp(as_of) - fin["game_date"]).dt.days.values
    tr = np.where((age > 0) & (age <= LOOKBACK) & ~np.isnan(S["y"]))[0]
    if len(tr) < 500:
        return None
    w = 0.5 ** (age[tr] / HALF_LIFE) * fin["type_weight"].values[tr]
    X = S["Xa"][tr]
    act = np.where(np.abs(X).sum(0) > 0.5)[0]
    X = np.hstack([S["base"][tr], S["Va"][tr, None], X[:, act]])
    A = X.T @ (X * w[:, None])
    j = np.arange(N_BASE + 1, len(A))
    A[j, j] += RIDGE
    A += 1e-6 * np.eye(len(A))
    b = np.linalg.solve(A, X.T @ (w * S["y"][tr]))
    return b[:N_BASE + 1], act, b[N_BASE + 1:]


def walk(S, start, end, game_types=(2, 3, 5), refit_days=REFIT_DAYS):
    """Out-of-sample margin per 100 possessions for games in [start, end), as a Series by game_id."""
    fin = S["fin"]
    sel = ((fin["game_date"] >= start) & (fin["game_date"] < end) & fin["game_type"].astype(int).isin(game_types)).values & S["has"]
    out = pd.Series(np.nan, index=fin["game_id"].astype(str))
    if not sel.any():
        return out
    d = fin["game_date"]
    edges = pd.date_range(d[sel].min(), d[sel].max() + pd.Timedelta(days=refit_days), freq=f"{refit_days}D")
    for a, b in zip(edges[:-1], edges[1:]):
        te = np.where(sel & (d >= a).values & (d < b).values)[0]
        f = _fit(S, a) if len(te) else None
        if f is None:
            continue
        c, act, terms = f
        out.iloc[te] = S["base"][te] @ c[:N_BASE] + c[N_BASE] * S["Vt"][te] + S["Xt"][te][:, act] @ terms
    return out


def add_margin(r, pm):
    """Attach the player model's margin in points (pm = walk(...) output) to walk-forward rows."""
    return r.assign(m_player=r["game_id"].astype(str).map(pm).astype(float).values * r["pace"].values / 100)


def fit_blend(r):
    """Weights on (team margin, player margin), least squares on out-of-sample games. None = not enough games."""
    r = r.dropna(subset=["m_player", "mu_m"])
    if len(r) < MIN_BLEND_GAMES:
        return None
    X, y = r[["mu_m", "m_player"]].values, r["act_m_reg"].values
    w = np.linalg.solve(X.T @ X + 1e-6 * np.eye(2), X.T @ y)
    if w[1] <= 0:
        return None
    if w[0] < 0:
        w = np.array([0.0, (X[:, 1] @ y) / (X[:, 1] @ X[:, 1])])
    return {"team": float(w[0]), "player": float(w[1]), "n_fit": int(len(r)),
            "margin_mae_team": float(np.abs(y - X[:, 0]).mean()), "margin_mae": float(np.abs(y - X @ w).mean())}


def apply_blend(r, blend):
    """Replace the projected margin with the blend, keeping each game's projected total."""
    r = r.copy()
    m = (blend["team"] * r["mu_m"] + blend["player"] * r["m_player"]).where(r["m_player"].notna(), r["mu_m"])
    r["mu_h"], r["mu_a"] = (r["mu_tot"] + m) / 2, (r["mu_tot"] - m) / 2
    r["mu_m"] = r["mu_h"] - r["mu_a"]
    return r


def attach_live(S, as_of, teams):
    """Fit on everything before tonight and write each roster row's rating `r` and usual minutes `um`
    (teams = availability["teams"], edited in place). Returns the coefficients for the artifact."""
    f = _fit(S, pd.Timestamp(as_of) + pd.Timedelta(days=1))
    if f is None:
        return None
    c, act, terms = f
    own = np.zeros(len(S["pids"]))
    own[act] = terms
    um = S["panel"].groupby("player_id")["um_post"].last()
    for rows in teams.values():
        for x in rows:
            i = S["pids"].get(x["player_id"])
            u = um.get(x["player_id"], np.nan)
            x["um"] = round(float(u) if np.isfinite(u) else NEW_PLAYER_MIN, 3)
            x["r"] = round(float(c[N_BASE] * x["v"] + (own[i] if i is not None else 0.0)), 4)
    return {"home": float(c[0]), "home_b2b": float(c[1]), "away_b2b": float(c[2]), "value": float(c[3])}


# ------------------------------------------------------------------ live math (used by Predictor)
def strength(players, overrides=None, usual=False):
    """Sum of rating x minutes/48 for one team tonight (points per 100 possessions, relative scale).
    usual=True: the recent average lineup instead of tonight's."""
    r = np.array([x["r"] for x in players])
    if usual:
        m = np.array([x["base"] for x in players])
        hi = np.inf
    else:
        ov = overrides or {}
        p = np.array([{"plays": 1.0, "sits": 0.0}.get(ov.get(x["player_id"]), x["p_play"]) for x in players])
        m, hi = p * np.array([x["um"] for x in players]), SCALE[1]
    tot = m.sum()
    return float((r * m).sum() / 48 * (min(max(nav.TEAM_MIN / tot, SCALE[0]), hi) if tot > 0 else 1.0))
