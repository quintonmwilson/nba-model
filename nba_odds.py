"""
nba_odds.py
------------
OPTIONAL sportsbook lines from The Odds API (https://the-odds-api.com), saved to data/odds.json.
Needs ODDS_API_KEY in the environment; without it this script does nothing and the model uses
ESPN's posted line (spread, total, moneyline only).

  featured markets (moneyline, spread, total) for every upcoming game: 3 credits per run
  --period: team totals + 1H/2H totals for TODAY's games: ~3 credits per game
  alt ladders: Hard Rock's alternate spreads + totals (the lines the Parlay Picks tab may use) for TODAY's
               games, 2 credits per game, once a day from 11 AM ET (ALT_ODDS=off / daily / every run),
               skipped when fewer than ALT_RESERVE credits are left so the main lines never run out

Books are requested by name (BOOKS: up to 10 cost the same as one region). Hard Rock is in The Odds API's
us2 region, so the old regions=us request never returned it and every line came from DraftKings.

Usage:
  python nba_odds.py            # featured markets
  python nba_odds.py --period   # + team totals and 1H/2H totals
"""

import argparse
import datetime as dt
import json
import os

import requests

from nba_common import ODDS_PATH, TEAM_NAME_TO_ABBR as NAME_TO_ABBR, TZ, today_et

API = "https://api.the-odds-api.com/v4/sports/basketball_nba"
# hardrockbet_fl is only filled in when Florida's odds differ from hardrockbet's, so it goes first
HARD_ROCK = ["hardrockbet_fl", "hardrockbet"]
BOOK_PRIORITY = HARD_ROCK + ["draftkings", "fanduel", "betmgm", "caesars", "espnbet", "betrivers"]
BOOKS = ",".join(BOOK_PRIORITY[:10])
ALT_ODDS = os.environ.get("ALT_ODDS", "daily").lower()   # off | daily | every
ALT_RESERVE = 100            # don't buy alt ladders when fewer credits than this are left
ALT_FROM_HOUR_ET = 11        # daily mode: first run at/after this hour buys them (the noon refresh)
_remaining = {"n": None}


def _get(url, key, books=BOOKS, **params):
    r = requests.get(url, params={"apiKey": key, "bookmakers": books, "oddsFormat": "american", **params}, timeout=20)
    r.raise_for_status()
    left = r.headers.get("x-requests-remaining")
    _remaining["n"] = int(float(left)) if left not in (None, "") else None
    print(f"  odds api: {left or '?'} credits left")
    return r.json()


def parse_alts(ev):
    """Hard Rock's alternate spreads and totals for one event: lists of {side, point, price}."""
    hf, af = ev["home_team"], ev["away_team"]
    by = {b["key"]: b for b in ev.get("bookmakers", [])}
    for k in HARD_ROCK:
        if k not in by:
            continue
        mk = {m["key"]: m.get("outcomes") or [] for m in by[k].get("markets", [])}
        spreads = [{"side": "home" if o["name"] == hf else "away", "point": float(o["point"]), "price": o["price"]}
                   for o in mk.get("alternate_spreads", []) if o.get("name") in (hf, af) and o.get("point") is not None]
        totals = [{"side": o["name"].lower(), "point": float(o["point"]), "price": o["price"]}
                  for o in mk.get("alternate_totals", []) if o.get("name") in ("Over", "Under") and o.get("point") is not None]
        if spreads or totals:
            return {"alt_book": k, "alt_spreads": spreads, "alt_totals": totals}
    return {}


def _want_alts(prev, today):
    if ALT_ODDS == "off":
        return False
    if _remaining["n"] is not None and _remaining["n"] < ALT_RESERVE:
        print(f"  alt ladders: skipped, only {_remaining['n']} credits left (reserve {ALT_RESERVE})")
        return False
    if ALT_ODDS == "every":
        return True
    return dt.datetime.now(TZ).hour >= ALT_FROM_HOUR_ET and prev.get("alt_fetched") != today


def _market(books, key):
    by = {b["key"]: b for b in books}
    for k in [k for k in BOOK_PRIORITY if k in by] + [k for k in by if k not in BOOK_PRIORITY]:
        for m in by[k].get("markets", []):
            if m["key"] == key and m.get("outcomes"):
                return k, m["outcomes"]
    return None, None


def _ou(outcomes, desc=None):
    line = over = under = None
    for o in outcomes or []:
        if desc and o.get("description") != desc:
            continue
        if o.get("name") == "Over":
            line, over = o.get("point"), o.get("price")
        elif o.get("name") == "Under":
            under, line = o.get("price"), line if line is not None else o.get("point")
    return line, over, under


def parse_event(ev):
    hf, af = ev["home_team"], ev["away_team"]
    start = dt.datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00")).astimezone(TZ)
    row = {"home_team": NAME_TO_ABBR.get(hf), "away_team": NAME_TO_ABBR.get(af), "game_date": start.date().isoformat()}
    books = ev.get("bookmakers", [])
    book, outs = _market(books, "h2h")
    if outs:
        p = {o["name"]: o["price"] for o in outs}
        row.update(book=book, ml_home=p.get(hf), ml_away=p.get(af))
    _, outs = _market(books, "spreads")
    if outs:
        d = {o["name"]: o for o in outs}
        if hf in d:
            row.update(spread_home=d[hf].get("point"), spread_home_price=d[hf].get("price"))
        if af in d:
            row["spread_away_price"] = d[af].get("price")
    for key, pre in (("totals", "total"), ("totals_h1", "h1_total"), ("totals_h2", "h2_total")):
        _, outs = _market(books, key)
        if outs:
            line, o, u = _ou(outs)
            row.update({f"{pre}_line": line, f"{pre}_over_price": o, f"{pre}_under_price": u})
    _, outs = _market(books, "team_totals")
    if outs:
        for side, full in (("home", hf), ("away", af)):
            line, o, u = _ou(outs, full)
            row.update({f"{side}_tt_line": line, f"{side}_tt_over_price": o, f"{side}_tt_under_price": u})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", action="store_true", help="also team totals + 1H/2H totals for today's games")
    args = ap.parse_args()
    key = os.environ.get("ODDS_API_KEY")
    if not key:
        print("  ODDS_API_KEY not set - skipping (ESPN lines will be used)")
        return
    try:
        events = _get(f"{API}/odds", key, markets="h2h,spreads,totals")
    except requests.RequestException as e:
        print(f"  [warn] Odds API unavailable ({e}) - keeping ESPN lines")
        return
    prev = json.loads(ODDS_PATH.read_text()) if ODDS_PATH.exists() else {}
    prev_alts = {(g.get("home_team"), g.get("away_team"), g.get("game_date")): g for g in prev.get("games", [])
                 if g.get("alt_spreads") or g.get("alt_totals")}
    today = today_et().isoformat()
    buy_alts = _want_alts(prev, today)
    alt_fetched = today if buy_alts else prev.get("alt_fetched")
    rows = []
    for ev in events:
        if args.period:
            start = dt.datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00")).astimezone(TZ).date()
            if start == today_et():
                try:
                    extra = _get(f"{API}/events/{ev['id']}/odds", key, markets="team_totals,totals_h1,totals_h2")
                    have = {b["key"]: b for b in ev.get("bookmakers", [])}
                    for b in extra.get("bookmakers", []):
                        if b["key"] in have:
                            have[b["key"]]["markets"] += b.get("markets", [])
                        else:
                            ev.setdefault("bookmakers", []).append(b)
                except requests.HTTPError:
                    pass
        row = parse_event(ev)
        start_dt = dt.datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
        if buy_alts and start_dt.astimezone(TZ).date() == today_et() and start_dt > dt.datetime.now(dt.timezone.utc):
            try:
                row.update(parse_alts(_get(f"{API}/events/{ev['id']}/odds", key, books=",".join(HARD_ROCK),
                                           markets="alternate_spreads,alternate_totals")))
            except requests.HTTPError:
                pass
        if "alt_spreads" not in row:      # keep today's earlier ladder when this run doesn't buy one
            old = prev_alts.get((row["home_team"], row["away_team"], row["game_date"]))
            if old:
                row.update({k: old[k] for k in ("alt_book", "alt_spreads", "alt_totals") if k in old})
        rows.append(row)
    rows = [r for r in rows if r["home_team"] and r["away_team"]]
    ODDS_PATH.write_text(json.dumps({"fetched_at": dt.datetime.now(TZ).isoformat(timespec="seconds"),
                                     "alt_fetched": alt_fetched, "games": rows}, indent=1))
    n_alt = sum(1 for r in rows if r.get("alt_spreads") or r.get("alt_totals"))
    print(f"  saved lines for {len(rows)} games -> {ODDS_PATH.name} | Hard Rock alt ladders for {n_alt}")


if __name__ == "__main__":
    main()
