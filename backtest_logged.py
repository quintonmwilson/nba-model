"""
backtest_logged.py
-------------------
Replays selections on every settled game in model/prediction_log.csv under the old rules and each change:
  A old rules  |  B + scoring-level fix  |  C + higher thresholds  |  D + market gate
Uses the logged pre-game projections (with that day's injury news) and the lines that were posted, the
current artifact's score spreads, and level corrections / gate decisions as they stood on each game day
(only games finished before that day). Spreads and totals are priced at -110 (their prices aren't logged);
moneylines use the logged prices.

  python backtest_logged.py          # ~1-2 min (refits the walk-forward projections)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import nba_model as M  # noqa: E402
import nba_picks as P  # noqa: E402

art = M.load_artifact(ROOT / 'model' / 'model_artifact.json')
sig, mw, otp = art['sigma'], art['margin_weights'], art['ot_pmf']
ot_extra = art['ot_rate'] * art['ot_mean_total']
_m = art['meta']
_D = M.load_data(ROOT / 'data', log=lambda *a: None)
r = M.project_window(_D, pd.Timestamp('2025-10-01'), pd.Timestamp.today().normalize() + pd.Timedelta(days=1),
                     dict(half_life_days=_m['half_life_days'], prior_games=_m['prior_games'],
                          carryover=_m['carryover'], travel=_m.get('travel', 0)))
r = M.with_level(r)

log = pd.read_csv(ROOT / 'model' / 'prediction_log.csv', dtype={'game_id': str}).drop_duplicates('game_id', keep='last')
log = log.dropna(subset=['home_score', 'reg_home']).sort_values('date').reset_index(drop=True)

dates = sorted(log.date.unique())
level = {d: M.level_correction(r, d)['total'] for d in dates}
gate = {d: M.market_gate(r, d, sig, mw, art['home_ot_win'], ot_extra) for d in dates}

OLD_EDGE = {"Total": 0.02, "Spread": 0.02, "Moneyline": 0.02, "Team Total": 0.025, "1H Total": 0.025, "2H Total": 0.025}
NEW_EDGE = dict(P.MIN_EDGE)
CONFIGS = {
    "A old rules": dict(level=False, edge=OLD_EDGE, stars=(0.02, 0.035, 0.05), gate=False),
    "B + level fix (1)": dict(level=True, edge=OLD_EDGE, stars=(0.02, 0.035, 0.05), gate=False),
    "C + thresholds (1+2)": dict(level=True, edge=NEW_EDGE, stars=P.STAR_EDGES, gate=False),
    "D + market gate (1+2+3)": dict(level=True, edge=NEW_EDGE, stars=P.STAR_EDGES, gate=True),
}

def grade(row, g):
    hs, as_ = g.home_score, g.away_score
    t, m = hs + as_, hs - as_
    if row['type'] == 'Total':
        x = (t - row['line']) * (1 if row['side'] == 'over' else -1)
    elif row['type'] == 'Spread':
        x = (m + g.spread_home) * (1 if row['side'] == 'home' else -1)
    else:
        x = m * (1 if row['side'] == 'home' else -1)
    return 'P' if x == 0 else ('W' if x > 0 else 'L')

def rows_for(g, lv):
    gd = M.GameDist(g.reg_home + lv / 2, g.reg_away + lv / 2, sig, mw, otp)
    res = {'home': g.home, 'away': g.away, 'p_home_win': gd.p_home_win,
           'total': gd.total(g.total_line) if pd.notna(g.total_line) else None,
           'spread': gd.spread(g.spread_home) if pd.notna(g.spread_home) else None}
    out = []
    for mtype, key, sides in (('Total', 'tot', ('over', 'under')), ('Spread', 'spread', ('home', 'away'))):
        if res[{'tot': 'total', 'spread': 'spread'}[key]] is None:
            continue
        o = res['total'] if mtype == 'Total' else res['spread']
        p = {'over': o.get('over'), 'under': o.get('under'), 'home': o.get('cover'), 'away': o.get('fail')}
        line = g.total_line if mtype == 'Total' else None
        for s in sides:
            out.append(dict(group=key, type=mtype, side=s, line=line if mtype == 'Total' else
                            (g.spread_home if s == 'home' else -g.spread_home),
                            p=p[s], push=o['push'], price=-110.0))
    if pd.notna(g.ml_home) and pd.notna(g.ml_away):
        out.append(dict(group='ml', type='Moneyline', side='home', line=None, p=gd.p_home_win, push=0.0, price=g.ml_home))
        out.append(dict(group='ml', type='Moneyline', side='away', line=None, p=1 - gd.p_home_win, push=0.0, price=g.ml_away))
    return pd.DataFrame(out)

def run(cfg):
    P.MIN_EDGE.clear(); P.MIN_EDGE.update(cfg['edge']); P.STAR_EDGES = cfg['stars']
    picks = []
    for g in log.itertuples():
        mk = rows_for(g, level[g.date] if cfg['level'] else 0.0)
        if mk.empty:
            continue
        mk = P.price(mk).dropna(subset=['dec'])
        best = mk.sort_values('edge', ascending=False).groupby('group').head(1)
        best = best[best.apply(P._passes, axis=1)]
        if cfg['gate']:
            best = best[[gate[g.date][t]['open'] for t in best['type']]]
        for _, b in best.iterrows():
            st = grade(b, g)
            dec = b['dec']
            picks.append(dict(date=g.date, game_id=g.game_id, market=b['type'], side=b['side'], edge=b['edge'],
                              stars=P.stars(b['edge']), status=st,
                              profit={'W': dec - 1, 'L': -1.0, 'P': 0.0}[st]))
    return pd.DataFrame(picks, columns=['date', 'game_id', 'market', 'side', 'edge', 'stars', 'status', 'profit'])

def summ(d):
    w, l = (d.status == 'W').sum(), (d.status == 'L').sum()
    return pd.Series({'picks': len(d), 'W-L': f'{w}-{l}', 'win%': round(w / max(w + l, 1), 3),
                      'units': round(d.profit.sum(), 1), 'ROI': round(d.profit.sum() / max(len(d), 1), 3)})

if __name__ == '__main__':
    pd.set_option('display.width', 200)
    print(f"{len(log)} settled logged games, {log.date.min()} to {log.date.max()}\n")
    res = {k: run(v) for k, v in CONFIGS.items()}
    print(pd.DataFrame({k: summ(v) for k, v in res.items()}).T.to_string(), '\n')
    for k, v in res.items():
        if v.empty:
            continue
        v = v.assign(seg=np.where(v.market == 'Total', 'Total ' + v.side, v.market))
        print(k); print(v.groupby('seg').apply(summ, include_groups=False).to_string(), '\n')
    print('Gate status by week (O = open):')
    gs = pd.DataFrame({d: {m: ('O' if gate[d][m]['open'] else '-') for m in ('Total', 'Spread', 'Moneyline')} for d in dates}).T
    print(gs.groupby(pd.to_datetime(gs.index).to_period('W')).agg(lambda s: ''.join(s.unique())).to_string())
    lv = pd.Series(level); print('\nlevel correction range: %+.1f to %+.1f, latest %+.1f' % (lv.min(), lv.max(), lv.iloc[-1]))
