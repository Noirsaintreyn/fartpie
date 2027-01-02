"""997b: W/D/4h/1h state map of 15m bull flips + at-the-vector vs far split. Run with python -I."""
import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/fartpie/xs')
R = pd.read_pickle('/home/claude/data996/e997.pkl'); R = R[(R.ltf == '15m') & (R.t >= '2019-01-01') & (R.t <= '2026-09-14 23:59')].copy(); R['ret'] = R.px_out / R.c - 1
B = pd.read_pickle('/home/claude/data938/b981.pkl')[['tk', 't', 'dl_1h', 'dl_4h', 'dl_D', 'dl_W', 'since_D']]
R = R.merge(B, on=['tk', 't'], how='left'); print('merged dl:', R.dl_D.notna().mean().round(3), len(R))
R['lr'] = np.log1p(R.ret.clip(lower=-.95)); R['era'] = pd.cut(R.t.dt.year, [2018, 2021, 2024, 2026], labels=['19-21', '22-24', '25-26']); yrs = (pd.Timestamp('2026-09-14') - pd.Timestamp('2019-01-01')).days / 365.25
sgn = lambda v: '+' if v == 1 else '-'
print(f"\n  {'cell W D 4h 1h':16s} {'n/yr':>5s} {'win':>4s} | mean log 19-21 | 22-24 | 25-26 | all")
rows = []
for (w, d, h4, h1), g in R.groupby(['rW', 'rD', 'r4', 'r1']):
    if len(g) < 60: continue
    e = g.groupby('era', observed=True).lr.mean(); lab = f"{sgn(w)} {sgn(d)} {sgn(h4)} {sgn(h1)}"
    allpos = all(e.get(k, -1) > 0 for k in ('19-21', '22-24', '25-26'))
    print(f"  {lab:16s} {len(g) / yrs:5.0f} {(g.ret > 0).mean():4.0%} | " + ' | '.join(f"{e.get(k, np.nan):+6.2%}" for k in ('19-21', '22-24', '25-26')) + f" | {g.lr.mean():+6.2%}" + ('   <- positive every era' if allpos else '')
          + ('   (tier A)' if lab == '+ - + +' else ''))
    rows.append((lab, g))
print("\n  at the vector (|dl| < 1) vs far, mean log per trade by era  [D split | 4h split]; n per era in ()")
wins = {'D': 0, '4h': 0}; tot = {'D': 0, '4h': 0}
for lab, g in rows:
    out = []
    for tf in ('D', '4h'):
        nr = g[f'dl_{tf}'].abs() < 1.0; cells = []; ok = True; enough = True
        for k in ('19-21', '22-24', '25-26'):
            a, b = g[nr & (g.era == k)], g[~nr & (g.era == k)]
            if len(a) < 30 or len(b) < 30: enough = False
            ok &= a.lr.mean() > b.lr.mean(); cells.append(f"{a.lr.mean():+.1%}/{b.lr.mean():+.1%}({len(a)},{len(b)})")
        if enough: tot[tf] += 1; wins[tf] += ok
        out.append(tf + ' ' + ' '.join(cells) + (' AT>FAR all eras' if ok and enough else '' if enough else ' (thin)'))
    print(f"  {lab:9s} " + ' || '.join(out))
print(f"\n  at-the-vector beats far in all 3 eras: daily split {wins['D']}/{tot['D']} cells, 4h split {wins['4h']}/{tot['4h']} cells (cells with n >= 30 per era on both sides)")
R.to_pickle('/home/claude/data996/e997b.pkl')
