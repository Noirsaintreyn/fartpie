"""Nov 30 2026 (Rey: flips ~a month AFTER a dividend event, not the day of). Dividend events from SEC companyfacts quarterly DPS (Declared, else CashPaid); event date = `filed` (point-in-time). Window = flip day 20-45 calendar days after the filing. Declared classes vs the DPS 4 quarters earlier: RAISE (>+2%), CUT (<-2% incl. to zero/lapse not observable), FLAT payer. Plus PAYER (any dividend filing in prior 130d) as the control. Directions declared: RAISE +, CUT -, FLAT/PAYER + (defensive carry). Admit: |t|>=2.7 test, same sign train/22-23/24-26. Books as in 578."""
import sys, os, json, numpy as np, pandas as pd, statsmodels.api as sm, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); sys.path.insert(0, '.'); import report_561_anchored_vwap_flips as R
def events(tk):
    for d in ('data/fund/sec', 'data/fund/sec_small'):
        p = f'{d}/{tk}.json'
        if os.path.exists(p): j = json.load(open(p)); break
    else: return None
    g = j.get('facts', {}).get('us-gaap', {}); rows = {}
    for tag in ('CommonStockDividendsPerShareDeclared', 'CommonStockDividendsPerShareCashPaid'):
        for r in sum((v for v in g.get(tag, {}).get('units', {}).values()), []):
            if 'start' not in r or not r.get('form', '').startswith(('10-Q', '10-K')): continue
            n = (pd.Timestamp(r['end']) - pd.Timestamp(r['start'])).days
            if 80 <= n <= 100: rows.setdefault(r['end'], (pd.Timestamp(r['filed']), float(r['val'])))
    if not rows: return pd.DataFrame(columns=['end', 'filed', 'dps', 'cls'])
    d = pd.DataFrame([(pd.Timestamp(e), f, v) for e, (f, v) in rows.items()], columns=['end', 'filed', 'dps']).sort_values('end').reset_index(drop=True)
    cls = []
    for i, r in d.iterrows():
        p = d[(d.end > r.end - pd.Timedelta(days=395)) & (d.end < r.end - pd.Timedelta(days=335))]
        if not len(p) or p.dps.iloc[0] <= 0: cls.append('NA'); continue
        ch = r.dps / p.dps.iloc[0] - 1; cls.append('RAISE' if ch > .02 else 'CUT' if ch < -.02 else 'FLAT')
    d['cls'] = cls; return d
F = pd.read_csv('flip_history.csv', parse_dates=['d']); F['y'] = F.r.clip(F.r.quantile(.05), F.r.quantile(.95)); F['day'] = F.d.dt.normalize()
B = pd.read_parquet(R.S + 'b302.parquet'); B['day'] = pd.to_datetime(B.entry).dt.normalize(); B['y'] = B.ret
EV = {t: events(t) for t in set(F.tk) | set(B.tk)}
def tag(D):
    o = {c: [] for c in ('RAISE', 'CUT', 'FLAT', 'PAYER')}
    for t, d in zip(D.tk, D.day):
        e = EV.get(t); 
        if e is None: [o[c].append(np.nan) for c in o]; continue
        lag = (d - pd.to_datetime(e.filed)).dt.days; w = e[(lag >= 20) & (lag <= 45)]; pay = ((lag >= 0) & (lag <= 130) & (e.dps > 0)).any()
        for c in ('RAISE', 'CUT', 'FLAT'): o[c].append(float((w.cls == c).any()))
        o['PAYER'].append(float(pay))
    for c in o: D[c] = o[c]
    return D
def test(D, c, sign):
    out = f'   {c:<6}'; rr = {}
    for per, sel in (('train', D.era == '2019-21'), ('test', D.era != '2019-21'), ('2022-23', D.era == '2022-23'), ('2024-26', D.era == '2024-26')):
        g = D[sel & D[c].notna()]; on = g[c] > 0
        if on.sum() < 20: out += f'| {per}: n_on={int(on.sum())} '; continue
        f = sm.OLS(g.y, sm.add_constant(on.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.day)[0]}); rr[per] = (f.params.iloc[1], f.tvalues.iloc[1])
        out += f'| {per}: on{int(on.sum()):5d}/{len(g):5d} {f.params.iloc[1]*100:+6.2f}pp t{f.tvalues.iloc[1]:+5.1f} med {g.y[on].median()*100:+5.1f}/{g.y[~on].median()*100:+5.1f} '
    print(out); te = rr.get('test')
    if te and abs(te[1]) >= 2.7 and np.sign(te[0]) == sign and all(p in rr and np.sign(rr[p][0]) == sign for p in ('train', '2022-23', '2024-26')): print(f'   >> ADMIT {c} t {te[1]:+.1f}')
for nm, D in (('LARGE 54', B), ('SMALL sub-$5', F)):
    D = tag(D.reset_index(drop=True)); D['era'] = R.eraof(D.day); print(f'\n===== {nm}: {len(D)} flips; with dividend history {D.PAYER.notna().mean():.0%}; payer-window {D.PAYER.mean():.0%}; RAISE {D.RAISE.mean():.1%} CUT {D.CUT.mean():.1%} FLAT {D.FLAT.mean():.1%}')
    for c, s in (('RAISE', 1), ('CUT', -1), ('FLAT', 1), ('PAYER', 1)): test(D, c, s)
