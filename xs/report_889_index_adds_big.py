"""889: index additions in the S&P 500 / 400 / 600, quarterly-schedule phases + vector pairing (IDEOLOGY 889)."""
import io, sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
D6 = pd.read_pickle(S + 'daily660.pkl'); D7 = pd.read_pickle('/home/claude/data772/daily.pkl'); FR = pd.read_pickle('/home/claude/data808/fresh809.pkl'); ALL = {**D6, **D7, **FR}
def dn(z):
    z = z.rename(columns=str.lower)[['open', 'close']].dropna(); z.index = pd.to_datetime(z.index).tz_localize(None) if getattr(z.index, 'tz', None) is not None else pd.to_datetime(z.index); z.index = z.index.normalize()
    return z[~z.index.duplicated()].sort_index()
import yfinance as yf
ETF = {}
for t in ('SPY', 'MDY', 'IJR'):
    x = yf.download(t, start='2017-06-01', progress=False, auto_adjust=True); x.columns = [c[0] if isinstance(c, tuple) else c for c in x.columns]; ETF[t] = dn(x)
EV = []
T5 = pd.read_html(io.StringIO(open('/home/claude/data888/w_List_of_S_26P_500_companies.html').read()))[0]
for _, r in T5.iterrows():
    d = pd.to_datetime(r['Date added'], errors='coerce')
    if pd.notna(d) and pd.Timestamp('2018-01-01') <= d <= pd.Timestamp('2026-10-15'): EV.append(dict(tk=str(r['Symbol']).replace('.', '-'), eff=d, idx='500', reason=''))
for nm in ('400', '600'):
    T = pd.read_html(io.StringIO(open(f'/home/claude/data888/w_List_of_S_26P_{nm}_companies.html').read()))[1]; T.columns = ['date', 'add', 'add_name', 'rem', 'rem_name', 'reason']
    for _, r in T.iterrows():
        d = pd.to_datetime(str(r['date']), errors='coerce')
        if pd.notna(d) and pd.Timestamp('2018-01-01') <= d <= pd.Timestamp('2026-10-15') and isinstance(r['add'], str) and r['add'].strip() and r['add'] != 'nan':
            EV.append(dict(tk=r['add'].strip().replace('.', '-'), eff=d.normalize(), idx=nm, reason=str(r['reason'])))
E = pd.DataFrame(EV).drop_duplicates(['tk', 'eff', 'idx'])
def third_fri(y, m): return pd.date_range(f'{y}-{m:02d}-01', periods=31, freq='D').to_series().pipe(lambda s: s[(s.dt.dayofweek == 4) & (s.dt.month == m)]).iloc[2]
def first_fri(y, m): return pd.date_range(f'{y}-{m:02d}-01', periods=7, freq='D').to_series().pipe(lambda s: s[s.dt.dayofweek == 4]).iloc[0]
E['quarterly'] = [(e.month in (3, 6, 9, 12)) and (0 < (e - third_fri(e.year, e.month)).days <= 4) for e in E.eff]
E['ann'] = [first_fri(e.year, e.month) if q else pd.NaT for e, q in zip(E.eff, E.quarterly)]
E['migr'] = E.reason.str.contains('moved|S&P 400|S&P 600|SmallCap|MidCap|S&P 500|migrat|demot|promot', case=False, regex=True)
print(f"events: {len(E)} ({E.idx.value_counts().to_dict()}); quarterly {E.quarterly.sum()}; with daily data {E.tk.isin(ALL).sum()}")
rows = []
for _, r in E.iterrows():
    if r.tk not in ALL: continue
    z = dn(ALL[r.tk]); m = ETF[{'500': 'SPY', '400': 'MDY', '600': 'IJR'}[r.idx]]; days = z.index.intersection(m.index)
    if len(days) < 30 or r.eff <= days[0] + pd.Timedelta('20D') or r.eff > days[-1]: continue
    after = days[days >= r.eff]; before = days[days < r.eff]
    if len(after) < 6 or len(before) < 8: continue
    Em1, Em2, Em6, E5 = before[-1], before[-2], before[-6], after[min(5, len(after) - 1)]
    rel = lambda a, b, fa='close', fb='close': (z.loc[b, fb] / z.loc[a, fa] - 1) - (m.loc[b, fb] / m.loc[a, fa] - 1)
    o = dict(tk=r.tk, idx=r.idx, eff=r.eff, quarterly=r.quarterly, migr=bool(r.migr), P2=rel(Em2, Em1), P3=rel(Em1, E5), PRE=rel(Em6, Em2))
    if r.quarterly and pd.notna(r.ann):
        A = days[days <= r.ann]; A1 = days[days > r.ann]
        if len(A) and len(A1) and A1[0] < Em2:
            a, a1 = A[-1], A1[0]
            o.update(P0gap=(z.loc[a1, 'open'] / z.loc[a, 'close'] - 1) - (m.loc[a1, 'open'] / m.loc[a, 'close'] - 1), P0day=rel(a1, a1, 'open', 'close'), P1=rel(a1, Em2), a1=a1)
    o.update(Em1=Em1, E5=E5); rows.append(o)
R = pd.DataFrame(rows); R['yr'] = R.eff.dt.year; R = R[R.P2.abs() < .5]
def summ(X, lab):
    out = f"  {lab:44s} n {len(X):4d}"
    for c in ['P0gap', 'P0day', 'P1', 'PRE', 'P2', 'P3']:
        if c in X and X[c].notna().sum() >= 5: v = X[c].dropna().clip(-.5, .5); out += f" | {c} {v.mean():+.2%} (med {v.median():+.2%}, {(v > 0).mean():.0%}+)"
    print(out)
print("\nPHASES (stock minus its index ETF; values clipped at +-50%):")
for idx in ('500', '400', '600'):
    for q, ql in ((True, 'quarterly'), (False, 'off-cycle')):
        X = R[(R.idx == idx) & (R.quarterly == q)]
        if len(X) >= 5: summ(X, f"S&P {idx} {ql}")
for idx in ('400', '600'):
    for mg, ml in ((True, 'migration (from another S&P index)'), (False, 'new to the S&P family')):
        X = R[(R.idx == idx) & R.quarterly & (R.migr == mg)]
        if len(X) >= 5: summ(X, f"S&P {idx} quarterly, {ml}")
Q = R[R.quarterly]
print("  quarterly, all indexes, P1 run-up by year: " + ' '.join(f"{y} {g.P1.clip(-.5, .5).mean():+.1%} ({len(g)})" for y, g in Q.groupby('yr')))
# vector pairing
A = pickle.load(open('/home/claude/data833/flips837.pkl', 'rb'))['A']; A = A[A.side == 1].copy(); A['t'] = pd.to_datetime(A.t); A['day'] = A.t.dt.normalize(); A['net'] = A.pnl - .0002
A['ph'] = 'other'
for _, r in R.iterrows():
    sel = A.tk == r.tk
    if not sel.any(): continue
    win = A.day.between(r.eff - pd.Timedelta('45D'), r.E5 + pd.Timedelta('45D'))
    A.loc[sel & win, 'ph'] = 'near (excluded)'
    if pd.notna(r.get('a1', pd.NaT)): A.loc[sel & (A.day > r.a1) & (A.day <= r.Em1), 'ph'] = 'P1 run-up'
    else: A.loc[sel & (A.day > r.Em1 - pd.Timedelta('8D')) & (A.day <= r.Em1), 'ph'] = 'pre-effective (off-cycle)'
    A.loc[sel & (A.day >= r.eff) & (A.day <= r.E5), 'ph'] = 'P3 after'
names = set(R.tk); X = A[A.tk.isin(names)]
print(f"\nPAIRED WITH THE VECTOR - bull flips of the event names (vector exit), {len(names & set(A.tk))} names with flips:")
for (bk, tf), g in X.groupby(['book', 'tf']):
    print(f"  {bk} {tf}: " + ' | '.join(f"{ph} {len(h)} flips {h.net.mean():+.2%} (win {(h.net > 0).mean():.0%})" for ph, h in g.groupby('ph') if ph != 'near (excluded)'))
SC = A[A.book == 'sc'].copy().reset_index(drop=True); w = np.where(SC.ph == 'P1 run-up', 1.5, np.where(SC.ph == 'P3 after', .5, 1.0))
for nm, ww in (('BASE', np.ones(len(SC))), ('gate P1 x1.5 / P3 x0.5', w)):
    p = SC.net.values * ww; D = pd.Series(p).groupby(SC.day.values).sum(); D = D.reindex(pd.bdate_range(SC.day.min(), SC.day.max()), fill_value=0); eq = D.cumsum()
    print(f"  small-cap bull flips (1h + 4h) {nm:24s} sum {100 * D.sum() / (len(D) / 252):+.1f}%/yr | Sharpe {D.mean() / D.std() * np.sqrt(252):.3f} | max DD {100 * (eq - eq.cummax()).min():+.1f}%")
R.to_csv('xs/report_889_events.csv', index=False)
