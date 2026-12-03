"""Report 627 (Dec 3 2026, Rey: 'could we do daily flips on fundamental names for long term trades'). DECLARED BEFORE RESULTS.
Reading: a long-term book = daily vector flips (bot state machine, entry next open, vector-only exit, run until the vector turns, ~4 weeks median hold) taken ONLY on fundamentally strong companies. Universe: the 54 b302 large caps with SEC companyfacts on disk (small: names are few, so this is a quality-tilt test, not a screener build).
Quality (point-in-time): from 10-K facts by FILED date (first filing per period end, no restatement look-ahead, stale after 400d): gross margin, operating margin, ROE (NI/equity), FCF margin ((CFO-capex)/revenue), revenue growth YoY, low leverage (liabilities/assets). Composite = mean cross-sectional percentile rank among available names on the date (>= 3 metrics, >= 20 names). HIGH = top tercile, LOW = bottom tercile at the flip's entry date.
Hypothesis with mechanism: flips on high-quality names are cleaner (less distress whipsaw and gap-down risk; institutions buy dips in profitable compounders), so per-trade net is HIGHER than on low-quality names. Prior evidence: quality did not matter for sub-$5 flips (555) and fundamentals added nothing to the technical score (329) - the null is the prior; large caps are the untested place.
Test 1 (the declared claim): per-trade net (5bp round trip) HIGH minus LOW tercile, month-clustered t, bar |t| >= 2.8 on the test (2018 + 2022+) with the same sign in 2019-21, 2022-23, 2024-26. Test 2 (descriptive, no bar): equal-weight vector-gated daily strategy (long the name's close-to-close return while reg[t-1]==1, cash otherwise, 5bp per switch) vs equal-weight buy-and-hold, for ALL / HIGH / LOW membership: CAGR, maxDD, Sharpe (rf=0), time in market, by era. The point of Test 2 is whether the long-term flip book beats HOLDING quality, not just per-trade stats."""
import sys, json, glob, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/wt_main'); sys.path.insert(0, 'xs'); import daily_small as DS, report_561_anchored_vwap_flips as R
tks = sorted(pd.read_parquet(R.S + 'b302.parquet').tk.unique())
def facts(us, tags, unit='USD', dur=True):
    out = {}
    for tag in tags:
        for it in us.get(tag, {}).get('units', {}).get(unit, []):
            if it.get('form') not in ('10-K', '10-K/A') or it.get('fp') != 'FY': continue
            e = pd.Timestamp(it['end']); 
            if dur:
                if 'start' not in it or not (340 <= (e - pd.Timestamp(it['start'])).days <= 380): continue
            k = e; fl = pd.Timestamp(it['filed'])
            if k not in out or fl < out[k][1]: out[k] = (it['val'], fl)
    return out
REV = ['Revenues', 'RevenueFromContractWithCustomerExcludingAssessedTax', 'SalesRevenueNet', 'RevenueFromContractWithCustomerIncludingAssessedTax']
def metrics(tk):
    us = json.load(open(f'data/fund/sec/{tk}.json'))['facts'].get('us-gaap', {}); rev = facts(us, REV); gp = facts(us, ['GrossProfit']); oi = facts(us, ['OperatingIncomeLoss']); ni = facts(us, ['NetIncomeLoss']); cfo = facts(us, ['NetCashProvidedByUsedInOperatingActivities']); cap = facts(us, ['PaymentsToAcquirePropertyPlantAndEquipment', 'PaymentsToAcquireProductiveAssets'])
    eq = facts(us, ['StockholdersEquity'], dur=False); ass = facts(us, ['Assets'], dur=False); lia = facts(us, ['Liabilities'], dur=False); rows = []
    for e, (r, fl) in rev.items():
        if r <= 0: continue
        g = lambda d: d[e][0] if e in d else np.nan; pe = [k for k in rev if 350 <= (e - k).days <= 380]; gr = r / rev[pe[0]][0] - 1 if pe else np.nan
        rows.append(dict(filed=fl, gm=g(gp) / r, om=g(oi) / r, roe=g(ni) / g(eq) if g(eq) > 0 else np.nan, fcf=(g(cfo) - (g(cap) if e in cap else 0)) / r if e in cfo else np.nan, gr=gr, lev=-(g(lia) / g(ass)) if e in lia and e in ass else np.nan))
    return pd.DataFrame(rows, columns=['filed', 'gm', 'om', 'roe', 'fcf', 'gr', 'lev']).sort_values('filed')
M = {tk: metrics(tk) for tk in tks if os.path.exists(f'data/fund/sec/{tk}.json')}
cols = ['gm', 'om', 'roe', 'fcf', 'gr', 'lev']; days = pd.bdate_range('2017-06-01', '2026-11-30')
panel = {c: pd.DataFrame(index=days, columns=list(M), dtype=float) for c in cols}
for tk, m in M.items():
    if len(m) == 0: continue
    m = m.drop_duplicates('filed', keep='last').set_index('filed')
    for c in cols: s = m[c].reindex(days.union(m.index)).ffill().reindex(days); age = pd.Series(m.index, index=m.index).reindex(days.union(m.index)).ffill().reindex(days); panel[c][tk] = s.where((days - age).dt.days <= 400)
rk = {c: panel[c].rank(axis=1, pct=True) for c in cols}; nm = sum(rk[c].notna().astype(int) for c in cols); Q = sum(rk[c].fillna(0) for c in cols) / nm.replace(0, np.nan); Q = Q.where((nm >= 3)); cnt = Q.notna().sum(axis=1); Q = Q.where(cnt >= 20, np.nan)
tert = Q.rank(axis=1, pct=True); print(f'names with filings {sum(len(m)>0 for m in M.values())} of {len(M)}; quality available from {Q.dropna(how="all").index.min().date()}; median names/day {int(cnt[cnt>=20].median())}')
rows = []; D = {}
for tk in tks:
    if tk not in M: continue
    d = R.daily_large(tk); d.columns = [x.lower() for x in d.columns]; d = d[['open', 'high', 'low', 'close']].dropna()
    if len(d) < 300: continue
    reg = np.asarray(DS.run_state_machine(d.assign(datetime=d.index))[0]); D[tk] = (d, reg); O = d.open.values; ix = d.index; n = len(d); i = 1
    while i < n - 1:
        if reg[i] == 1 and reg[i - 1] != 1:
            e = i + 1; j = i + 1
            while j < n and reg[j] == 1: j += 1
            if j >= n - 1: break
            x = j + 1; rows.append(dict(tk=tk, t=ix[e], sig=ix[i], g=O[x] / O[e] - 1 - 5e-4, hold=(ix[x] - ix[e]).days)); i = j
        i += 1
T = pd.DataFrame(rows); T['q'] = [tert.at[s, tk] if s in tert.index else np.nan for tk, s in zip(T.tk, T.sig)]; T = T[T.q.notna()].copy(); T['grp'] = np.where(T.q >= 2 / 3, 'HIGH', np.where(T.q <= 1 / 3, 'LOW', 'MID')); y = T.t.dt.year; T['era'] = np.select([y == 2018, y <= 2021, y <= 2023], ['2018', '2019-21', '2022-23'], '2024-26'); T['mon'] = T.t.dt.strftime('%Y-%m')
def paired(a, b, mn=25):
    if len(a) < mn or len(b) < mn: return np.nan, np.nan
    d = (a.groupby('mon').g.mean() - b.groupby('mon').g.mean()).dropna(); return ((d.mean() * 100, d.mean() / (d.std() / np.sqrt(len(d)))) if len(d) > 3 and d.std() > 0 else (np.nan, np.nan))
print(f'\nTEST 1: {len(T)} flips with a quality tercile; hold median {T.hold.median():.0f}d')
for grp in ('HIGH', 'MID', 'LOW'): g = T[T.grp == grp]; print(f'  {grp:>4s} n {len(g):4d} net {g.g.mean()*100:+6.2f}% med {g.g.median()*100:+5.2f}% win {(g.g>0).mean()*100:3.0f}% hold {g.hold.median():4.0f}d')
H = T[T.grp == 'HIGH']; L = T[T.grp == 'LOW']; s = '  HIGH minus LOW (pp per trade, t): '
for per, sel in (('all', T.era != ''), ('test 2018+22+', T.era != '2019-21'), ('2019-21', T.era == '2019-21'), ('2022-23', T.era == '2022-23'), ('2024-26', T.era == '2024-26')): d, t = paired(H[sel[H.index]], L[sel[L.index]]); s += f'| {per} {d:+.2f} ({t:+.1f}) '
print(s)
# TEST 2 strategies
cl = pd.DataFrame({tk: v[0].close for tk, v in D.items()}).reindex(days).ffill(limit=3); ret = cl.pct_change(); gate = pd.DataFrame({tk: pd.Series(v[1], index=v[0].index) for tk, v in D.items()}).reindex(days).shift(1).eq(1).astype(float).where(ret.notna())
chg = gate.diff().abs().fillna(0)
def port(mask, label):
    m = mask.reindex(days).shift(1).fillna(False) & ret.notna() & tert.shift(1).notna().reindex(days).fillna(False) if mask is not None else ret.notna()
    w = m.astype(float); w = w.div(w.sum(axis=1).replace(0, np.nan), axis=0)
    bh = (w * ret.fillna(0)).sum(axis=1); vec = (w * (gate.fillna(0) * ret.fillna(0) - chg * 2.5e-4)).sum(axis=1); tim = (w * gate.fillna(0)).sum(axis=1)
    return bh.where(w.sum(axis=1) > 0).dropna(), vec.where(w.sum(axis=1) > 0).dropna(), tim.where(w.sum(axis=1) > 0).dropna()
def st(r):
    eq = (1 + r).cumprod(); yrs = len(r) / 252; return f'CAGR {((eq.iloc[-1])**(1/yrs)-1)*100:+5.1f}% maxDD {(eq/eq.cummax()-1).min()*100:+6.1f}% Sharpe {r.mean()/r.std()*np.sqrt(252):4.2f}'
tq = tert.shift(1)
print('\nTEST 2: equal-weight strategies (from first quality date), BUY&HOLD vs VECTOR-GATED (cash 0%), 5bp/switch')
for lab, mk in (('ALL', None), ('HIGH quality', tq >= 2 / 3), ('LOW quality', tq <= 1 / 3)):
    m = (tq.notna() & (mk if mk is not None else True)) if mk is not None else tq.notna(); w = (m & ret.notna()).astype(float); w = w.div(w.sum(axis=1).replace(0, np.nan), axis=0)
    bh = (w * ret.fillna(0)).sum(axis=1)[w.sum(axis=1) > 0]; vec = (w * (gate.fillna(0) * ret.fillna(0) - chg * 2.5e-4)).sum(axis=1)[w.sum(axis=1) > 0]; tim = (w * gate.fillna(0)).sum(axis=1)[w.sum(axis=1) > 0]
    print(f'{lab:13s} B&H  {st(bh)}\n{"":13s} VEC  {st(vec)} time in mkt {tim.mean()*100:3.0f}%')
    for e, (a, b) in (('2018-21', ('2018-01-01', '2021-12-31')), ('2022-23', ('2022-01-01', '2023-12-31')), ('2024-26', ('2024-01-01', '2026-12-31'))): print(f'{"":13s}   {e}: B&H {st(bh[a:b])} | VEC {st(vec[a:b])}')
