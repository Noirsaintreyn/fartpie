"""Nov 30 2026 (Rey: run the free SEC quarterly-facts test): earnings surprise (seasonal random walk), revenue acceleration, margin change as flip selection tags, point in time by SEC 'filed' date (usable from the next session after filing).
Quarterly = discrete 80-100 day duration facts (Q1-Q3 10-Qs; Q4 not discrete in 10-K so a flip after a 10-K uses the Q3 filing if <=120 days old, else untagged).
Tags (declared): S1 SUE>0 = diluted EPS_q > EPS_q-4 (seasonal RW, no analyst data); S2 revenue yoy growth_q > growth_q-1 (acceleration); S3 gross (else operating) margin_q > margin_q-4; COMP = share of the 3 ON. Books: large-cap daily flips (b302 ret, 54 names) and small sub-$5 flips (flip_history r winsorized). 4 tests x 2 books = 8, Bonferroni |t|>=2.7 in test, same sign train, same sign 2022-23 and 2024-26. ON-minus-OFF date-clustered (cell from 561); COMP reported top-third vs bottom-third-of-available by ON count."""
import sys, json, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); import report_561_anchored_vwap_flips as R
REV = ['RevenueFromContractWithCustomerExcludingAssessedTax', 'Revenues', 'SalesRevenueNet']
def q(g, keys):
    rows = []
    for k in keys:
        if k not in g: continue
        for u in g[k]['units'].values():
            for r in u:
                if 'start' not in r: continue
                dd = (pd.Timestamp(r['end']) - pd.Timestamp(r['start'])).days
                if 80 <= dd <= 100: rows.append((pd.Timestamp(r['end']), pd.Timestamp(r['filed']), r['val']))
        if rows: break
    if not rows: return None
    d = pd.DataFrame(rows, columns=['end', 'filed', 'v']).sort_values('filed').drop_duplicates('end', keep='first'); return d.set_index('end').sort_index()
def prior(d, e, n=0):
    t = e - pd.Timedelta(days=364) if n == 0 else None; return t
def yoy(s, e):
    t = e - pd.Timedelta(days=365); c = s.index[(abs((s.index - t).days) <= 20)]; return s.v[c[0]] if len(c) else np.nan
def prevq(s, e):
    c = s.index[(s.index < e) & ((e - s.index).days <= 110)]; return c.max() if len(c) else None
def panel(path):
    f = json.load(open(path))['facts']['us-gaap']; eps = q(f, ['EarningsPerShareDiluted']); rev = q(f, REV); gp = q(f, ['GrossProfit']); oi = q(f, ['OperatingIncomeLoss']); out = []
    if eps is None: return out
    for e, r in eps.iterrows():
        s1 = r.v > yoy(eps, e) if not np.isnan(yoy(eps, e)) else np.nan; s2 = np.nan; s3 = np.nan; fl = r.filed
        if rev is not None and e in rev.index:
            pe = prevq(rev, e); y0 = yoy(rev, e)
            if pe is not None and y0 == y0 and y0 > 0:
                y1 = yoy(rev, pe); 
                if y1 == y1 and y1 > 0: s2 = float(rev.v[e] / y0 - 1 > rev.v[pe] / y1 - 1)
            for m in (gp, oi):
                if m is not None and e in m.index and y0 == y0 and y0 > 0:
                    ym = yoy(m, e)
                    if ym == ym: s3 = float(m.v[e] / rev.v[e] > ym / y0); break
        out.append((fl, e, float(s1) if s1 == s1 else np.nan, s2, s3))
    return out
def attach(D, tkc, dcol, folder):
    P = {}; res = []
    for tk in D[tkc].unique():
        p = f'data/fund/{folder}/{tk}.json'
        if os.path.exists(p):
            try: P[tk] = pd.DataFrame(panel(p), columns=['filed', 'end', 'S1', 'S2', 'S3']).sort_values('filed')
            except Exception: pass
    for i, r in D.iterrows():
        p = P.get(r[tkc]); v = [np.nan] * 3
        if p is not None and len(p):
            k = p[p.filed < pd.Timestamp(r[dcol]) - pd.Timedelta(days=0)]
            if len(k) and (pd.Timestamp(r[dcol]) - k.filed.iloc[-1]).days <= 120: v = list(k[['S1', 'S2', 'S3']].iloc[-1])
        res.append(v)
    T = pd.DataFrame(res, index=D.index, columns=['S1', 'S2', 'S3']); D = D.join(T); D['n_av'] = T.notna().sum(axis=1); D['comp'] = T.sum(axis=1, skipna=True) / D.n_av.replace(0, np.nan); return D
def run(name, D, y):
    D = D.copy(); D['day'] = pd.to_datetime(D['d']); D['era'] = R.eraof(D.d); D['elig'] = True
    print(f'\n===== {name}: flips {len(D)}, with >=1 tag {int((D.n_av > 0).sum())}, all 3 {int((D.n_av == 3).sum())}; ON share S1 {D.S1.mean():.2f} S2 {D.S2.mean():.2f} S3 {D.S3.mean():.2f}')
    rows = []
    for c in ('S1', 'S2', 'S3', 'comp'):
        g = D[D[c].notna()]
        m = (g[c] > 0.5) if c != 'comp' else (g.comp >= 2 / 3)
        Dg = g.reset_index(drop=True); mm = m.reset_index(drop=True)
        if c == 'comp': lo = Dg.comp <= 1 / 3; Dg = Dg[mm | lo].reset_index(drop=True); mm = (Dg.comp >= 2 / 3)
        res = R.cell(Dg, mm, y); s = f'  {c:<5}'
        for kk, v in res.items(): s += f'| {kk[:7]:<7} ' + ('  n/a        ' if v is None else f'n{v[0]:5d} d{v[3]:+8.3f} t{v[4]:+5.1f} ') + ' '
        print(s); rows.append((name, c, res))
    return rows
B = pd.read_parquet(R.S + 'b302.parquet'); B['entry'] = pd.to_datetime(B.entry); B['d'] = B.entry.dt.normalize(); B = B[['tk', 'd', 'ret']].reset_index(drop=True)
F = pd.read_csv('flip_history.csv', parse_dates=['d']); F['rw'] = F.r.clip(F.r.quantile(.05), F.r.quantile(.95)); F = F[['tk', 'd', 'rw']]
ALL = run('LARGE-cap flips', attach(B, 'tk', 'd', 'sec'), 'ret') + run('SMALL sub-$5 flips', attach(F, 'tk', 'd', 'sec_small'), 'rw')
print('\n===== admit rule |t|>=2.7 test, same sign train, 22-23, 24-26')
for nm, c, res in ALL:
    te, tr, a, b = (res.get(k) for k in ('test', 'train 2019-21', '2022-23', '2024-26'))
    if te is None: continue
    sg = lambda v: None if v is None else np.sign(v[3])
    ok = abs(te[4]) >= 2.7 and tr and sg(tr) == sg(te) and a and sg(a) == sg(te) and b and sg(b) == sg(te)
    print(f'  {nm:<20} {c:<5} test t {te[4]:+.1f} {"ADMIT" if ok else ""}')
