"""909e (declared in IDEOLOGY before results): HAR vol forecast / implied vol and expected move / implied move as a per-flip option filter. Run: python3 -I xs/report_909e_volmodel.py"""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
D = pd.read_pickle('/home/claude/data909/opt909d.pkl'); D = D[D.exit.isin(['VT1.0', 'VT1.5']) & np.isfinite(D.ret_c)].copy()
A = pd.concat([pd.read_pickle('/home/claude/data909/opt909.pkl'), pd.read_pickle('/home/claude/data909/opt909_D.pkl')])[['tk', 'te', 'var', 'iv', 'f']]
D = D.merge(A.drop_duplicates(['tk', 'te', 'var']), on=['tk', 'te', 'var'], how='left')
# HAR on daily close-to-close squared returns, pooled over the names, target = mean r^2 over the next 5 days
rows = []
for tk in sorted(D.tk.unique()):
    z = pd.read_parquet(f'/home/claude/data907/bars/{tk}_1d.parquet'); r2 = np.log(z.close / z.close.shift()) ** 2
    H = pd.DataFrame({'d': r2, 'w': r2.rolling(5).mean(), 'm': r2.rolling(22).mean(), 'y': r2[::-1].rolling(5).mean()[::-1].shift(-1)}); H['tk'] = tk; H['day'] = H.index; rows.append(H.reset_index(drop=True))
H = pd.concat(rows, ignore_index=True).dropna(subset=['d', 'w', 'm']); H['mon'] = H.day.dt.to_period('M')
fc = []
for m in sorted(H.mon.unique()):
    tr = H[(H.mon < m) & (H.mon >= m - 12)].dropna(subset=['y']); te = H[H.mon == m]
    if len(tr) < 1000: continue
    X = np.c_[np.ones(len(tr)), tr[['d', 'w', 'm']].values]; b = np.linalg.lstsq(X, tr.y.values, rcond=None)[0]
    p = np.c_[np.ones(len(te)), te[['d', 'w', 'm']].values] @ b; fc.append(pd.DataFrame({'tk': te.tk, 'day': te.day, 'har': np.sqrt(np.clip(p, 1e-8, None) * 252)}))
FC = pd.concat(fc, ignore_index=True); FC['day'] = FC.day.astype('datetime64[ns]') + pd.Timedelta('1D'); FC = FC.rename(columns={'day': 'hday'}).sort_values('hday').reset_index(drop=True)
D['pday'] = D.te.dt.normalize().astype('datetime64[ns]'); D = D.sort_values('pday')
D = pd.merge_asof(D.reset_index(drop=True), FC, left_on='pday', right_on='hday', by='tk', direction='backward')
D['S1'] = D.har / D.iv; D['S2'] = np.expm1(D.f) / (D.iv / np.sqrt(252))
y = D.te.dt.year; D['half'] = np.where(y.isin([2019, 2020, 2021]), 'train', 'test'); ERAS = ['18-19', '20-21', '22', '23-24', '25-26']; D['era'] = np.select([y <= 2019, y <= 2021, y == 2022, y <= 2024], ERAS[:4], ERAS[4])
print(f"trades with both signals: {D[['S1', 'S2']].notna().all(axis=1).mean():.0%} | median HAR vol {D.har.median():.0%} vs IV {D.iv.median():.0%} | corr(S1, S2) {D[['S1', 'S2']].corr().iloc[0, 1]:+.2f}")
# trailing-12-month top third, cut on earlier TOP flips (one row per flip: use W-ATM VT1.0 rows to set cuts per signal, then apply to every contract / exit)
base = D[(D['var'] == 'W-ATM') & (D.exit == 'VT1.0')].sort_values('te'); base['m'] = base.te.dt.to_period('M')
for s in ('S1', 'S2'):
    cuts = {}
    for m in sorted(base.m.unique()):
        w = base[(base.m < m) & (base.m >= m - 12)][s].dropna()
        if len(w) >= 100: cuts[m] = w.quantile(2 / 3)
    cm = D.te.dt.to_period('M').map(cuts).astype(float); D[s + '_top'] = np.where(cm.isna(), np.nan, (D[s] >= cm).astype(float))
print(f"\n{'contract':6s} {'exit':6s} {'filter':10s} | {'n':>5s} {'cons mean':>9s} {'median':>7s} {'win':>4s} | {'neutral':>7s} | {'train':>6s} {'test':>6s} | eras (cons mean) | verdict")
for vn in ('D-ATM', 'W-ATM', 'M-ATM'):
    for xn in ('VT1.0', 'VT1.5'):
        V = D[(D['var'] == vn) & (D.exit == xn) & D.S1_top.notna() & D.S2_top.notna()]; allm = V.ret_c.mean()
        for lab, g in (('all TOP', V), ('S1 HAR-VRP', V[V.S1_top == 1]), ('S2 EM/IV', V[V.S2_top == 1]), ('S1 low 2/3', V[V.S1_top == 0])):
            tr, te = g[g.half == 'train'].ret_c.mean(), g[g.half == 'test'].ret_c.mean(); er = [g[g.era == e].ret_c.mean() for e in ERAS]
            ok = lab.startswith('S') and 'low' not in lab and tr > 0 and te > 0 and sum(v > 0 for v in er if v == v) >= 4 and g.ret_c.mean() > allm
            print(f"{vn:6s} {xn:6s} {lab:10s} | {len(g):5d} {g.ret_c.mean():+9.1%} {g.ret_c.median():+7.1%} {(g.ret_c > 0).mean():4.0%} | {g.ret_n.mean():+7.1%} | {tr:+6.1%} {te:+6.1%} | " + ' '.join(f"{v:+.0%}" for v in er) + f" | {'PASS' if ok else ('' if not lab.startswith('S') or 'low' in lab else 'fail')}")
    print()
for s in ('S1', 'S2'):
    g = D[(D['var'] == 'W-ATM') & (D.exit == 'VT1.0')].dropna(subset=[s]); g['q'] = pd.qcut(g[s], 5, labels=False)
    print(f"{s} fifths (W-ATM VT1.0, whole-sample cuts, descriptive): " + ' | '.join(f"Q{int(k) + 1} cons {x.ret_c.mean():+.1%} neutral {x.ret_n.mean():+.1%} stock {x.stock_ret.mean():+.2%}" for k, x in g.groupby('q')))
D.to_pickle('/home/claude/data909/opt909e.pkl')
