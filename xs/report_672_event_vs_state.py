"""Report 672 (declared in IDEOLOGY.md 672): event (flip-day entry) vs state (random later bull day), bull vs not-bull per day, market-adjusted."""
import sys, numpy as np, pandas as pd, warnings, statsmodels.api as sm
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
RAW = pd.read_pickle(SP + 'daily660.pkl')
for k, q in RAW.items(): q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index)
SPY = RAW['SPY'].dropna(subset=['open', 'close'])
C, NS = 0.0004, 20
ERAS = (('18', lambda y: y <= 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))
rng = np.random.default_rng(672)
FL, ST = [], []
for tk, q in RAW.items():
    if tk in ('SPY',): continue
    q = q.dropna(subset=['open', 'high', 'low', 'close']); q = q[(q.close > 0) & (q.open > 0) & (q.high >= q.low)]
    if len(q) < 400: continue
    ix = q.index; n = len(q); op, cl = q.open.values, q.close.values
    so = SPY.open.reindex(ix).values; sc = SPY.close.reindex(ix).values
    reg, lv, atr, _ = run_state_machine(q[['high', 'low', 'close']]); reg = np.asarray(reg); atrp = np.asarray(atr) / cl
    r = pd.Series(cl, index=ix).pct_change(); m = pd.Series(sc, index=ix).pct_change()
    beta = (r.rolling(252, min_periods=200).cov(m) / m.rolling(252, min_periods=200).var()).clip(0, 3).values   # through t (known at close t)
    dv = pd.Series(cl * q.volume.values, index=ix).rolling(20).median().values; hv = (atrp >= 0.0665) & (dv >= 5e5)
    def R(e, x, s, adj=True):
        """market-adjusted R for entry open e, exit open x, signal bar s."""
        ret = op[x] / op[e] - 1; mret = so[x] / so[e] - 1
        if adj:
            if not (beta[s] == beta[s]) or not (mret == mret): return np.nan
            ret = ret - beta[s] * mret
        return float(np.clip((ret - 2 * C) / atrp[s], -30, 60)) if atrp[s] > 0 else np.nan
    # T2 per-day state rows
    t = np.arange(252, n - 2)
    nxt = op[t + 2] / op[t + 1] - 1; mn = so[t + 2] / so[t + 1] - 1
    ok = (atrp[t] > 0) & np.isfinite(beta[t]) & np.isfinite(mn)
    ST.append(pd.DataFrame(dict(d=ix[t][ok], bull=(reg[t] == 1)[ok], hv=hv[t][ok], y=((nxt - beta[t] * mn) / atrp[t])[ok].clip(-30, 60), yr=(nxt / atrp[t])[ok].clip(-30, 60))))
    # flips
    for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
        if i < 252 or ix[i] < pd.Timestamp('2017-06-01') or i + 2 >= n: continue
        j = None
        for jj in range(i + 1, n):
            if reg[jj] != 1: j = jj; break
        if j is None or j + 1 >= n: continue
        x = j + 1; eA = i + 1
        row = dict(tk=tk, t=ix[i], hv=bool(hv[i]), RA=R(eA, x, i), RAraw=R(eA, x, i, False), udA=x - eA, bulln=j - 1 - i)
        ks = rng.integers(1, 21, size=NS)
        for s, k in enumerate(ks):
            if i + k <= j - 1:
                e = i + k + 1; row[f'RB{s}'] = R(e, x, i + k); row[f'RBraw{s}'] = R(e, x, i + k, False); row[f'udB{s}'] = x - e; row[f'k{s}'] = k
                row[f'GAP{s}'] = (np.clip(((op[e] / op[eA] - 1) - beta[i] * (so[e] / so[eA] - 1)) / atrp[i], -30, 60)) if beta[i] == beta[i] else np.nan
            else:
                row[f'RB{s}'] = np.nan; row[f'RBraw{s}'] = np.nan; row[f'udB{s}'] = np.nan; row[f'k{s}'] = k; row[f'GAP{s}'] = np.nan
        h = x - eA; pr = []
        if n - h - 2 > 253:
            for c in rng.integers(253, n - h - 1, size=NS):
                v = R(c, c + h, c - 1)
                if v == v: pr.append(v)
        row['PANY'] = np.mean(pr) if pr else np.nan
        FL.append(row)
F = pd.DataFrame(FL); S = pd.concat(ST, ignore_index=True)
for D in (F,): D['y'] = D.t.dt.year; D['mon'] = D.t.dt.to_period('M').astype(str); D['split'] = np.where((D.y >= 2019) & (D.y <= 2021), 'train', 'test')
S['yy'] = S.d.dt.year; S['mon'] = S.d.dt.to_period('M').astype(str); S['split'] = np.where((S.yy >= 2019) & (S.yy <= 2021), 'train', 'test')   # year in yy: y is the return
F.to_pickle(SP + 'e672F.pkl'); S.to_pickle(SP + 'e672S.pkl')
print(f'flips {len(F)} (HV {int(F.hv.sum())}); name-days {len(S)} (bull share {S.bull.mean():.0%})')

def cl_t(y, g, mon):
    X = sm.add_constant(g.astype(float)); m = sm.OLS(y, X).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(mon)[0]}); return m.params[1], m.tvalues[1]
def mean_t(y, mon):
    m = sm.OLS(y, np.ones(len(y))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(mon)[0]}); return m.params[0], m.tvalues[0]

for setn, Z in (('ALL', F), ('HV', F[F.hv])):
    for adj in ('', 'raw'):
        lab = 'market-adjusted' if adj == '' else 'RAW'
        print(f'\n=== T1 {setn} event (flip day) vs state (random bull day k in 1..20, same vector exit), {lab} R')
        print(f"  share of flips still bull at k: {np.mean([Z[f'RB{s}'].notna().mean() for s in range(NS)]):.0%}")
        for part in ('train', 'test'):
            z = Z[Z.split == part]; ra = z[f'RA{adj}']
            rb = np.nanmean([z[f'RB{adj}{s}'].mean() for s in range(NS)]); nb = np.mean([z[f'RB{adj}{s}'].notna().sum() for s in range(NS)])
            uda = ra.sum() / z.udA.sum() * 100; udb = np.nanmean([z[f'RB{adj}{s}'].sum() / z.loc[z[f'RB{adj}{s}'].notna(), f'udB{s}'].sum() * 100 for s in range(NS)])
            ts, ds, tu = [], [], []
            for s in range(NS):
                b = z[z[f'RB{adj}{s}'].notna()]
                y = np.r_[ra.values, b[f'RB{adj}{s}'].values]; g = np.r_[np.ones(len(z)), np.zeros(len(b))]; mon = np.r_[z.mon.values, b.mon.values]
                ok = np.isfinite(y); d, t = cl_t(y[ok], g[ok], mon[ok]); ds.append(d); ts.append(t)
                mA = z.groupby('mon').apply(lambda w: w[f'RA{adj}'].sum() / w.udA.sum() * 100); mB = b.groupby('mon').apply(lambda w: w[f'RB{adj}{s}'].sum() / w[f'udB{s}'].sum() * 100)
                dd = (mA - mB).dropna(); tu.append(dd.mean() / (dd.std() / np.sqrt(len(dd))))
            print(f'  {part:5s} A n {len(z)} R/trade {ra.mean():+.2f} R/100ud {uda:+.2f} | B n~{nb:.0f} R/trade {rb:+.2f} R/100ud {udb:+.2f} | A-B R/trade {np.median(ds):+.2f} [median t {np.median(ts):+.1f}, seeds {min(ts):+.1f}..{max(ts):+.1f}] | R/100ud monthly diff median t {np.median(tu):+.1f}')
        er = []
        for e, f in ERAS:
            z = Z[f(Z.y)]; er.append(z[f'RA{adj}'].mean() - np.nanmean([z[f'RB{adj}{s}'].mean() for s in range(NS)]))
        print('  eras A-B R/trade: ' + ' '.join(f'{x:+.2f}' for x in er))
    print(f'\n--- T1 {setn} descriptive: market-adjusted R between flip entry and later entry (first k sessions), surviving draws')
    for lo, hi in ((1, 5), (6, 10), (11, 20)):
        for part in ('train', 'test'):
            z = Z[Z.split == part]; v = np.concatenate([z.loc[(z[f'k{s}'] >= lo) & (z[f'k{s}'] <= hi), f'GAP{s}'].dropna().values for s in range(NS)])
            print(f'  k {lo:2d}-{hi:2d} {part:5s} mean {np.mean(v):+.2f} R (n draws {len(v)})', end=' |')
        print()
    print(f'\n--- T3 {setn} flips vs random ANY-date same-hold entries, market-adjusted (671 E2 re-check)')
    for part in ('train', 'test'):
        z = Z[(Z.split == part)].dropna(subset=['RA', 'PANY']); d, t = mean_t((z.RA - z.PANY).values, z.mon.values)
        print(f'  {part}: flip {z.RA.mean():+.2f} vs any-date {z.PANY.mean():+.2f} -> {d:+.2f} [t {t:+.1f}]')
    print('  eras: ' + ' '.join(f"{(Z[f(Z.y)].RA - Z[f(Z.y)].PANY).mean():+.2f}" for _, f in ERAS))

for setn, Z in (('ALL', S), ('HV days', S[S.hv])):
    for col, lab in (('y', 'market-adjusted'), ('yr', 'RAW')):
        print(f'\n=== T2 {setn} per-day R (next open-to-open / ATRP), bull vs not-bull, {lab}')
        for part in ('train', 'test'):
            z = Z[Z.split == part]; d, t = cl_t(z[col].values, z.bull.values, z.mon.values); mb, tb = mean_t(z.loc[z.bull, col].values, z.loc[z.bull, 'mon'].values); mn, tn = mean_t(z.loc[~z.bull, col].values, z.loc[~z.bull, 'mon'].values)
            print(f'  {part:5s} bull {mb*100:+.2f} [t {tb:+.1f}] not-bull {mn*100:+.2f} [t {tn:+.1f}] (R x100 per day) | bull minus not-bull {d*100:+.2f} [t {t:+.1f}] | n bull {int(z.bull.sum())} not {int((~z.bull).sum())}')
        print('  eras bull minus not-bull (x100): ' + ' '.join(f"{(Z[f(Z.yy) & Z.bull][col].mean() - Z[f(Z.yy) & ~Z.bull][col].mean())*100:+.2f}" for _, f in ERAS)
              + ' | bull alone: ' + ' '.join(f"{Z[f(Z.yy) & Z.bull][col].mean()*100:+.2f}" for _, f in ERAS))
