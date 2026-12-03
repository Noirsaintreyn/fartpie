"""Report 615 (Dec 3 2026, Rey: 'manipulation before we push: the vector is a pivot breakout, so it falls to manipulation badly'). DECLARED BEFORE RESULTS.
Idea: the vector flips when price breaks above a pivot-defined level. Manipulation = the market first SWEEPS the obvious pivot low (stops under it), reclaims it, and only then pushes; a flip that comes WITHOUT that sweep is a naked breakout through resting liquidity and is the one that gets faded (the 'chop out'). 
Definitions (daily bars, point in time at the flip-day close, scale-free in ATR14):
 PIVOT P = the most recent fractal swing low (3 bars each side, confirmed) that is at least 10 bars before the flip bar, so the sweep itself cannot be the pivot.
 SWEEP = within the 10 bars up to and including the flip bar, some LOW < P - 0.25 ATR (stops taken, beyond noise) AND the flip-bar CLOSE > P (reclaimed). 
 NAKED = flip-bar close >= highest high of the prior 30 bars (a clean breakout of the range high) and no SWEEP.
 Also the failure measure FAIL5 = the trade lost money and the vector flipped back within 7 calendar days (the chop-out), small caps only (hold is known).
Hypotheses (declared direction): SWEEP flips have a LOWER FAIL5 rate and a HIGHER net return than flips without sweep; NAKED flips have the HIGHEST FAIL5 rate and the LOWEST net return. 
Books: SMALL gated daily flips (report 608 population, 638; entry next open, vector exit, net of 1%, features at the flip-day close); LARGE b302 (12,360, ret; features at the session before entry). Read by era train 2019-21 | test | 22-23 | 24-26, cluster by month, bar = same sign in train, 22-23, 24-26 and pooled test |t| >= 2.8 (SWEEP and NAKED on net, on FAIL5: 4-6 looks per book). Prevalence reported; if SWEEP is rare (<5%) say so.
"""
import sys, pickle, numpy as np, pandas as pd, statsmodels.api as sm, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); import report_561_anchored_vwap_flips as R
SC = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'; K = 3
def feats(q):
    q = q[['high', 'low', 'close', 'volume']].dropna(); q = q[q.volume > 0]; H, L, C = q.high.values, q.low.values, q.close.values; n = len(q)
    pc = np.r_[np.nan, C[:-1]]; tr = pd.Series(np.nanmax(np.c_[H - L, np.abs(H - pc), np.abs(L - pc)], axis=1)); a14 = tr.rolling(14).mean().values
    sw = np.zeros(n, bool)
    for i in range(K, n - K): sw[i] = L[i] == L[i - K:i + K + 1].min()
    swi = np.where(sw)[0]; hh30 = pd.Series(H).rolling(30).max().shift(1).values; sweep = np.zeros(n, bool); naked = np.zeros(n, bool); ok = np.zeros(n, bool)
    for j in range(40, n):
        c = swi[(swi <= j - 10 - K)]                               # confirmed (i+K<=j-10) and >=10 bars before the flip bar
        if len(c) == 0 or not np.isfinite(a14[j]): continue
        P = L[c[-1]]; ok[j] = True; sweep[j] = (L[j - 9:j + 1].min() < P - .25 * a14[j]) and C[j] > P; naked[j] = (C[j] >= hh30[j]) and not sweep[j]
    return pd.DataFrame(dict(SWEEP=sweep, NAKED=naked, OK=ok), index=q.index)
def attach(D, bars, same_day):
    cache = {}; res = []
    for t, d in zip(D.tk, D.day):
        if t not in cache:
            q = bars(t); cache[t] = feats(q) if q is not None and len(q) > 80 else None
        f = cache[t]
        if f is None: res.append([np.nan] * 3); continue
        j = f.index.searchsorted(pd.Timestamp(d), side='right' if same_day else 'left') - 1
        res.append([float(f.iloc[j][c]) for c in ('SWEEP', 'NAKED', 'OK')] if j >= 0 else [np.nan] * 3)
    D = pd.concat([D.reset_index(drop=True), pd.DataFrame(res, columns=['SWEEP', 'NAKED', 'OK'])], axis=1); D = D[D.OK == 1].copy()
    for c in ('SWEEP', 'NAKED'): D[c] = D[c] == 1; 
    D['OTHER'] = ~D.SWEEP & ~D.NAKED; return D
def report(D, ys, name):
    D['era'] = R.eraof(D.day); D['m'] = D.day.dt.to_period('M'); print(f'\n===== {name}: n {len(D)}; prevalence SWEEP {D.SWEEP.mean()*100:.0f}% NAKED {D.NAKED.mean()*100:.0f}% other {D.OTHER.mean()*100:.0f}%')
    for y, lab in ys:
        print(f'  -- {lab}: level by group (mean) and group minus the rest (pp), eras train | test | 22-23 | 24-26')
        print('     means: ' + '  '.join(f'{g}: {D[D[g]][y].mean()*100:+7.2f}' for g in ('SWEEP', 'NAKED', 'OTHER')))
        for c in ('SWEEP', 'NAKED'):
            out = f'   {c:<6}'; rr = {}
            for per, sel in (('train', D.era == '2019-21'), ('test', D.era != '2019-21'), ('22-23', D.era == '2022-23'), ('24-26', D.era == '2024-26')):
                g = D[sel]; on = g[c]
                if on.sum() < 12 or (~on).sum() < 12: out += f'| {per}: n/a (on {int(on.sum())}) '; continue
                f = sm.OLS(g[y], sm.add_constant(on.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.m)[0]}); rr[per] = (f.params.iloc[1], f.tvalues.iloc[1]); out += f'| {per}: on {int(on.sum()):4d} {f.params.iloc[1]*100:+7.2f}pp t{f.tvalues.iloc[1]:+5.1f} '
            print(out); te = rr.get('test')
            if te and abs(te[1]) >= 2.8 and all(p in rr and np.sign(rr[p][0]) == np.sign(te[0]) for p in ('train', '22-23', '24-26')): print(f'   >> ADMIT {c} on {lab}: test t {te[1]:+.1f}')
T = pd.read_pickle(SC + 't608.pkl'); T = T[T.tf == 'D'].copy(); T['y'] = T.gross - .01; T['fail5'] = ((T.gross < 0) & (T.hold <= 7)).astype(float); T['day'] = T.t.dt.normalize(); W = pickle.load(open(SC + 'ext/wide_daily_ohlcv.pkl', 'rb'))
S = attach(T[['tk', 'day', 'y', 'fail5']], lambda t: W.get(t), True); report(S, [('y', 'net per trade'), ('fail5', 'FAIL5 rate (lost and flipped back within 7d)')], 'SMALL gated daily flips')
B = pd.read_parquet(R.S + 'b302.parquet'); B['day'] = pd.to_datetime(B.entry).dt.normalize(); B['y'] = B.ret; B['dn5'] = (B.ret < -.05).astype(float); L = attach(B[['tk', 'day', 'y', 'dn5']], R.daily_large, False); report(L, [('y', 'return per flip'), ('dn5', 'share losing more than 5%')], 'LARGE b302')
