"""Report 720 (declared in IDEOLOGY.md 720): random forest on the 54 large caps' 15m / 1h / 4h LONG flips, with options positioning / flow,
vol (ATRP, HAR, IV), volume at the flip and positioning inputs, aimed at RUNNERS (top-decile flips). Run from the repo root."""
import os, sys, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import UP, clean, bars15, daily_context
from report_718_intraday_learner import tf_bars, prior_vals, mstats, day_cut, book, COST, TF_LEN, NEXT, CTXF, PERF
from report_713_dealer_learner import dealer_series, naive, OWN, MKTD
from vector_pine import run_state_machine
from sklearn.ensemble import RandomForestClassifier

FLIPF = ['RISK', 'ATRP', 'RVOL', 'PUSH', 'STR', 'TOD', 'HTFS']; HAR = ['HRV1', 'HRV5', 'HRV22']; IVF = ['IVS', 'IVRV', 'HASIV']; VOLM = ['VTS', 'VVIXZ', 'VRP']
FEATS = FLIPF + HAR + IVF + OWN + ['SPY_GZ', 'SPY_GNEG', 'QQQ_GZ', 'QQQ_GNEG'] + VOLM + CTXF + PERF + ['DSTATE']
ERA = (('2018', (2018, 2018)), ('19-21', (2019, 2021)), ('20-21', (2020, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))
RF = dict(n_estimators=300, max_depth=6, min_samples_leaf=50, max_features='sqrt', class_weight='balanced_subsample', random_state=7, n_jobs=-1)

def build():
    cache = SP + 'a720.pkl'
    if os.path.exists(cache): return pd.read_pickle(cache)
    files = {os.path.basename(f).split('_15m_')[0]: f for f in sorted(glob.glob(UP + 'lse_ohlcv_cache/*_15m_*.parquet'))}; names = sorted(files)
    RAW = pd.read_pickle(SP + 'daily660.pkl'); ctx, per = daily_context(RAW, names); DREG, HR = {}, {}
    for tk in names:
        if tk not in RAW: continue
        q = clean(RAW[tk]); DREG[tk] = pd.Series(np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]), index=q.index)
        r = np.log(q.close).diff(); r2 = r ** 2
        HR[tk] = dict(HRV1=np.log(r.abs() + 1e-3), HRV5=np.log(np.sqrt(r2.rolling(5).mean()) + 1e-4), HRV22=np.log(np.sqrt(r2.rolling(22).mean()) + 1e-4), RV22A=np.sqrt(r2.rolling(22).mean() * 252))
    IV = {}
    for f in glob.glob('/home/claude/wt_main/live_data/gex/*.csv'):
        z = pd.read_csv(f, parse_dates=['date']).set_index('date').sort_index(); z.index = naive(z.index); IV[os.path.basename(f)[:-4]] = z.atm_iv.where(z.atm_iv > 0).dropna()
    spy = clean(RAW['SPY']); mk, own = dealer_series(spy.close)
    rows = []
    for tk in names:
        H = bars15(files[tk]); BB = {tf: tf_bars(H, tf) for tf in TF_LEN}; RG = {}
        for tf, B in BB.items():
            reg, lv, atr, _ = run_state_machine(B[['open', 'high', 'low', 'close']].assign(datetime=B.index)); RG[tf] = (np.asarray(reg), np.asarray(lv, float), np.asarray(atr, float))
        for tf, B in BB.items():
            reg, lv, atr = RG[tf]; o, c, v, end = B.open.values, B.close.values, B.volume.values.astype(float), B.end.values; n = len(B); nt = NEXT[tf]
            for i in np.where((reg == 1) & (np.r_[0, reg[:-1]] != 1))[0]:
                if i < 30 or not atr[i] > 0: continue
                j = i + 1
                while j < n and reg[j] == 1: j += 1
                if j >= n: continue
                e, x = pd.Timestamp(end[i]), pd.Timestamp(end[j]); stop = lv[i] - 0.35 * atr[i]; med = np.median(v[i - 20:i])
                if nt == 'D': hs = DREG[tk].iloc[DREG[tk].index.searchsorted(e.normalize()) - 1] if tk in DREG else np.nan
                else: k = np.searchsorted(BB[nt].end.values, end[i], side='right') - 1; hs = RG[nt][0][k] if k >= 0 else np.nan
                rows.append(dict(tk=tk, tf=tf, t=e, exit=x, net=c[j] / c[i] - 1 - 2 * COST, RISK=(c[i] - stop) / atr[i], ATRP=atr[i] / c[i], RVOL=v[i] / med if med > 0 else np.nan,
                                 PUSH=(c[i] / c[i - 8] - 1) / (atr[i] / c[i]), STR=(c[i] - o[i]) / atr[i], TOD=(e.hour * 60 + e.minute) - 570, HTFS=float(hs == 1) if pd.notna(hs) else np.nan))
        print(f'  {tk}', flush=True)
    A = pd.DataFrame(rows); d = A.t.dt.normalize().values
    for k in CTXF: A[k] = prior_vals(ctx[k], d)
    for k in MKTD + VOLM: A[k] = prior_vals(mk[k], d) if k in mk else np.nan
    for tk, g in A.groupby('tk'):
        dd = g.t.dt.normalize().values
        for k in PERF: A.loc[g.index, k] = prior_vals(per[tk][k], dd) if tk in per and per[tk][k] is not None else np.nan
        A.loc[g.index, 'DSTATE'] = (prior_vals(DREG[tk], dd) == 1).astype(float) if tk in DREG else np.nan
        if tk in HR:
            for k in HAR: A.loc[g.index, k] = prior_vals(HR[tk][k], dd)
        iv = prior_vals(IV[tk], dd) if tk in IV else np.full(len(g), np.nan); rv = prior_vals(HR[tk]['RV22A'], dd) if tk in HR else np.full(len(g), np.nan)
        A.loc[g.index, 'IVS'] = iv; A.loc[g.index, 'IVRV'] = iv / rv
        for k in OWN[:-1]: A.loc[g.index, k] = prior_vals(own[tk][k], dd) if tk in own and k in own[tk] else np.nan
    A['HASIV'] = A.IVS.notna().astype(float); A['HASG'] = A.OWN_GZ.notna().astype(float); A['y_'] = A.t.dt.year
    A.to_pickle(cache); return A

if __name__ == '__main__':
    A = build(); print(f"720: {len(A)} long flips; coverage: " + ', '.join(f"{k} {A[k].notna().mean():.0%}" for k in ('IVS', 'OWN_GZ', 'OWN_PCZ', 'SPY_GZ', 'HRV22', 'OWNCTA')), flush=True)
    trn = A.y_.between(2019, 2021) & (A.exit < '2022-01-01')
    for k in OWN[:-1] + ['IVS', 'IVRV']: A[k] = A[k].astype(float).clip(-10, 10).fillna(0)
    X = A[FEATS].astype(float).replace([np.inf, -np.inf], np.nan).clip(-50, 50); A[FEATS] = X.fillna(X[trn].median())
    lines = []
    for tf in TF_LEN:
        T = A[A.tf == tf].sort_values('t').reset_index(drop=True); tr = T.y_.between(2019, 2021) & (T.exit < '2022-01-01'); thr = T[tr].net.quantile(.9); T['RUN'] = (T.net >= thr).astype(int)
        rf = RandomForestClassifier(**RF).fit(T.loc[tr, FEATS], T.loc[tr, 'RUN']); T['FROZEN'] = rf.predict_proba(T[FEATS])[:, 1]
        imp = pd.Series(rf.feature_importances_, index=FEATS).sort_values(ascending=False)
        T['ROLL'] = np.nan
        for m in pd.date_range('2020-01-01', T.t.max(), freq='MS'):
            W = T[(T.exit < m) & (T.exit >= m - pd.Timedelta(days=730))]; cur = (T.t >= m) & (T.t < m + pd.offsets.MonthBegin(1))
            if cur.any() and W.RUN.nunique() == 2: T.loc[cur, 'ROLL'] = RandomForestClassifier(**RF).fit(W[FEATS], W.RUN).predict_proba(T.loc[cur, FEATS])[:, 1]
        cd = 365 if tf == '4h' else 90
        for mdl in ('FROZEN', 'ROLL'): T[mdl + '_c'] = day_cut(T, mdl, days=cd)
        print(f"\n{tf} LONG: {len(T)} flips, runner threshold {thr:+.2%} (2019-21 top decile), runner share by year " + ' '.join(f"{y} {g.RUN.mean():.0%}" for y, g in T.groupby('y_')))
        print('  FROZEN top inputs: ' + ', '.join(f"{k} {v:.3f}" for k, v in imp.head(10).items()))
        for mdl, eras in (('FROZEN', ('2018', '19-21', '22-23', '24-26')), ('ROLL', ('20-21', '22-23', '24-26'))):
            S = T[T[mdl].notna() & T[mdl + '_c'].notna()].copy(); top = S[mdl] >= S[mdl + '_c']; caps, parts = [], []
            for n in eras:
                a, b = dict(ERA)[n]; m = S.y_.between(a, b); r = m & (S.RUN == 1); cap = top[r].mean() if r.sum() >= 10 else np.nan
                if not (mdl == 'FROZEN' and n == '19-21'): caps.append(cap)
                parts.append(f"{n}{'(train)' if mdl == 'FROZEN' and n == '19-21' else ''} capture {cap:.0%} | top20 {S[m & top].net.mean():+.2%} vs all {S[m].net.mean():+.2%}")
            print(f"  {mdl}: " + ' ; '.join(parts))
            B = S[~S.y_.between(2019, 2021)] if mdl == 'FROZEN' else S; bdays = pd.bdate_range(B.t.min().normalize(), B.exit.max().normalize())
            rall, _ = book(B, mdl, bdays, np.random.default_rng(1)); rnd = []
            for i in range(50):
                g = np.random.default_rng(300 + i); keep = g.random(len(B)) < .2; rnd.append(mstats(book(B[keep], mdl, bdays, g)[0].values)[0])
            r, ntr = book(B[B[mdl] >= B[mdl + '_c']], mdl, bdays); cs, ca = mstats(r.values), mstats(rall.values)
            mon = bdays.to_period('M'); blocks = [np.where(mon == q)[0] for q in mon.unique()]; g = np.random.default_rng(7)
            bs = np.array([[mstats(v[ix])[0] for v in (r.values, rall.values)] for ix in (np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))]) for _ in range(2000))])
            pb = np.mean(bs[:, 0] > bs[:, 1]); ok = all(pd.notna(c) and c >= .30 for c in caps) and cs[0] > np.quantile(rnd, .9) and pb >= .8
            line = (f"{tf} {mdl} book{' (test years only)' if mdl == 'FROZEN' else ''}: trades {ntr} | CAGR {cs[1]:+.1%} Sharpe {cs[0]:.2f} maxDD {cs[2]:.1%} | ALL flips {ca[1]:+.1%} / {ca[0]:.2f} / {ca[2]:.1%} | "
                    f"random-20% Sharpe median {np.median(rnd):.2f} 90th {np.quantile(rnd, .9):.2f} | P(beats ALL) {pb:.0%} -> {'PASS' if ok else 'fail'}")
            print('  ' + line, flush=True); lines.append(line)
    print('\nSUMMARY\n' + '\n'.join(lines))
