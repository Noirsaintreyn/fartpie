"""Report 737 (declared in IDEOLOGY.md 737): A) 4h tree learner robustness, B1) leveraged / inverse ETF context as learner inputs (4h, 1h),
B2) single-stock leveraged ETF context, descriptive. Needs scratch a720.pkl, daily660.pkl, lev737.pkl. Run from the repo root."""
import os, sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingClassifier
import statsmodels.api as sm
from report_689_reversal_regime import SP
from report_707_learner_largecap import clean
from report_713_dealer_learner import online
from report_718_intraday_learner import FEATS, ERA, day_cut, mstats, book

E3 = (('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))
SEMI = 'AMD AVGO ENPH LRCX MU NVDA QCOM SMCI'.split(); TECH = 'AAPL ADBE APP CRM CRWD IBM MSFT ORCL PANW PLTR'.split(); FIN = 'C COIN GS HOOD JPM PYPL'.split()
PAIR = {'SEMI': ('SOXL', 'SOXS', 'SOXX'), 'TECH': ('TECL', 'TECS', 'XLK'), 'FIN': ('FAS', 'FAZ', 'XLF'), 'OTHER': ('TQQQ', 'SQQQ', 'QQQ')}
SS = {'TSLA': ('TSLL', 'TSLS'), 'NVDA': ('NVDL', 'NVDS'), 'AAPL': ('AAPU', 'AAPD'), 'AMZN': ('AMZU', 'AMZD'), 'MSFT': ('MSFU', 'MSFD'), 'GOOGL': ('GGLL', 'GGLS'),
      'META': ('METU', 'METD'), 'PLTR': ('PLTU', 'PLTD'), 'MU': ('MUU', 'MUD'), 'AVGO': ('AVL', 'AVS'), 'AMD': ('AMDL', None), 'COIN': ('CONL', None), 'NFLX': ('NFXL', None), 'LLY': ('LLYX', None)}
ETF = ['MKT_LR', 'SPX_LR', 'SEC_LR', 'LEV_SHARE', 'SEC_SHARE']

def z60(x): x = x.replace([np.inf, -np.inf], np.nan); return (x - x.rolling(60, min_periods=40).mean()) / x.rolling(60, min_periods=40).std()
def sec(tk): return 'SEMI' if tk in SEMI else 'TECH' if tk in TECH else 'FIN' if tk in FIN else 'OTHER'

def etf_daily():
    L = pd.read_pickle(SP + 'lev737.pkl'); dv = {k: (v.Close * v.Volume).rename(k) for k, v in L.items()}
    for k in dv: dv[k].index = pd.DatetimeIndex(dv[k].index).tz_localize(None) if dv[k].index.tz is not None else pd.DatetimeIndex(dv[k].index)
    D = pd.concat(dv.values(), axis=1).sort_index()
    out = pd.DataFrame(index=D.index)
    out['MKT_LR'] = z60(np.log(D.TQQQ / D.SQQQ)); out['SPX_LR'] = z60(np.log(D.SPXL / D.SPXS)); out['LEV_SHARE'] = z60((D.TQQQ + D.SQQQ) / D.QQQ)
    for s, (b, r, one) in PAIR.items(): out[f'LR_{s}'] = z60(np.log(D[b] / D[r])); out[f'SH_{s}'] = z60((D[b] + D[r]) / D[one])
    return out, D

def prior(daily, dates):
    ix = daily.index.searchsorted(pd.DatetimeIndex(dates).normalize(), side='left') - 1; ok = ix >= 0
    return np.where(ok[:, None], daily.values[np.clip(ix, 0, None)], np.nan)

def prep(A, tf, F):
    T = A[A.tf == tf].sort_values('t').reset_index(drop=True)
    hw, hn = np.full(len(T), np.nan), np.zeros(len(T))
    for tk, g in T.groupby('tk'):
        ex = g.sort_values('exit'); xv, yv = ex.exit.values, ex.y.values
        for ix, e in zip(g.index, g.t.values): k = np.searchsorted(xv, e); mm = yv[max(0, k - 10):k]; hw[ix] = mm.mean() if len(mm) else np.nan; hn[ix] = len(mm)
    T['HWIN'], T['HN'] = hw, hn
    ev = T.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, np.zeros(len(T)); gw = gn = 0.0; p = 0
    for ix, (tk, e) in enumerate(zip(T.tk.values, T.t.values)):
        while p < len(ev) and ev[p][0] < e: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        b = gw / gn if gn else 0.3; pr[ix] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20)
    T['PRATE'] = pr
    P = prior(F, T.t.values); cols = list(F.columns); Fv = pd.DataFrame(P, columns=cols, index=T.index)
    T['MKT_LR'], T['SPX_LR'], T['LEV_SHARE'] = Fv.MKT_LR, Fv.SPX_LR, Fv.LEV_SHARE
    s = T.tk.map(sec); T['SEC_LR'] = [Fv.at[i, f'LR_{x}'] for i, x in zip(T.index, s)]; T['SEC_SHARE'] = [Fv.at[i, f'SH_{x}'] for i, x in zip(T.index, s)]
    AL = FEATS + ETF; X = T[AL].astype(float).replace([np.inf, -np.inf], np.nan).clip(-50, 50); T[AL] = X.fillna(X.median()).fillna(0)
    return T

def ogbm(T, feats, depth=3, n=100, lr=.05, window=300, seed=0):
    sc = pd.Series(np.nan, index=T.index); ex = T.sort_values('exit'); xv = ex.exit.values; day = T.t.dt.normalize()
    for d in np.sort(day.unique()):
        Wn = ex.iloc[:np.searchsorted(xv, d)].tail(window); today = T.index[day == d]
        if len(Wn) < window or Wn.y.nunique() < 2: continue
        m = GradientBoostingClassifier(n_estimators=n, max_depth=depth, learning_rate=lr, subsample=0.8, random_state=seed).fit(Wn[feats].values, Wn.y.values)
        sc[today] = m.predict_proba(T.loc[today, feats].values)[:, 1]
    return sc

def score(T, name, kind, feats, kw):
    return name, (online(T, 't', feats, window=kw.get('window', 300)) if kind == 'lr' else ogbm(T, feats, **kw))

def ecagr(r, a, b):
    x = r[(r.index.year >= a) & (r.index.year <= b)]; return mstats(x)[1] if len(x) > 20 else np.nan

def evaluate(S, v, cd, bdays):
    r, n = book(S[S[v] >= S[v + '_c']], v, bdays); return r, n

def boot_p(a, b, bdays, n=2000):
    mon = bdays.to_period('M'); blocks = [np.where(mon == m)[0] for m in mon.unique()]; g = np.random.default_rng(7); out = []
    for _ in range(n):
        ix = np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))]); out.append(mstats(a.values[ix])[0] > mstats(b.values[ix])[0])
    return np.mean(out)

def line(nm, r, n, ref=None):
    c = mstats(r); s = f"  {nm:12s} trades {n:4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ecagr(r, a, b):+.1%}" for e, (a, b) in E3)
    return s, c

def replace(r, rb, bdays):
    c, cb = mstats(r), mstats(rb); ne = sum(ecagr(r, a, b) >= ecagr(rb, a, b) for _, (a, b) in E3 if not np.isnan(ecagr(rb, a, b))); p = boot_p(r, rb, bdays)
    return (c[0] > cb[0] and c[2] >= cb[2] and ne >= 2 and p >= .8), ne, p

if __name__ == '__main__':
    A = pd.read_pickle(SP + 'a720.pkl'); A['t'] = pd.to_datetime(A.t); A['exit'] = pd.to_datetime(A.exit); A['y'] = (A.net > 0).astype(int)
    F, DV = etf_daily(); F0 = FEATS + ['PRATE']; F1 = F0 + ETF
    G = dict(depth=3, n=100, lr=.05, window=300, seed=0)
    NB = {'G0': G, 'd2': dict(G, depth=2), 'd4': dict(G, depth=4), 'n50': dict(G, n=50), 'n200': dict(G, n=200), 'lr.025': dict(G, lr=.025), 'lr.1': dict(G, lr=.1),
          'w200': dict(G, window=200), 'w500': dict(G, window=500), 's1': dict(G, seed=1), 's2': dict(G, seed=2)}
    for tf in os.getenv('TFS', '4h,1h').split(','):
        T = prep(A, tf, F); cd = 365 if tf == '4h' else 90
        jobs = [('BASE', 'lr', F0, {}), ('BASE_ETF', 'lr', F1, {}), ('G0_ETF', 'gbm', F1, G)] + [(k, 'gbm', F0, v) for k, v in (NB.items() if tf == '4h' else [('G0', G)])]
        res = Parallel(n_jobs=2)(delayed(score)(T, *j) for j in jobs)
        for nm, sc in res: T[nm] = sc; T[nm + '_c'] = day_cut(T, nm, days=cd)
        main = ['BASE', 'BASE_ETF', 'G0', 'G0_ETF']
        S = T[T[main + [v + '_c' for v in main]].notna().all(axis=1)].copy(); st = S.t.min().normalize(); bdays = pd.bdate_range(st, S.exit.max().normalize())
        rall, nall = book(S, 'BASE', bdays, np.random.default_rng(1)); sa, ca = line('ALL', rall, nall)
        print(f"\n737 {tf}: {len(T)} long flips, scored from {st:%Y-%m-%d} ({len(S)})\n{sa}", flush=True)
        R = {}
        for v in main:
            r, n = evaluate(S, v, cd, bdays); R[v] = r; s, c = line(v, r, n); print(s, flush=True)
        ok, ne, p = replace(R['G0'], rall, bdays); c, cb = mstats(R['G0']), mstats(rall)
        print(f"  A  G0 vs ALL: eras CAGR >= {ne}/3, P {p:.0%}; G0 at ALL's volatility: CAGR {(np.prod(1 + R['G0'] * rall.std() / R['G0'].std()) ** (252 / len(rall)) - 1):+.1%} vs ALL {cb[1]:+.1%}")
        for a_, b_ in (('G0_ETF', 'G0'), ('BASE_ETF', 'BASE')):
            ok2, ne2, p2 = replace(R[a_], R[b_], bdays); print(f"  B1 {a_} vs {b_}: Sharpe {mstats(R[a_])[0]:.2f} vs {mstats(R[b_])[0]:.2f}, DD {mstats(R[a_])[2]:.1%} vs {mstats(R[b_])[2]:.1%}, eras {ne2}/3, P {p2:.0%} -> {'PASS' if ok2 else 'fail'}")
        if tf == '4h':
            print('  A neighbourhood (each on its own scored flips vs ALL on the same flips):'); beat = 0
            for k in NB:
                Sk = T[T[k].notna() & T[k + '_c'].notna()].copy(); bk = pd.bdate_range(Sk.t.min().normalize(), Sk.exit.max().normalize())
                ra, _ = book(Sk, k, bk, np.random.default_rng(1)); rk, nk = evaluate(Sk, k, cd, bk); c, cb = mstats(rk), mstats(ra); w = c[0] > cb[0] and c[2] >= cb[2]; beat += w
                print(f"    {k:7s} from {Sk.t.min():%Y-%m} trades {nk:3d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} DD {c[2]:.1%} vs ALL {cb[1]:+.1%} / {cb[0]:.2f} / {cb[2]:.1%} -> {'beats' if w else 'no'}", flush=True)
            print(f"  A RESULT: G0 REPLACE vs ALL {'yes' if ok else 'no'} (eras {ne}/3, P {p:.0%}); configs beating ALL on Sharpe with DD no worse {beat}/11 -> {'PASS' if ok and beat >= 8 else 'FAIL'}")
    # ---------------- B2 single-stock leveraged ETFs, descriptive
    RAW = pd.read_pickle(SP + 'daily660.pkl'); rows = []
    B = A[A.tk.isin(SS) & (A.t >= '2022-09-01')].copy(); B['run'] = B.groupby('tf').net.transform(lambda x: (x >= x.quantile(.9)).astype(float))
    for tk, (bu, be) in SS.items():
        if tk not in RAW or bu not in DV: continue
        q = clean(RAW[tk]); sv = (q.close * q.volume); sv.index = pd.DatetimeIndex(pd.to_datetime(sv.index)); sv.index = sv.index.tz_localize(None) if sv.index.tz is not None else sv.index
        f = pd.DataFrame(index=DV.index); f['SS_SHARE'] = z60(((DV[bu] + (DV[be] if be else 0)) / sv.reindex(DV.index)))
        f['SS_LR'] = z60(np.log(DV[bu] / DV[be])) if be else np.nan
        g = B[B.tk == tk]; P = prior(f, g.t.values); rows.append(g.assign(SS_SHARE=P[:, 0], SS_LR=P[:, 1]))
    B = pd.concat(rows); B['m'] = B.t.dt.to_period('M').astype(str)
    print(f"\n737 B2: {len(B)} long flips (15m/1h/4h) on {B.tk.nunique()} names with single-stock leveraged ETFs, 2022-09 -> {B.t.max():%Y-%m}")
    for f in ('SS_LR', 'SS_SHARE'):
        x = B[B[f].notna()].copy(); x['q'] = pd.qcut(x[f], 3, labels=['low', 'mid', 'high'])
        for era, (a, b) in (('22-23', (2022, 2023)), ('24-26', (2024, 2026))):
            y = x[x.t.dt.year.between(a, b)]; gtab = y.groupby('q').agg(n=('net', 'size'), net=('net', 'mean'), run=('run', 'mean'))
            z = y[y.q != 'mid']; X = sm.add_constant((z.q == 'high').astype(float)); tn = sm.OLS(z.net.values, X).fit(cov_type='cluster', cov_kwds={'groups': z.m.values}).tvalues.iloc[1]
            tr = sm.OLS(z.run.values, X).fit(cov_type='cluster', cov_kwds={'groups': z.m.values}).tvalues.iloc[1]
            print(f"  {f:8s} {era}: " + ' | '.join(f"{i} n {r.n} net {r.net:+.2%} runners {r.run:.0%}" for i, r in gtab.iterrows()) + f" | high-low t net {tn:+.1f}, runners {tr:+.1f}")
