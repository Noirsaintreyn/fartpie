"""Reports 740 A / 741 / 743 / 739b (IDEOLOGY 740-745): AFML sample weights + bet sizing, clustered inputs, microstructure inputs,
mixed-timeframe book robustness, on the 739 pooled large-cap long flips (15m / 1h / 4h).
  python xs/report_740_afml_lc.py score JOB [JOB ...]   -> caches each score series in scratch (resumable)
  python xs/report_740_afml_lc.py eval                  -> books + verdicts; saves daily return series for 744"""
import os, sys, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from scipy.stats import norm
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.ensemble import GradientBoostingClassifier
from report_689_reversal_regime import SP
from report_707_learner_largecap import UP
from report_718_intraday_learner import day_cut, mstats
from report_720_forest_runners import FEATS as F720
from report_736_vector_stories import LENS, load15

E3 = (('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))
TFS = ('15m', '1h', '4h'); K = 6; MICRO = ['AMIHUD', 'KYLE', 'ROLL', 'VPIN_BVC']
CACHE = SP + 'c740/'; os.makedirs(CACHE, exist_ok=True)

def micro_feats(A):
    files = {os.path.basename(f).split('_15m_')[0]: f for f in sorted(glob.glob(UP + 'lse_ohlcv_cache/*_15m_*.parquet'))}; out = []
    for tk, g in A.groupby('tk'):
        H = load15(files[tk]); m = H.index.hour * 60 + H.index.minute; H = H[(m >= 570) & (m < 960)]
        end = (H.index + pd.Timedelta('15min')).values; c = H.close.values; o = H.open.values; dv = c * H.volume.values
        r = np.r_[np.nan, np.diff(np.log(c))]; dp = np.r_[np.nan, np.diff(c)]
        res = np.full((len(g), 4), np.nan)
        for j, e in enumerate(g.t.values):
            k = np.searchsorted(end, e, side='right') - 1
            if k < 60: continue
            s = slice(k - 51, k + 1); rr, dd, vv, pp = r[s], dv[s], dp[s], c[k]
            ok = dd > 0
            res[j, 0] = np.log(np.nanmean(np.abs(rr[ok]) / dd[ok]) * 1e9 + 1e-12)
            x = np.sign(c[s] - o[s]) * np.sqrt(dd); xm = x - x.mean(); res[j, 1] = (xm @ (rr - np.nanmean(rr))) / (xm @ xm) * 1e4 if (xm @ xm) > 0 else np.nan
            cv = np.cov(vv[1:], vv[:-1])[0, 1]; res[j, 2] = 2 * np.sqrt(max(0.0, -cv)) / pp * 1e4
            sg = np.nanstd(vv); w = H.volume.values[k - 25:k + 1]; z = dp[k - 25:k + 1] / sg if sg > 0 else np.zeros(26)
            res[j, 3] = np.sum(w * np.abs(2 * norm.cdf(z) - 1)) / np.sum(w) if np.sum(w) > 0 else np.nan
        out.append(pd.DataFrame(res, columns=MICRO, index=g.index))
    return pd.concat(out)

def build():
    f = SP + 's740_T.pkl'
    if os.path.exists(f): return pd.read_pickle(f)
    A = pd.read_pickle(SP + 'a720.pkl'); A['t'] = pd.to_datetime(A.t); A['exit'] = pd.to_datetime(A.exit); A['y'] = (A.net > 0).astype(int)
    ST = pd.read_pickle(SP + 's736.pkl')[['tk', 't'] + [l + '_S' for l in LENS]]
    T = A.merge(ST.drop_duplicates(['tk', 't']), on=['tk', 't'], how='left').sort_values('t').reset_index(drop=True)
    for tf in TFS: T['TF_' + tf] = (T.tf == tf).astype(float)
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
    T = T.join(micro_feats(T)); print('micro features built', flush=True)
    FX = fx(); X = T[FX + MICRO].astype(float).replace([np.inf, -np.inf], np.nan).clip(-1e6, 1e6)
    T[FX + MICRO] = X.fillna(X.median()).fillna(0)
    # average uniqueness (pooled book): concurrency per business day
    d0 = T.t.dt.normalize().min(); days = pd.bdate_range(d0, T.exit.max().normalize()); di = {d: i for i, d in enumerate(days)}
    a = np.searchsorted(days.values, T.t.dt.normalize().values); b = np.searchsorted(days.values, T.exit.dt.normalize().values)
    cnt = np.zeros(len(days) + 1); np.add.at(cnt, a, 1); np.add.at(cnt, b + 1, -1); c = np.cumsum(cnt)[:-1]; inv = np.r_[0, np.cumsum(1 / np.maximum(c, 1))]
    T['UNIQ'] = (inv[b + 1] - inv[a]) / (b - a + 1)
    # 741 clusters, fitted on 2018 flips only
    T18 = T[T.t < '2019-01-01']; R = T18[FX].rank().corr().fillna(0).values.copy(); np.fill_diagonal(R, 1); Dm = np.clip(1 - np.abs(R), 0, None)
    lab = fcluster(linkage(squareform(Dm, checks=False), 'average'), t=0.6, criterion='distance'); mu, sd = T18[FX].mean(), T18[FX].std().replace(0, 1)
    Z = (T[FX] - mu) / sd; CL = []
    for k in np.unique(lab):
        mem = [FX[i] for i in np.where(lab == k)[0]]; sgn = np.sign(T18[mem].rank().corr()[mem[0]].fillna(1)).replace(0, 1)
        T[f'CL{k:02d}'] = (Z[mem] * sgn.values).mean(axis=1); CL.append((f'CL{k:02d}', mem))
    pd.to_pickle(CL, SP + 's740_clusters.pkl'); T.to_pickle(f); print(f'built {len(T)} flips, {len(CL)} clusters from {len(FX)} inputs', flush=True)
    return T

def fx(): return list(F720) + ['HWIN', 'HN', 'PRATE'] + [l + '_S' for l in LENS] + ['TF_' + tf for tf in TFS]

def ogbm(T, feats, window=300, runner=False, weight=None, seed=0):
    sc = pd.Series(np.nan, index=T.index); p0 = pd.Series(np.nan, index=T.index); ex = T.sort_values('exit'); xv = ex.exit.values; day = T.t.dt.normalize()
    for d in np.sort(day.unique()):
        Wn = ex.iloc[:np.searchsorted(xv, d)].tail(window); today = T.index[day == d]
        if len(Wn) < window: continue
        y = (Wn.net >= Wn.groupby('tf').net.transform(lambda x: x.quantile(.9))).astype(int) if runner else Wn.y
        if y.nunique() < 2: continue
        w = None
        if weight in ('uniq', 'both', 'decay'): w = Wn.UNIQ.values.copy()
        if weight in ('ret', 'both'): ar = np.abs(Wn.net.values); w = (ar / ar.mean()) * (w if w is not None else 1)
        if weight == 'decay': w = w * np.linspace(0.25, 1.0, len(Wn))
        if w is not None: w = w / w.mean()
        m = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=.05, subsample=.8, random_state=seed).fit(Wn[feats].values, y.values, sample_weight=w)
        sc[today] = m.predict_proba(T.loc[today, feats].values)[:, 1]; p0[today] = y.mean()
    return sc, p0

JOBS = {'G300': dict(), 'G300_UNIQ': dict(weight='uniq'), 'G300_RET': dict(weight='ret'), 'G300_BOTH': dict(weight='both'), 'G1500_DECAY': dict(window=1500, weight='decay'),
        'G300_CL': dict(feats='CL'), 'G300_MICRO': dict(feats='MICRO'),
        'R900': dict(window=900, runner=True), 'R900_s1': dict(window=900, runner=True, seed=1), 'R900_s2': dict(window=900, runner=True, seed=2),
        'R300': dict(window=300, runner=True), 'R1500': dict(window=1500, runner=True)}

def score_job(name):
    out = CACHE + name + '.pkl'
    if os.path.exists(out): print('cached', name); return
    T = build(); kw = dict(JOBS[name]); fs = kw.pop('feats', 'BASE')
    feats = fx() if fs == 'BASE' else (fx() + MICRO if fs == 'MICRO' else [c for c, _ in pd.read_pickle(SP + 's740_clusters.pkl')])
    sc, p0 = ogbm(T, feats, **kw); pd.to_pickle(pd.DataFrame({'s': sc, 'p0': p0}), out); print('done', name, flush=True)

# ---------------- evaluation
def ec(r, a, b):
    x = r[(r.index.year >= a) & (r.index.year <= b)]; return mstats(x)[1] if len(x) > 20 else np.nan

def bootp(a, b, bd, n=2000):
    mon = bd.to_period('M'); bl = [np.where(mon == m)[0] for m in mon.unique()]; g = np.random.default_rng(7)
    return np.mean([mstats(a.values[ix])[0] > mstats(b.values[ix])[0] for ix in (np.concatenate([bl[k] for k in g.integers(0, len(bl), len(bl))]) for _ in range(n))])

def wbook(D, key, bdays, rng=None, wcol=None, prio=None):
    """718 book (K slots, each trade 1/K of capital booked on its exit day) + optional size column (fraction of a slot) and priority column"""
    D = D.assign(_k=rng.random(len(D)) if rng is not None else -D[key])
    if prio is not None: D = D.assign(_k=-D[prio] * 10 + D._k)
    D = D.sort_values(['t', '_k'], kind='stable'); op = []; pnl = {}; n = 0
    w = D[wcol].values if wcol else np.ones(len(D))
    for e, x, r, ww in zip(D.t.values, D.exit.values, D.net.values, w):
        op = [o for o in op if o > e]
        if len(op) >= K: continue
        op.append(x); n += 1; dd = pd.Timestamp(x).normalize(); pnl[dd] = pnl.get(dd, 0.0) + r * ww / K
    return pd.Series(pnl).reindex(bdays).fillna(0.0), n

def verdict(r, rb, bd, vol_match=False):
    c, cb = mstats(r), mstats(rb)
    rr = r * (rb.std() / r.std()) if vol_match and r.std() > 0 else r
    ne = sum(ec(rr, a, b) >= ec(rb, a, b) for _, (a, b) in E3 if not np.isnan(ec(rb, a, b))); p = bootp(r, rb, bd)
    return (c[0] > cb[0] and c[2] >= cb[2] and ne >= 2 and p >= .8), ne, p

def fmt(nm, r, n):
    c = mstats(r); return f"  {nm:12s} trades {n:5d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)

def evaluate():
    T = build(); SC = {}
    for j in JOBS:
        f = CACHE + j + '.pkl'
        if os.path.exists(f): x = pd.read_pickle(f); T[j] = x.s; T[j + '_p0'] = x.p0; SC[j] = True
    SAVE = {}
    # ---- 740 A + 741 + 743, per timeframe, vs G300
    A_V = [v for v in ('G300', 'G300_UNIQ', 'G300_RET', 'G300_BOTH', 'G1500_DECAY', 'G300_CL', 'G300_MICRO') if v in SC]
    for tf in TFS:
        Q = T[T.tf == tf].copy(); cd = 365 if tf == '4h' else 90
        for v in A_V: Q[v + '_c'] = day_cut(Q, v, days=cd)
        if 'G300_BOTH' in SC: Q['B_med'] = day_cut(Q, 'G300_BOTH', days=cd, q=.5)
        S = Q[Q[A_V + [v + '_c' for v in A_V]].notna().all(axis=1)].copy(); bd = pd.bdate_range(S.t.min().normalize(), S.exit.max().normalize())
        R = {}; print(f"\n740/741/743 {tf}: {len(S)} scored flips from {S.t.min():%Y-%m-%d}")
        for v in A_V:
            r, n = wbook(S[S[v] >= S[v + '_c']], v, bd); R[v] = r; print(fmt(v, r, n), flush=True)
        if 'G300_BOTH' in SC:
            p = S.G300_BOTH.clip(1e-4, 1 - 1e-4); z = (p - S.G300_BOTH_p0) / np.sqrt(p * (1 - p)); S['m'] = 2 * norm.cdf(z) - 1
            Sz = S[(S.G300_BOTH >= S.B_med) & (S.m > 0)]; r, n = wbook(Sz, 'G300_BOTH', bd, wcol='m'); R['BOTH_SIZE'] = r
            print(fmt('BOTH_SIZE', r, n) + f" | mean size {Sz.m.mean():.2f} of a slot")
        for v in [x for x in R if x != 'G300']:
            if v == 'G300_CL': continue
            ok, ne, p = verdict(R[v], R['G300'], bd, vol_match=(v == 'BOTH_SIZE')); c, cb = mstats(R[v]), mstats(R['G300'])
            print(f"  {v} vs G300: Sharpe {c[0]:.2f} vs {cb[0]:.2f}, DD {c[2]:.1%} vs {cb[2]:.1%}, eras {ne}/3, P {p:.0%} -> {'PASS' if ok else 'fail'}")
        if 'G300_CL' in R:                                          # 741: from 2019 only (clusters fitted on 2018)
            m19 = R['G300'].index >= '2019-01-01'; r1, r0 = R['G300_CL'][m19], R['G300'][m19]; ok, ne, p = verdict(r1, r0, bd[m19])
            print(f"  741 G300_CL vs G300 (2019+): Sharpe {mstats(r1)[0]:.2f} vs {mstats(r0)[0]:.2f}, DD {mstats(r1)[2]:.1%} vs {mstats(r0)[2]:.1%}, eras {ne}/3, P {p:.0%} -> {'PASS' if ok else 'fail'}")
        if tf == '15m':
            x = S.copy(); print('  743 quintiles (pooled 15m flips, mean net by quintile 1..5): ' + ' | '.join(f"{f} " + ' '.join(f"{v:+.2%}" for v in x.groupby(pd.qcut(x[f].rank(method='first'), 5, labels=False)).net.mean()) for f in MICRO))
        SAVE[f'LC_{tf}'] = pd.DataFrame(R)
    # ---- 739b mixed-timeframe book
    MV = [v for v in ('R900', 'R900_s1', 'R900_s2', 'R300', 'R1500') if v in SC]
    if MV:
        Q = T.copy()
        for v in MV:
            Q[v + '_c'] = np.nan
            for tf in TFS: m = Q.tf == tf; Q.loc[m, v + '_c'] = day_cut(Q[m], v, days=365 if tf == '4h' else 90)
        S = Q[Q[MV + [v + '_c' for v in MV]].notna().all(axis=1)].copy(); bd = pd.bdate_range(S.t.min().normalize(), S.exit.max().normalize())
        S['PRI'] = S.tf.map({'4h': 2, '1h': 1, '15m': 0}).astype(float); R = {}
        print(f"\n739b MIXED 6-slot book from {S.t.min():%Y-%m-%d} ({len(S)} flips)")
        for nm, (Dd, kw) in {'MIX_RANDOM': (S, dict(rng=np.random.default_rng(1))), 'MIX_TFPRI': (S, dict(rng=np.random.default_rng(1), prio='PRI')),
                             'ONLY_1H': (S[S.tf == '1h'], dict(rng=np.random.default_rng(1)))}.items():
            r, n = wbook(Dd, 'PRI', bd, **kw); R[nm] = r; print(fmt(nm, r, n))
        base = max(('MIX_TFPRI', 'ONLY_1H'), key=lambda k: mstats(R[k])[0]); beat = 0
        for v in MV:
            Dd = S[S[v] >= S[v + '_c']]; r, n = wbook(Dd, v, bd); R[v] = r; c, cb = mstats(r), mstats(R[base]); w = c[0] > cb[0] and c[2] >= cb[2]; beat += w
            print(fmt(v, r, n) + f" | 15m {np.mean(Dd.tf == '15m'):.0%} 1h {np.mean(Dd.tf == '1h'):.0%} 4h {np.mean(Dd.tf == '4h'):.0%} of candidates | beats {base}: {'yes' if w else 'no'}", flush=True)
        ok, ne, p = verdict(R['R900'], R[base], bd)
        print(f"  739b RESULT: R900 vs {base}: eras {ne}/3, P {p:.0%}, REPLACE {'yes' if ok else 'no'}; configs beating {base} {beat}/{len(MV)} -> {'PASS' if ok and beat >= 4 else 'FAIL'}")
        SAVE['MIX'] = pd.DataFrame(R)
    pd.to_pickle(SAVE, SP + 'r740_lc.pkl')

if __name__ == '__main__':
    if sys.argv[1] == 'score':
        for j in sys.argv[2:]: score_job(j)
    elif sys.argv[1] == 'build': build()
    else: evaluate()
