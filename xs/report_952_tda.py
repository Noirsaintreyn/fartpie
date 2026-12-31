"""952 (declared in IDEOLOGY before results): persistent-homology reads on XR. Reads events949.pkl + tda952.pkl (+ 947 / 948a columns for the 949b model). Run from the repo root."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
def base_table():
    E = pd.read_pickle('/home/claude/data938/events949.pkl')
    Pp = pd.read_pickle('/home/claude/data938/persist947.pkl')[['tk', 'tf', 't', 'side', 'HTF_DIR_ER']]; A = pd.read_pickle('/home/claude/data938/events948a.pkl')[['tk', 'tf', 't', 'side', 'BEARSHARE']]
    E = E.reset_index().rename(columns={'index': 'rid'}).merge(Pp, on=['tk', 'tf', 't', 'side'], how='left').merge(A, on=['tk', 'tf', 't', 'side'], how='left').set_index('rid'); return E
B949 = ['ENT40', 'HARR', 'DIST', 'FLIPBAR', 'PUSH12', 'EXT_EMA20', 'RANGE_POS', 'VR4', 'AC1', 'PERM', 'JSHARE', 'SEMI', 'JZ', 'HAWK', 'CP10', 'DRIFT', 'FPP', 'BRE', 'BRE_OPP', 'RVOL',
        'HTF_AGREE', 'MKT_AGREE', 'side', 'stop_atr', 'atrp', 'TODm', 'HTF_DIR_ER', 'MOM12', 'BEARSHARE']
HP = dict(max_depth=3, learning_rate=.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=80, random_state=0)
if __name__ == '__main__':
    E = base_table().join(pd.read_pickle('/home/claude/data938/tda952.pkl')); TFS = ['15m', '1h', '4h', 'D']
    MEAS = ['H1_TOT', 'H1_MAX', 'H1_SQ', 'PENT1', 'H0_TOT', 'H1_TOT_R', 'PENT1_R', 'HTF_H1_TOT']
    print(f"952 PERSISTENT HOMOLOGY on {len(E):,} flips (54 names, regular hours). Fifths cut from 2019-21. cells: XR / R / WIN")
    print('Correlation with the order-based chop reads (all flips): ' + ', '.join(f"{m}~{o} {E[[m, o]].corr(method='spearman').iloc[0, 1]:+.2f}" for m, o in (('H1_TOT', 'VR4'), ('H1_TOT', 'ENT40'), ('H1_TOT', 'PERM'), ('H1_TOT_R', 'AC1'), ('H0_TOT', 'JSHARE'))))
    counts = {m: [] for m in MEAS}
    for tf in TFS:
        G = E[E.tf == tf]; tr = G[G.half == 'train']; print(f'  -- {tf} (all flips XR {G.XR.mean():+.3f})')
        for m in MEAS:
            qs = tr[m].dropna().quantile([.2, .4, .6, .8]).values
            if len(np.unique(qs)) < 4: continue
            g = G[G[m].notna()].assign(q=lambda d: np.digitize(d[m], qs)); t = g.groupby('q').agg(xr=('XR', 'mean'), r=('R', 'mean'), w=('WIN', 'mean'), fo=('FALLOUT', 'mean'))
            hs = [x.iloc[-1] - x.iloc[0] for x in (g[g.half == h].groupby('q').XR.mean() for h in ('train', 'test'))]; same = np.sign(hs[0]) == np.sign(hs[1]) != 0
            end = 4 if hs[0] > 0 else 0; ne = sum(gg[gg.q == end].XR.mean() > gg.XR.mean() for _, gg in g.groupby('era') if (gg.q == end).sum() >= 15)
            ok = same and ne >= 4; counts[m] += [tf] if ok else []
            print(f"     {m:10s} " + ' | '.join(f"{t.xr.iat[i]:+.2f}/{t.r.iat[i]:+.2f}/{t.w.iat[i]:.0%}" for i in range(len(t))) + f"  fallout {t.fo.iat[0]:.0%}->{t.fo.iat[-1]:.0%} | top-bottom XR train {hs[0]:+.2f} test {hs[1]:+.2f} | favoured fifth eras {ne}/5 -> {'COUNTS' if ok else '-'}")
    keep = [m for m, v in counts.items() if len(v) >= 2]; print('  measures that count on >= 2 timeframes: ' + (', '.join(f"{m} ({'/'.join(counts[m])})" for m in keep) or 'none'))
    print('\n  MODEL: 949b features vs + counting topology measures (fit 2019-21). test-years top fifth: WIN / R / XR / peak (n) | eras R')
    wins = 0
    for tf in TFS:
        G = E[E.tf == tf]; tr = G[G.half == 'train']; te = G[G.half == 'test']; res = {}
        for nm, fs in (('949b', B949), ('+topology', B949 + keep)):
            fs = [f for f in fs if not (tf == 'D' and f == 'TODm')]; m = HGBR(**HP).fit(tr[fs], tr.XR); c = np.quantile(m.predict(tr[fs]), .8); tp = te[m.predict(te[fs]) >= c]; res[nm] = tp
            print(f"   {tf:3s} {nm:10s} {tp.WIN.mean():.1%} / {tp.R.mean():+.2f} / {tp.XR.mean():+.2f} / {tp.mfe.median():.2f} (n {len(tp)}) | " + ' ; '.join(f"{e} {q.R.mean():+.2f}" for e, q in tp.groupby('era') if len(q) >= 15))
        wins += res['+topology'].R.mean() > res['949b'].R.mean() and res['+topology'].XR.mean() > res['949b'].XR.mean()
    print(f"  PASS(model): better on {wins}/4 -> {'PASS' if wins >= 3 and keep else 'FAIL'}")
    E.to_pickle('/home/claude/data938/events952.pkl')
