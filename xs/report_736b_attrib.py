"""Report 736b (IDEOLOGY 736b, post-hoc control): online GBM with vs without the 736 lens-story inputs, same book. Needs scratch s736.pkl from report 736."""
import os, sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_718_intraday_learner import FEATS, ERA, day_cut, mstats, book
from report_736_vector_stories import STORY, online_gbm

if __name__ == '__main__':
    A = pd.read_pickle(SP + 'a720.pkl'); A['t'] = pd.to_datetime(A.t); A['exit'] = pd.to_datetime(A.exit); A['y'] = (A.net > 0).astype(int)
    ST = pd.read_pickle(SP + 's736.pkl'); A = A[A.tk.isin(ST.tk.unique())].merge(ST.drop_duplicates(['tk', 't']), on=['tk', 't'], how='left')
    for tf in os.getenv('TFS', '15m,1h,4h').split(','):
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
        T['PRATE'] = pr; AL = FEATS + STORY
        X = T[AL].astype(float).replace([np.inf, -np.inf], np.nan).clip(-50, 50); T[AL] = X.fillna(X.median()).fillna(0)
        F0 = FEATS + ['PRATE']; F1 = F0 + STORY
        T['GBM_BASE'] = online_gbm(T, F0); T['STORY_GBM'] = online_gbm(T, F1); V = ['GBM_BASE', 'STORY_GBM']; cd = 365 if tf == '4h' else 90
        for v in V: T[v + '_c'] = day_cut(T, v, days=cd)
        S = T[T[V + [v + '_c' for v in V]].notna().all(axis=1)].copy(); st = S.t.min().normalize(); bdays = pd.bdate_range(st, S.exit.max().normalize())
        R = {}
        for v in V:
            r, n = book(S[S[v] >= S[v + '_c']], v, bdays); R[v] = r; cs = mstats(r)
            print(f"{tf} {v:9s} trades {n} | CAGR {cs[1]:+.1%} Sharpe {cs[0]:.2f} maxDD {cs[2]:.1%} | eras " + ' '.join(f"{nm} {(mstats(r[(r.index.year >= a) & (r.index.year <= b)])[1] if ((r.index.year >= a) & (r.index.year <= b)).sum() > 20 else float("nan")):+.1%}" for nm, (a, b) in ERA), flush=True)
        mon = bdays.to_period('M'); blocks = [np.where(mon == m)[0] for m in mon.unique()]; g = np.random.default_rng(7); bs = []
        for _ in range(2000):
            ix = np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))]); bs.append(mstats(R['STORY_GBM'].values[ix])[0] > mstats(R['GBM_BASE'].values[ix])[0])
        print(f"{tf} P(STORY_GBM Sharpe > GBM_BASE) {np.mean(bs):.0%}", flush=True)
