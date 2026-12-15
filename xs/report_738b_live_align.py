"""Report 738b (IDEOLOGY 738b): 738 alignment rules on the live large-cap screener book (721 / 735 sample)."""
import sys, os, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N, COST, UP, clean
from report_735_rank_iv_vol_news import stats, verdict, ERA
from report_736_vector_stories import LENS, load15, agg, lens_arrays, lookup

if __name__ == '__main__':
    D = pd.read_pickle(SP + 't713A.pkl'); T, OP, CL = D['T'].copy(), D['OP'], D['CL']
    S = T[T.entry >= '2019-08-13'].copy().reset_index(drop=True); RAW = pd.read_pickle(SP + 'daily660.pkl')
    files = {os.path.basename(f).split('_15m_')[0]: f for f in sorted(glob.glob(UP + 'lse_ohlcv_cache/*_15m_*.parquet'))}
    cache = SP + 's738b.pkl'
    if os.path.exists(cache): S = pd.read_pickle(cache)
    else:
        for l in LENS: S[l + '_S'] = np.nan
        for tk, g in S.groupby('tk'):
            if tk not in files: continue
            H = load15(files[tk]); m = H.index.hour * 60 + H.index.minute; R = H[(m >= 570) & (m < 960)]
            Ls = {'RTH15': agg(R, '15m'), 'RTH1H': agg(R, '1h'), 'RTH4H': agg(R, '4h'), 'PRE15': agg(H[(m >= 240) & (m < 960)], '15m'), 'PRE1H': agg(H[(m >= 240) & (m < 960)], '1h'),
                  'EXT15': agg(H[(m >= 240) & (m < 1200)], '15m'), 'EXT1H': agg(H[(m >= 240) & (m < 1200)], '1h')}
            if tk in RAW:
                q = clean(RAW[tk]); Dd = q[['open', 'high', 'low', 'close', 'volume']].copy(); ix = pd.DatetimeIndex(pd.to_datetime(Dd.index)); Dd.index = ix.tz_localize(None) if ix.tz is not None else ix
                Dd['tend'] = Dd.index.normalize() + pd.Timedelta(hours=16); Ls['D'] = Dd
            ts = g.entry.values.astype('datetime64[ns]')
            for l, B in Ls.items(): S.loc[g.index, l + '_S'] = lookup(lens_arrays(B), ts)[0]
            print(f'  {tk} {len(g)}', flush=True)
        S.to_pickle(cache)
    S['N'] = sum((S[l + '_S'] == 1).astype(int) for l in LENS); h1 = S.h1.astype(bool)
    up = np.where(h1, S.RTH4H_S == 1, (S.RTH1H_S == 1) & (S.RTH4H_S == 1)).astype(bool)
    print(f"738b: {len(S)} live candidates ({h1.mean():.0%} 1h track); pass the alignment rule {up.mean():.0%} (15m track {up[~h1].mean():.0%}, 1h track {up[h1].mean():.0%}); per candidate ret {S[up].ret.mean():+.2%} vs {S[~up].ret.mean():+.2%}")
    print('  per candidate by lens count N: ' + ' '.join(f"{n}:{g.ret.mean():+.2%}(n{len(g)})" for n, g in S.groupby('N')))
    S['K_N'] = S.N * 1000 + S.RATIO
    def taken(Dd, key):
        Dd = Dd.sort_values(['entry', key, 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; out = []
        for e, x, r, tk in zip(Dd.entry.values, Dd.exit.values, Dd.ret.values, Dd.tk.values):
            op = [o for o in op if o > e]
            if len(op) >= N: continue
            op.append(x); out.append((tk, pd.Timestamp(e), pd.Timestamp(x), r))
        return out
    allc = pd.DataFrame(CL).sort_index(); Dx = allc.index[allc.index >= S.entry.min()]
    def book(TK):
        Rr = pd.Series(0.0, index=Dx)
        for tk, e, x, r in TK:
            p0, p1 = OP[tk].get(e), OP[tk].get(x)
            if p0 is None or p1 is None or not p0 > 0: p0, p1 = 1.0, 1.0 + r
            d0, d1 = e.normalize(), x.normalize(); c = CL[tk]; mid = c[(c.index >= d0) & (c.index < d1)]
            path = pd.concat([pd.Series([p0], index=[d0 - pd.Timedelta(seconds=1)]), mid, pd.Series([p1 * (1 - COST)], index=[d1])])
            rr = path.pct_change().dropna(); rr.index = rr.index.normalize(); rr = rr.groupby(level=0).apply(lambda z: (1 + z).prod() - 1)
            Rr = Rr.add(rr.reindex(Dx).fillna(0) / N, fill_value=0)
        return Rr
    V = {'LIVE': (S, 'RATIO'), 'LIVE_UP': (S[up], 'RATIO'), 'LIVE_N': (S, 'K_N')}; R = {}
    for nm, (Dd, key) in V.items():
        TK = taken(Dd, key); s = book(TK); R[nm] = s; c_, dd, sh = stats(s.values)
        print(f"  {nm:8s} cands {len(Dd):5d} trades {len(TK):5d} win {np.mean([t[3] > 0 for t in TK]):.0%} avg {np.mean([t[3] for t in TK]):+.2%} | CAGR {c_:+.1%} Sharpe {sh:.2f} maxDD {dd:.1%} | "
              + ' '.join(f"{n} {stats(s[str(a):str(b)].values)[0]:+.1%}" for n, (a, b) in ERA if len(s[str(a):str(b)]) > 20), flush=True)
    verdict(R, 'LIVE', ['LIVE_UP', 'LIVE_N'])
