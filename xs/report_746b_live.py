"""Report 746b (IDEOLOGY 746b): 746's 15m passes (not-extended rules, small strength/extension learner) on the live large-cap screener book."""
import os, sys, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N, COST, UP, clean
from report_718_intraday_learner import day_cut
from report_735_rank_iv_vol_news import stats, verdict, ERA
from report_736_vector_stories import load15, agg, lens_arrays, lookup
from report_746_not_extended import ogbm

if __name__ == '__main__':
    D = pd.read_pickle(SP + 't713A.pkl'); T, OP, CL = D['T'].copy(), D['OP'], D['CL']
    S = T[T.entry >= '2019-08-13'].copy().reset_index(drop=True); RAW = pd.read_pickle(SP + 'daily660.pkl')
    files = {os.path.basename(f).split('_15m_')[0]: f for f in sorted(glob.glob(UP + 'lse_ohlcv_cache/*_15m_*.parquet'))}
    cache = SP + 's746b.pkl'
    if os.path.exists(cache): S = pd.read_pickle(cache)
    else:
        for c in ('D1H', 'D4H', 'DD', 'S4H', 'RUN1D', 'RUN5D'): S[c] = np.nan
        for tk, g in S.groupby('tk'):
            if tk not in files: continue
            H = load15(files[tk]); m = H.index.hour * 60 + H.index.minute; R = H[(m >= 570) & (m < 960)]; ts = g.entry.values.astype('datetime64[ns]')
            s1, _, d1 = lookup(lens_arrays(agg(R, '1h')), ts); s4, _, d4 = lookup(lens_arrays(agg(R, '4h')), ts)
            S.loc[g.index, 'D1H'], S.loc[g.index, 'D4H'], S.loc[g.index, 'S4H'] = d1, d4, s4
            if tk in RAW:
                q = clean(RAW[tk]); Dd = q[['open', 'high', 'low', 'close', 'volume']].copy(); ix = pd.DatetimeIndex(pd.to_datetime(Dd.index)); Dd.index = ix.tz_localize(None) if ix.tz is not None else ix
                Dd['tend'] = Dd.index.normalize() + pd.Timedelta(hours=16); S.loc[g.index, 'DD'] = lookup(lens_arrays(Dd), ts)[2]
                tr = pd.concat([Dd.high - Dd.low, (Dd.high - Dd.close.shift()).abs(), (Dd.low - Dd.close.shift()).abs()], axis=1).max(axis=1); atr = tr.rolling(14).mean()
                end = (R.index + pd.Timedelta('15min')).values; lo, c = R.low.values, R.close.values; r1, r5 = [], []
                for e in ts:
                    k = np.searchsorted(end, e, side='right') - 1; d = np.searchsorted(atr.index.values, np.datetime64(pd.Timestamp(e).normalize()), side='left') - 1
                    ok = k >= 130 and d >= 0 and atr.iloc[d] > 0; a = atr.iloc[d] if ok else np.nan
                    r1.append((c[k] - lo[k - 25:k + 1].min()) / a if ok else np.nan); r5.append((c[k] - lo[k - 129:k + 1].min()) / a if ok else np.nan)
                S.loc[g.index, 'RUN1D'], S.loc[g.index, 'RUN5D'] = r1, r5
            print(f'  {tk} {len(g)}', flush=True)
        S.to_pickle(cache)
    h1 = S.h1.astype(bool); S['TRK'] = h1.astype(float)
    S['EXT_OWN'] = np.where(h1, S.RISK1H, S.RISK15); S['HTF1'] = np.where(h1, S.D4H, S.D1H); S['HTF2'] = np.where(h1, S.DD, S.D4H)
    S['HTFS'] = np.where(h1, (S.S4H == 1).astype(float), S.BULL1H); S['t'] = S.entry; S['net'] = S.ret
    F = ['EXT_OWN', 'PUSH15', 'RUN1D', 'RUN5D', 'HTF1', 'HTF2', 'STR15', 'RVOL15', 'HTFS', 'ATRP15', 'TRK']
    X = S[F].astype(float).replace([np.inf, -np.inf], np.nan).clip(-50, 50); S[F] = X.fillna(X.median()).fillna(0)
    S = S.sort_values('t').reset_index(drop=True); S['SX'] = ogbm(S, F)
    for c, col, q in (('HTF_c', 'HTF1', 2 / 3), ('RUN_c', 'RUN1D', 2 / 3), ('SX_c', 'SX', .8)):
        S[c] = np.nan
        for tr_ in (False, True):
            m = S.h1.astype(bool) == tr_; S.loc[m, c] = day_cut(S[m], col, days=90, q=q)
    print(f"746b: {len(S)} live candidates; scored {S.SX.notna().mean():.0%}; medians 15m / 1h track: EXT_OWN {S[~S.h1.astype(bool)].EXT_OWN.median():.2f} / {S[S.h1.astype(bool)].EXT_OWN.median():.2f}, HTF1 {S[~S.h1.astype(bool)].HTF1.median():.2f} / {S[S.h1.astype(bool)].HTF1.median():.2f}")
    Z = S[S[['HTF_c', 'RUN_c', 'SX_c']].notna().all(axis=1)].copy()
    def taken(Dd, key):
        Dd = Dd.sort_values(['entry', key, 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; out = []
        for e, x, r, tk in zip(Dd.entry.values, Dd.exit.values, Dd.ret.values, Dd.tk.values):
            op = [o for o in op if o > e]
            if len(op) >= N: continue
            op.append(x); out.append((tk, pd.Timestamp(e), pd.Timestamp(x), r))
        return out
    allc = pd.DataFrame(CL).sort_index(); Dx = allc.index[allc.index >= Z.entry.min()]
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
    V = {'LIVE': (Z, 'RATIO'), 'LIVE_NXHTF': (Z[Z.HTF1 < Z.HTF_c], 'RATIO'), 'LIVE_NXRUN': (Z[Z.RUN1D < Z.RUN_c], 'RATIO'), 'LIVE_SX': (Z[Z.SX >= Z.SX_c], 'RATIO'), 'LIVE_SXORD': (Z, 'SX')}; R = {}
    print(f"  books from {Z.entry.min():%Y-%m-%d} ({len(Z)} candidates)")
    for nm, (Dd, key) in V.items():
        TK = taken(Dd, key); s = book(TK); R[nm] = s; c_, dd, sh = stats(s.values)
        print(f"  {nm:10s} cands {len(Dd):5d} trades {len(TK):5d} win {np.mean([t[3] > 0 for t in TK]):.0%} avg {np.mean([t[3] for t in TK]):+.2%} | CAGR {c_:+.1%} Sharpe {sh:.2f} maxDD {dd:.1%} | "
              + ' '.join(f"{n} {stats(s[str(a):str(b)].values)[0]:+.1%}" for n, (a, b) in ERA if len(s[str(a):str(b)]) > 20), flush=True)
    verdict(R, 'LIVE', [k for k in V if k != 'LIVE'])
