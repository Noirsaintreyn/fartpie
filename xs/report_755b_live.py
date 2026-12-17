"""Report 755b (IDEOLOGY 755b): the 755 15m|1h dispersion switch (pullback vs breakout entries) on the live large-cap screener book."""
import os, sys, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N, COST, UP
from report_735_rank_iv_vol_news import stats, verdict, ERA
from report_736_vector_stories import load15, agg
from report_749_htf_rejection import htf
from report_755_regime_switch import daily_reads, prior

if __name__ == '__main__':
    D = pd.read_pickle(SP + 't713A.pkl'); T, OP, CL = D['T'].copy(), D['OP'], D['CL']
    S = T[T.entry >= '2019-08-13'].copy().reset_index(drop=True); RAW = pd.read_pickle(SP + 'daily660.pkl')
    files = {os.path.basename(f).split('_15m_')[0]: f for f in sorted(glob.glob(UP + 'lse_ohlcv_cache/*_15m_*.parquet'))}
    cache = SP + 's755b.pkl'
    if os.path.exists(cache): S = pd.read_pickle(cache)
    else:
        S['AL1'] = np.nan; S['RJ1'] = np.nan
        for tk, g in S.groupby('tk'):
            if tk not in files: continue
            H = load15(files[tk]); m = H.index.hour * 60 + H.index.minute; R = H[(m >= 570) & (m < 960)]
            B = agg(R, '1h'); X = htf(B); ts = g.entry.values.astype('datetime64[ns]')
            k = np.searchsorted(X['end'], ts, side='right'); kk = np.clip(k - 1, 0, len(B) - 1); ok = k >= 1
            al = ok & (X['reg'][kk] == 1)
            rj = ok & np.array([X['act'][i] if i < len(B) else False for i in k]) & al
            S.loc[g.index, 'AL1'] = al.astype(float); S.loc[g.index, 'RJ1'] = rj.astype(float)
            print(f'  {tk} {len(g)}', flush=True)
        S.to_pickle(cache)
    DR = daily_reads(RAW, sorted(S.tk.unique()))
    S['DISP'] = prior(DR['DISP'].dropna(), S.entry.values)
    h1 = S.h1.astype(bool); f15 = ~h1 & S.AL1.notna()
    rej = f15 & (S.RJ1 == 1); brk = f15 & (S.AL1 == 1) & (S.RJ1 == 0)
    tr, rot = S.DISP == 1, S.DISP == 0
    print(f"755b: {len(S)} live candidates, 15m track {(~h1).sum()} (labelled {f15.sum()}): aligned {(f15 & (S.AL1 == 1)).sum()}, REJ {rej.sum()}, BRK {brk.sum()}, not aligned {(f15 & (S.AL1 == 0)).sum()}")
    yr = S.entry.dt.year
    print('  15m-track mean ret per candidate (REJ / BRK / not aligned) by DISP regime and era:')
    for en, (a, b) in (('2019', (2019, 2019)), ('20-21', (2020, 2021))) + tuple(ERA[1:]):
        e = (yr >= a) & (yr <= b); cells = []
        for rg, rn in ((tr, 'trend'), (rot, 'rot')):
            mm = e & rg
            cells.append(f"{rn}: REJ {S[mm & rej].ret.mean():+.2%} (n {int((mm & rej).sum())}) BRK {S[mm & brk].ret.mean():+.2%} (n {int((mm & brk).sum())}) "
                         f"NA {S[mm & f15 & (S.AL1 == 0)].ret.mean():+.2%}")
        print(f"   {en}: " + ' | '.join(cells))
    keep_hard = h1 | ~f15 | S.DISP.isna() | (tr & brk) | (rot & rej)
    keep_soft = ~(rej & tr)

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
    V = {'LIVE': S, 'LIVE_HARD': S[keep_hard], 'LIVE_SOFT': S[keep_soft]}; R = {}
    for nm, Dd in V.items():
        TK = taken(Dd, 'RATIO'); s = book(TK); R[nm] = s; c_, dd, sh = stats(s.values)
        print(f"  {nm:9s} cands {len(Dd):5d} trades {len(TK):5d} win {np.mean([t[3] > 0 for t in TK]):.0%} avg {np.mean([t[3] for t in TK]):+.2%} | CAGR {c_:+.1%} Sharpe {sh:.2f} maxDD {dd:.1%} | "
              + ' '.join(f"{n} {stats(s[str(a):str(b)].values)[0]:+.1%}" for n, (a, b) in ERA if len(s[str(a):str(b)]) > 20), flush=True)
    verdict(R, 'LIVE', ['LIVE_HARD', 'LIVE_SOFT'])
    pd.to_pickle(R, SP + 'r755b.pkl')
