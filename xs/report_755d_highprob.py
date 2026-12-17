"""Report 755d (IDEOLOGY 755d): the 755 dispersion switch on the high-prob bot (daily flips, weekly-vector HTF). Declared before running."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import clean
from report_713_dealer_learner import online, naive, yclose
from report_713b_greeks_only import trailing_cut
from report_705_online_learner import FW
from report_697_highprob_book import book as hbook
from report_740_afml_lc import verdict, mstats, ec, E3
from report_749_htf_rejection import htf
from report_755_regime_switch import daily_reads, prior

ERAS = [('2018', 2018, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)]
HALF = {'train 19-21': lambda y: (y >= 2019) & (y <= 2021), 'test 18+22+': lambda y: (y == 2018) | (y >= 2022)}


def weekly_labels(L, RAW):
    L['AL'] = np.nan; L['REJ'] = np.nan
    for tk, g in L.groupby('tk'):
        if tk not in RAW: continue
        q = clean(RAW[tk])[['open', 'high', 'low', 'close']]
        W = q.resample('W-FRI').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'}).dropna()
        if len(W) < 60: continue
        W['tend'] = W.index.normalize() + pd.Timedelta(hours=16)
        X = htf(W); ts = (g.t.dt.normalize() + pd.Timedelta(hours=16)).values.astype('datetime64[ns]')
        k = np.searchsorted(X['end'], ts, side='left'); kk = np.clip(k - 1, 0, len(W) - 1); ok = k >= 1
        al = ok & (X['reg'][kk] == 1); rj = ok & np.array([X['act'][i] if i < len(W) else False for i in k]) & al
        L.loc[g.index, 'AL'] = al.astype(float); L.loc[g.index, 'REJ'] = rj.astype(float)
    return L


def mech_table(Q, name):
    yr = Q.t.dt.year; rej = Q.REJ == 1; brk = (Q.AL == 1) & (Q.REJ == 0); tr, rot = Q.DISP == 1, Q.DISP == 0
    print(f"  {name}: n {len(Q)}, REJ {int(rej.sum())}, BRK {int(brk.sum())}, not aligned {int((Q.AL == 0).sum())}")
    for en, a, b in ERAS:
        e = (yr >= a) & (yr <= b)
        cells = [f"{rn}: REJ {Q[e & rg & rej].net.mean():+.2%} (n {int((e & rg & rej).sum())}) BRK {Q[e & rg & brk].net.mean():+.2%} (n {int((e & rg & brk).sum())})"
                 for rg, rn in ((tr, 'trend'), (rot, 'rot'))]
        print(f"     {en}: " + ' | '.join(cells))
    ok, hs = True, []
    for hn, f in HALF.items():
        h = f(yr); dt = Q[h & tr & rej].net.mean() - Q[h & tr & brk].net.mean(); dr = Q[h & rot & rej].net.mean() - Q[h & rot & brk].net.mean()
        ok &= bool(dr > dt); hs.append(f"{hn} rot {dr:+.2%} vs trend {dt:+.2%}")
    print(f"     MECHANISM ({'; '.join(hs)}) -> {'holds' if ok else 'fails'}")


if __name__ == '__main__':
    RAW = pd.read_pickle(SP + 'daily660.pkl'); L = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
    L = weekly_labels(L, RAW)
    DR = daily_reads(RAW, sorted(L.tk.unique())); L['DISP'] = prior(DR['DISP'].dropna(), L.t.values)
    y = DR[DR.index.year >= 2018]
    print('755d: DISP trend-regime share by year (S&P names): ' + ' '.join(f"{yr} {g.DISP.mean():.0%}" for yr, g in y.groupby(y.index.year)), flush=True)
    ev = L.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0
    for d, g in L.groupby('t'):
        while p < len(ev) and ev[p][0] < d: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        b = gw / gn if gn else 0.3
        for ix, tk in zip(g.index, g.tk): pr[ix] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20)
    L['PRATE'] = pd.Series(pr); L['POOL'] = online(L, 't', FW + ['PRATE']); L['p80'] = trailing_cut(L.t.values, L.POOL.values, 365, .8)
    print('  scored POOL', flush=True)
    S = L[L.POOL.notna() & L.p80.notna()].copy(); st = S.t.min()
    C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    vx = yclose('^VIX'); vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
    B0 = S[(S.POOL >= S.p80) & S.GATE].copy(); B0['score'] = B0.POOL
    print('\n755d mechanism (REJ - BRK per flip, 720-style net, vector exit):')
    mech_table(L[L.AL.notna() & L.DISP.notna()], 'ALL S&P daily flips')
    mech_table(B0[B0.AL.notna() & B0.DISP.notna()], 'HP candidates (top 20% + VIX gate)')
    rej, brk, tr, rot = B0.REJ == 1, (B0.AL == 1) & (B0.REJ == 0), B0.DISP == 1, B0.DISP == 0
    V = {'HP': B0, 'HP_SOFT': B0[~(rej & tr)], 'HP_HARD': B0[(tr & brk) | (rot & rej) | B0.DISP.isna() | B0.AL.isna()]}
    idx = C_.index; bd = idx[idx >= st]; R = {}
    print(f"\n755d books from {st:%Y-%m-%d} ({len(B0)} HP candidates; SOFT drops {int((rej & tr).sum())}, HARD keeps {len(V['HP_HARD'])})")
    for nm, B in V.items():
        eq, tk_, _ = hbook(B, C_, 6, 'score'); r = eq.pct_change().fillna(0)[idx >= st]; R[nm] = r; c = mstats(r)
        print(f"  {nm:8s} trades {len(tk_):4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3), flush=True)
    for nm in ('HP_SOFT', 'HP_HARD'):
        ok, ne, pb = verdict(R[nm], R['HP'], bd); c, cb = mstats(R[nm]), mstats(R['HP'])
        print(f"  {nm} vs HP: Sharpe {c[0]:.2f} vs {cb[0]:.2f}, DD {c[2]:.1%} vs {cb[2]:.1%}, eras {ne}/3, P {pb:.0%} -> {'PASS' if ok else 'fail'}")
    pd.to_pickle({'R': R, 'B0': B0}, SP + 'r755d.pkl')
