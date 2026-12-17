"""Report 774 (IDEOLOGY 774): QQQ when Treasuries (IEF, TLT) are under their weekly / daily / 4h / 1h vector. Descriptive, declared before results."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); sys.path.insert(0, '.')
from vector_pine import run_state_machine
from report_689_reversal_regime import SP
from report_707_learner_largecap import N
from report_757_macro_intensity import prior
X = pd.read_pickle('/home/claude/data772/bonds774.pkl')
def reg(b):
    b = b[['open', 'high', 'low', 'close']].dropna(); r = run_state_machine(b.assign(volume=0.0, datetime=b.index))[0]; return pd.Series(np.asarray(r), index=b.index)
def bars(tk):
    d, h = X[tk]['d'], X[tk]['h']
    w = d.resample('W-FRI').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'}).dropna(); w.index = d.index.to_series().resample('W-FRI').last().dropna().values   # stamp = last trading day of the week
    h = h[(h.index.time >= pd.Timestamp('09:30').time()) & (h.index.time <= pd.Timestamp('15:30').time())]
    k = h.index.normalize() + pd.to_timedelta(np.where(h.index.hour * 60 + h.index.minute >= 810, 810, 570), unit='m')
    f4 = h.groupby(k).agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'})
    return {'W': w, 'D': d, '4h': f4, '1h': h}
Q = X['QQQ']['d'].close; qh = X['QQQ']['h'].close; idx = Q.index
F = pd.DataFrame({h: Q.shift(-h) / Q - 1 for h in (1, 5, 21)})
ERAS = (('04-17', 2004, 2017), ('2018', 2018, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
def daily_state(B, R):
    """state of each timeframe as of each daily close (-1 under, 1 above)"""
    S = {}
    for tf, r in R.items():
        s = r.copy(); s.index = s.index.normalize(); s = s[~s.index.duplicated(keep='last')]          # last bar of the day (1h 15:30, 4h 13:30, weekly stamped on its last day)
        S[tf] = s.reindex(idx.union(s.index)).ffill().reindex(idx) if tf == 'W' else s.reindex(idx)
    return pd.DataFrame(S)
def line(x):
    return f"n {len(x):5d} | next 1d {x[1].mean():+.2%} win {(x[1] > 0).mean():.0%} vol {x[1].std() * np.sqrt(252):.0%} | next 5d {x[5].mean():+.2%} | next 21d {x[21].mean():+.2%} win {(x[21] > 0).mean():.0%}"
for tk in ('IEF', 'TLT'):
    B = bars(tk); R = {tf: reg(b) for tf, b in B.items()}; S = daily_state(B, R); D = S.join(F).loc['2004-01-01':]
    print(f"\n######## {tk} ({'10-year' if tk == 'IEF' else '20y+'}) - QQQ from the daily close; hourly from {B['1h'].index[0].date()}")
    L = S.iloc[-1]; print(f"  NOW ({idx[-1].date()}): " + ', '.join(f"{tf} {'UNDER' if v == -1 else 'above'}" for tf, v in L.items()))
    print(f"  ALL DAYS {line(D)}")
    for tf in ('W', 'D', '4h', '1h'):
        z = D[D[tf].notna()]; print(f"\n  [{tf}] bonds under the vector {(z[tf] == -1).mean():.0%} of days")
        print(f"    UNDER  {line(z[z[tf] == -1])}"); print(f"    ABOVE  {line(z[z[tf] == 1])}")
        if tf in ('W', 'D'):
            for en, a, b_ in ERAS:
                e = z[(z.index.year >= a) & (z.index.year <= b_)]; u, o = e[e[tf] == -1], e[e[tf] == 1]
                print(f"    {en}: under {len(u) / len(e):.0%} of days | next 5d {u[5].mean():+.2%} vs above {o[5].mean():+.2%} | next 21d {u[21].mean():+.2%} vs {o[21].mean():+.2%} ({u[21].mean() - o[21].mean():+.2%}) | vol {u[1].std() * np.sqrt(252):.0%} vs {o[1].std() * np.sqrt(252):.0%}")
        # next bar of the same timeframe
        r = R[tf]; qb = (Q.resample('W-FRI').last().dropna() if tf == 'W' else Q if tf == 'D' else qh if tf == '1h' else qh.groupby(B['4h'].index.searchsorted(qh.index, side='right') - 1).last().set_axis(B['4h'].index[np.unique(B['4h'].index.searchsorted(qh.index, side='right') - 1)]))
        if tf == 'W': r = r.copy(); r.index = Q.resample('W-FRI').last().dropna().index[:len(r)] if len(r) == len(Q.resample('W-FRI').last().dropna()) else pd.DatetimeIndex(r.index).to_period('W-FRI').to_timestamp('W-FRI')
        nb = (qb.shift(-1) / qb - 1).reindex(r.index); m = pd.DataFrame({'s': r, 'n': nb}).dropna(); m = m[m.index >= '2004-01-01']
        print(f"    next {tf} bar: under {m[m.s == -1].n.mean() * 1e4:+.1f}bp win {(m[m.s == -1].n > 0).mean():.0%} (n {(m.s == -1).sum()}) | above {m[m.s == 1].n.mean() * 1e4:+.1f}bp win {(m[m.s == 1].n > 0).mean():.0%} (n {(m.s == 1).sum()})")
    print('\n  ALIGNMENT')
    WD = D[['W', 'D']].sum(axis=1); 
    for nm, msk in (('W+D both under', WD == -2), ('mixed', WD == 0), ('W+D both above', WD == 2)):
        print(f"    {nm:15s} {line(D[msk])}")
        print('      ' + ' | '.join(f"{en} 21d {D[msk & (D.index.year >= a) & (D.index.year <= b_)][21].mean():+.2%} ({(msk & (D.index.year >= a) & (D.index.year <= b_)).sum()}d)" for en, a, b_ in ERAS))
    A4 = D.dropna(subset=['4h', '1h']); cnt = (A4[['W', 'D', '4h', '1h']] == -1).sum(axis=1)
    for k in range(5): print(f"    {k} of 4 under (2024-26): {line(A4[cnt == k])}")
    print('\n  BOND BEAR FLIPS (bonds lose the vector) -> QQQ from that day\'s close')
    for tf in ('W', 'D', '4h', '1h'):
        r = R[tf]; fl = r[(r == -1) & (r.shift(1) == 1)].index.normalize().unique(); fl = fl[fl >= pd.Timestamp('2004-01-01')]
        z = F.reindex(fl).dropna(how='all'); base = F.loc[fl.min():]
        print(f"    [{tf}] {len(z)} flips: next 1d {z[1].mean():+.2%} | 5d {z[5].mean():+.2%} (win {(z[5] > 0).mean():.0%}) | 21d {z[21].mean():+.2%} (win {(z[21] > 0).mean():.0%}) | all days since: 5d {base[5].mean():+.2%}, 21d {base[21].mean():+.2%}")
    if tk == 'IEF':
        T = pd.read_pickle(SP + 't713A.pkl')['T']; S2 = T[T.entry >= '2019-08-13'].reset_index(drop=True)
        order = S2.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').index; op = []; took = np.zeros(len(S2), bool)
        for j in order:
            e = S2.entry.values[j]; op = [o for o in op if o > e]
            if len(op) >= N: continue
            op.append(S2.exit.values[j]); took[j] = True
        S2 = pd.concat([S2, prior(S[['W', 'D']], S2.entry.values)], axis=1)[took]; ys = S2.entry.dt.year
        print('\n  LIVE LARGE-CAP BOOK taken trades by IEF state at the prior close (mean trade, n)')
        for tf in ('W', 'D'):
            print(f"    [{tf}] " + ' | '.join(f"{en} under {S2[(ys >= a) & (ys <= b_) & (S2[tf] == -1)].ret.mean():+.2%} ({((ys >= a) & (ys <= b_) & (S2[tf] == -1)).sum()}) vs above {S2[(ys >= a) & (ys <= b_) & (S2[tf] == 1)].ret.mean():+.2%} ({((ys >= a) & (ys <= b_) & (S2[tf] == 1)).sum()})" for en, a, b_ in ERAS[2:]))
    pd.to_pickle(dict(S=S, R=R), f'/home/claude/data772/r774_{tk}.pkl')
