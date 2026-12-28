"""Report 906 T1-T3 (declared in IDEOLOGY before results): the prop algo's options reads with 0DTE-only data.
T1 gamma switch: ungated M1 / R1 (dte_prop) and ON+ / ON- (legs892, every night) routed by QQQ 0DTE gex0 sign vs prior-close all-expiry net GEX. T2 other legs per trade, gex0 < 0 vs >= 0.
T3 S1 x vanna0 rank <= 1/3 vs all-expiry net vanna rank. Run: python3 /home/claude/data888/run_redirect2.py xs/report_906a_algo.py"""
import pickle, numpy as np, pandas as pd
_p = open('/home/claude/fartpie/xs/dte_prop.py').read(); exec(_p[:_p.rindex("if __name__ == '__main__':")])
SPd = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
Z = pd.read_csv('/home/claude/data906/feat0/QQQ.csv', parse_dates=['date', 'nd'])
Z0 = Z.dropna(subset=['nd']).set_index('nd')                      # 0DTE book for session nd (OI published the morning of nd, IV at d's close)
FL = Z.set_index('date'); FL.index = pd.DatetimeIndex(FL.index)
nxt = dict(zip(FL.index[:-1], FL.index[1:]))
PCV0 = pd.Series({nxt[d]: v for d, v in FL.pc_vol0.items() if d in nxt and np.isfinite(v) and FL.vol0.get(d, 0) > 0})   # prior session's 0DTE put/call volume, used on the next session
G0 = Z0.gex0.dropna(); G0.index = G0.index.normalize()
GA = DY.gex.copy()                                                 # prior-close all-expiry QQQ net GEX (already shifted in dte_engines)
def era(d):
    y = d.year; return '18-19' if y <= 2019 else '20-21' if y <= 2021 else '22' if y == 2022 else '23-24' if y <= 2024 else '25-26'
def mt(a, b):
    a = a.copy(); b = b.copy(); a['mon'] = a.day.dt.to_period('M'); b['mon'] = b.day.dt.to_period('M')
    d = (a.groupby('mon').pts.mean() - b.groupby('mon').pts.mean()).dropna()
    return (d.mean(), d.mean() / (d.std() / np.sqrt(len(d))) if len(d) > 2 and d.std() > 0 else np.nan, len(a), len(b))
def split(T, m, lab, want):
    """m: boolean Series 'state the leg wants'; prints own-state minus other-state."""
    T = T.copy(); T['day'] = pd.to_datetime(T.day).dt.normalize(); T = T[m.reindex(T.index).notna()]; w = m.reindex(T.index).astype(bool)
    d, t, na, nb = mt(T[w], T[~w]); yr = T.day.dt.year; tr = yr.isin([2019, 2020, 2021])
    dtr = mt(T[w & tr], T[~w & tr])[0] if (w & tr).sum() and (~w & tr).sum() else np.nan; dte = mt(T[w & ~tr], T[~w & ~tr])[0]
    d0 = T.day >= '2022-11-01'; dd = mt(T[w & d0], T[~w & d0]); h1 = d0 & (T.day < '2024-07-01'); h2 = T.day >= '2024-07-01'
    e1 = mt(T[w & h1], T[~w & h1])[0]; e2 = mt(T[w & h2], T[~w & h2])[0]
    eras = ' '.join(f"{e} {T[w & (T.day.map(era) == e)].pts.mean():+.1f}/{T[~w & (T.day.map(era) == e)].pts.mean():+.1f}" for e in ['18-19', '20-21', '22', '23-24', '25-26'])
    ok = (t >= 2) and np.sign(dtr) == np.sign(dte) == 1; ok2 = dd[1] >= 2 and np.sign(e1) == np.sign(e2) == 1
    print(f"  {lab:34s} {want:9s} n {na:4d}/{nb:4d}  {T[w].pts.mean():+6.2f} vs {T[~w].pts.mean():+6.2f}  diff {d:+6.2f} t {t:5.2f} | train {dtr:+.2f} test {dte:+.2f} | daily-0DTE era {dd[0]:+.2f} t {dd[1]:.2f} (halves {e1:+.2f} / {e2:+.2f}){'  PASS' if ok else ''}{'  PASS-0DTE-era' if ok2 else ''}")
    print(f"  {'':34s} eras own/other: {eras}")
    return d, t
L = pickle.load(open(SPd + 'legs892.pkl', 'rb'))
M1u, R1u = m1_trades(), r1_trades()
for T_ in (M1u, R1u): T_['day'] = pd.to_datetime(T_.day).dt.normalize()
M1u = M1u[M1u.day >= '2018-01-01'].reset_index(drop=True); R1u = R1u[R1u.day >= '2018-01-01'].reset_index(drop=True)
print('ungated M1', len(M1u), '| on all-expiry neg days', int((M1u.day.map(GA) < 0).sum()), '(legs892 M1', len(L['M1']), ') | R1', len(R1u), 'on pos days', int((R1u.day.map(GA) >= 0).sum()), '(legs892 R1 2018+', int((pd.to_datetime(L['R1'].day) >= '2018-01-01').sum()), ')')
ON = pd.concat([L['ON+'].assign(leg='ON+'), L['ON-'].assign(leg='ON-')]); ON['day'] = pd.to_datetime(ON.day).dt.normalize(); ON = ON.reset_index(drop=True)
print('0DTE gex0 sessions', len(G0), G0.index.min().date(), G0.index.max().date(), '| neg share', round((G0 < 0).mean(), 3))
print('agreement of 0DTE sign with all-expiry sign on common sessions:', round(((G0 < 0) == (GA.reindex(G0.index) < 0))[GA.reindex(G0.index).notna()].mean(), 3))
print('\n=== T1 GAMMA SWITCH: each leg in the state it is built for vs the other state (pts per trade, NQ points) ===')
for nm, T_, want_neg in (('M1 noise momentum', M1u, True), ('R1 80% rule', R1u, False), ('ON overnight (every night)', ON, True)):
    for src, S_ in (('all-expiry', GA), ('0DTE', G0)):
        g = T_.day.map(S_); com = T_.day.map(G0).notna() & T_.day.map(GA).notna()
        m = pd.Series(np.where(g.isna() | ~com, np.nan, (g < 0) if want_neg else (g >= 0)), index=T_.index)
        split(T_, m, f'{nm} [{src}]', 'neg>pos' if want_neg else 'pos>neg')
print('\n  routed totals on sessions where both reads exist (pts summed over routed trades, per routed trade):')
for nm, T_, want_neg in (('M1', M1u, True), ('R1', R1u, False)):
    com = T_.day.map(G0).notna() & T_.day.map(GA).notna(); X = T_[com]
    for src, S_ in (('all-expiry', GA), ('0DTE', G0)):
        g = X.day.map(S_); sel = X[(g < 0) if want_neg else (g >= 0)]
        print(f"    {nm} routed by {src:10s} n {len(sel):4d} total {sel.pts.sum():+8.1f} pts  mean {sel.pts.mean():+.2f}  | daily-0DTE era total {sel[sel.day >= '2022-11-01'].pts.sum():+8.1f} (n {int((sel.day >= '2022-11-01').sum())})")
X = ON[ON.day.map(G0).notna() & ON.day.map(GA).notna()]
for src, S_ in (('all-expiry', GA), ('0DTE', G0)):
    g = X.day.map(S_); print(f"    ON nights split by {src:10s}: neg nights n {int((g < 0).sum())} mean {X[g < 0].pts.mean():+.2f} | pos nights n {int((g >= 0).sum())} mean {X[g >= 0].pts.mean():+.2f}")
print('\n=== T2 OTHER LEGS: QQQ 0DTE gex0 < 0 vs >= 0 (declared neg better), beside all-expiry on the same trades ===')
POOL = []
for nm in ('RA', 'RULES', 'V15a', 'NZ', 'S1'):
    T_ = L[nm].copy(); T_['day'] = pd.to_datetime(T_.day).dt.normalize(); T_ = T_[(T_.day >= '2018-01-01') & (T_.sz > 0) if 'sz' in T_ else (T_.day >= '2018-01-01')].reset_index(drop=True)
    com = T_.day.map(G0).notna() & T_.day.map(GA).notna(); POOL.append(T_[com].assign(leg=nm))
    for src, S_ in (('all-expiry', GA), ('0DTE', G0)):
        g = T_.day.map(S_); m = pd.Series(np.where(~com, np.nan, g < 0), index=T_.index); split(T_, m, f'{nm} [{src}]', 'neg>pos')
P = pd.concat(POOL).reset_index(drop=True)
print('  POOLED (RA RULES V15a NZ S1, same trades):')
for src, S_ in (('all-expiry', GA), ('0DTE', G0)):
    g = P.day.map(S_); split(P, pd.Series((g < 0).astype(float), index=P.index), f'POOLED [{src}]', 'neg>pos')
print('\n=== T3 S1 premium fade x vanna (low third better) ===')
GV = pd.read_csv('/mnt/user-data/uploads/fartpie/options_greeks_daily_v2_QQQ.csv', parse_dates=['date']).set_index('date').net_vanna.sort_index(); GV.index = GV.index.normalize(); GV = GV.shift(1)
V0 = Z0.vanna0.dropna(); V0.index = V0.index.normalize()
rk = lambda s: s.rolling(252, min_periods=60).apply(lambda a: (a[:-1] < a[-1]).mean(), raw=True)
RA_, R0_ = rk(GV), rk(V0)
S1 = pd.read_pickle(SPd + 's1_trades162.pkl'); S1['day'] = pd.to_datetime(S1.day).dt.normalize(); S1 = S1[S1.reg > 0].reset_index(drop=True)
com = S1.day.map(R0_).notna() & S1.day.map(RA_).notna()
print(f'  S1 regime-ON trades {len(S1)}, with both vanna reads {int(com.sum())} ({S1[com].day.min().date() if com.any() else None} .. )')
for src, R_ in (('all-expiry net vanna rank', RA_), ('0DTE vanna0 rank', R0_)):
    g = S1.day.map(R_); m = pd.Series(np.where(~com, np.nan, g <= 1 / 3), index=S1.index); split(S1, m, f'S1 [{src}]', 'low>rest')
pickle.dump(dict(M1u=M1u, R1u=R1u, G0=G0, GA=GA, PCV0=PCV0), open('/home/claude/data906/out/r906a.pkl', 'wb'))
