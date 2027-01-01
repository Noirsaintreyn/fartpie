"""973 (declared in IDEOLOGY before results): tree vs the big-move channel; put/call skew on the tree."""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_971_audit as A71
D9 = '/home/claude/data938/'; LO, HI = pd.Timestamp('2019-01-01'), pd.Timestamp('2026-09-20')
S7 = pd.read_pickle(D9 + 's967.pkl'); S7['CLEAN'] = (S7.WEAK == 0) & ~(S7.F_ovh == 1) & ~(S7.F_avwap4h == 1); S7['PB'] = S7.tier == 'A pullback'
B = pd.read_pickle(D9 + 'b967.pkl')[['tk', 't', 'exit_X1', 'open_X1']]; S7 = S7.merge(B, on=['tk', 't'], how='left', suffixes=('', '_b'))
S7['ret'] = S7.ret_X1 - .0004; S7['hold_cd'] = (S7.exit_X1 - S7.t).dt.total_seconds() / 86400
def one_pos(df):
    keep = []
    for tk, g in df.sort_values('t').groupby('tk'):
        free = pd.Timestamp('1900-01-01')
        for i, r in g.iterrows():
            if r.t >= free: keep.append(i); free = r.exit_X1
    return df.loc[keep]
def row(nm, g, ret='ret', hold='hold_cd'):
    yrs = (g.t.max() - g.t.min()).days / 365.25
    return (f"  {nm:34s} n {len(g):5d} ({len(g) / yrs:5.0f}/yr) win {(g[ret] > 0).mean():4.0%} mean {g[ret].mean():+6.2%} median {g[ret].median():+6.2%} worst5% {g[ret].quantile(.05):+6.1%}"
            f" hold {g[hold].median():5.1f}d | per slot-year {g[ret].mean() / g[hold].mean() * 365:+7.1%}")
print(f"973 (a) TREE vs BIG-MOVE CHANNEL, {LO:%Y-%m} to {HI:%Y-%m}. Return per slot-year = mean return / mean calendar hold x 365 (what one capital slot earns if kept busy).")
T = S7[(S7.t >= LO) & (S7.t <= HI)]; sets = {'tree: tier A (pullback)': T[T.PB], 'tree: tier A clean': T[T.PB & T.CLEAN], 'tree: tier B (rule)': T[~T.PB], 'tree: tier B clean': T[~T.PB & T.CLEAN], 'tree: all clean': T[T.CLEAN]}
P = {k: one_pos(v) for k, v in sets.items()}
for k, v in P.items(): print(row(k + ' (1 pos/stock)', v))
BM = {}
for tf in ('15m', '1h'):
    Z = pickle.load(open(f'/home/claude/data833/r857_lc_{tf}.pkl', 'rb')); Z['t'] = pd.to_datetime(Z.t); Z['exit'] = pd.to_datetime(Z.exit)
    Z = Z[(Z.t >= LO) & (Z.t <= HI) & Z.net.notna()]; Z['hold_cd'] = (Z.exit - Z.t).dt.total_seconds() / 86400; BM[tf] = Z
    print(row(f'big-move lc {tf}: TOP fifth (posted)', Z[Z.top], 'net') + f"   | all {tf} flips: win {(Z.net > 0).mean():.0%} mean {Z.net.mean():+.2%}")
print("\n  by year, win / mean per trade:")
for y in range(2019, 2027):
    cells = [f"{k.split(': ')[1][:13]} {(v[v.t.dt.year == y].ret > 0).mean():.0%}/{v[v.t.dt.year == y].ret.mean():+.1%}" for k, v in P.items() if k in ('tree: tier A clean', 'tree: tier B clean', 'tree: all clean')]
    cells += [f"big {tf} {(z[(z.t.dt.year == y) & z.top].net > 0).mean():.0%}/{z[(z.t.dt.year == y) & z.top].net.mean():+.2%}" for tf, z in BM.items()]
    print(f"    {y}: " + ' ; '.join(cells))
# (b) skew / put-call volume inside the pullback
print("\n973 (b) PUT/CALL SKEW and PUT/CALL VOLUME inside the PULLBACK tier (all 5m entries, X1; known options rows only)")
S7['yr'] = S7.t.dt.year; S7['per'] = np.where(S7.yr <= 2021, '2018-21', '2022+'); S7['wk'] = S7.t.dt.to_period('W').astype(str)
def m(g): return ((g.ret_X1 > 0).mean(), g.ret_X1.mean(), len(g))
def fm(g): w, r, n = m(g); return f"{w:4.0%} / {r:+6.2%} (n {n:4d})"
res = []
def lbeo(df, flag, rest, direction, label):
    rows = []
    for e, g in df.groupby('era', observed=True):
        a, b = g[flag[g.index]], g[rest[g.index]]
        if len(a) >= 15: rows.append((e, (a.ret_X1.mean() - b.ret_X1.mean()) * direction))
    best = max(rows, key=lambda z: z[1])[0]; d = df[df.era != best]; a, b = d[flag[d.index]], d[rest[d.index]]
    v = m(a)[0] > m(b)[0] and m(a)[1] > m(b)[1]; print(f"{label}: drop {best} -> flagged {fm(a)} vs rest {fm(b)} -> {'holds' if v else 'does not hold'}"); return v
for sub_nm, sub in (('all pullbacks', S7.PB), ('clean pullbacks', S7.PB & S7.CLEAN)):
    for rd, lab in (('O_skew', 'put-skewed (skew top third)'), ('O_pc', 'put/call volume put-heavy')):
        D = S7[sub & S7[rd].notna()].reset_index(drop=True); f = D[rd] == 1
        ok = all(m(D[f & (D.per == p)])[0] > m(D[~f & (D.per == p)])[0] and m(D[f & (D.per == p)])[1] > m(D[~f & (D.per == p)])[1] for p in ('2018-21', '2022+'))
        ne = tot = 0; es = []
        for e, g in D.groupby('era', observed=True):
            a, b = g[g[rd] == 1], g[g[rd] == 0]
            if len(a) < 15: es.append(f"{e} n{len(a)}"); continue
            tot += 1; q = m(a)[0] > m(b)[0] and m(a)[1] > m(b)[1]; ne += q; es.append(f"{e} {m(a)[0]:.0%}/{m(a)[1]:+.1%} (n{len(a)}) vs {m(b)[0]:.0%}/{m(b)[1]:+.1%}{'*' if q else ''}")
        ps = []
        for v in (D.ret_X1.values.astype(float), (D.ret_X1 > 0).values.astype(float)):
            t0, pn, pf = A71.maxT(v, D.wk.values, f.values[:, None], np.ones((len(D), 1), bool), np.array([1.0]), nperm=1000); ps.append(pn[0])
        lb = lbeo(D, f, ~f, 1, f"    LBEO {lab} / {sub_nm}")
        v = ok and ne >= 3 and ps[0] < .05 and ps[1] < .05 and lb
        print(f"  {lab:28s} in {sub_nm:15s}: flagged {fm(D[f])} vs rest {fm(D[~f])}  ->  {'PASS (exploratory)' if v else 'fail'}\n"
              f"      periods: " + ' | '.join(f"{p}: {fm(D[f & (D.per == p)])} vs {fm(D[~f & (D.per == p)])}" for p in ('2018-21', '2022+'))
              + f"\n      eras: " + ' ; '.join(es) + f" ({ne}/{tot})\n      within-week permutation p: return {ps[0]:.3f}, win {ps[1]:.3f}")
print("\n  whole tree (967 / 971, for reference): skew 967 eras 2/5, 971 standardized family p return 0.061, win 1.000 (win rate LOWER); put/call volume 967 0/5, 971 family p 0.915 / 1.000")
