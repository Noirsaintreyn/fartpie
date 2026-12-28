"""907d (declared in IDEOLOGY before results): macro tailwind, NQ decision point, flip-bar volume how-far table, size gates. Run from the repo root."""
import sys, numpy as np, pandas as pd, warnings, statsmodels.api as sm
from scipy import stats
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
d = pd.read_pickle('/home/claude/data907/out/flips907.pkl'); ERAS = ['18-19', '20-21', '22', '23-24', '25-26']
def prep(F, daily=False):
    F = F[F.mfe_atr.notna()].copy()
    if daily: F = F[~F.open_trade]
    F['y'] = F.mfe_atr.clip(lower=0); yr = F.entry.dt.year; F['half'] = np.where(yr.isin([2019, 2020, 2021]), 'train', 'test')
    F['era'] = np.select([yr <= 2019, yr <= 2021, yr == 2022, yr <= 2024], ERAS[:4], ERAS[4]); F['mon'] = F.entry.dt.strftime('%Y-%m')
    F['R'] = (F.CL_st == -1).astype(int) + (F.TNX_st == -1); F['nqd'] = F.NQ_e.abs(); return F
def sp_t(D, x, y='y'):
    D = D[[x, y, 'mon']].dropna(); D = D.assign(ry=D[y].rank(pct=True), rx=D[x].rank(pct=True))
    if len(D) < 30: return np.nan, np.nan
    r = sm.OLS(D.ry, sm.add_constant(D.rx)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(D.mon)[0]}); return stats.spearmanr(D[x], D[y])[0], r.tvalues['rx']
SETS = {'15m': prep(d['F1'][d['F1'].track == '15m']), '1h': prep(d['F1'][d['F1'].track == '1h']), 'daily': prep(d['F2'], True)}
for lab, F in SETS.items():
    print(f'\n######## {lab} flips n {len(F)}')
    print(' D1 macro tailwind R = [crude falling] + [yields falling]:')
    print('   ' + ' | '.join(f"R={r}: n {int((F.R == r).sum())} MFE mean {F[F.R == r].y.mean():.2f} med {F[F.R == r].y.median():.2f} reach2 {(F[F.R == r].y >= 2).mean():.0%} ret {F[F.R == r].ret.mean():+.2%}" for r in range(3)))
    for y in ('y', 'ret'):
        r, t = sp_t(F, 'R', y); a = sp_t(F[F.half == 'train'], 'R', y)[0]; b = sp_t(F[F.half == 'test'], 'R', y)[0]
        print(f"   {('MFE' if y == 'y' else 'return'):6s} Spearman {r:+.3f} t {t:5.2f} | train {a:+.3f} test {b:+.3f} {'PASS' if t >= 2 and a > 0 and b > 0 else 'fail'} | eras " + ' '.join(f"{e} {sp_t(F[F.era == e], 'R', y)[0]:+.3f}" for e in ERAS))
    print('   R=2 minus R=0 by era (mean MFE / mean return): ' + ' '.join(f"{e} {F[(F.era == e) & (F.R == 2)].y.mean() - F[(F.era == e) & (F.R == 0)].y.mean():+.2f} / {F[(F.era == e) & (F.R == 2)].ret.mean() - F[(F.era == e) & (F.R == 0)].ret.mean():+.2%}" for e in ERAS))
    print(' D2 NQ distance to its daily vector at the prior close (|e| in ATR):')
    F['nqb'] = pd.cut(F.nqd, [-.01, .5, 2, 99], labels=['<=0.5 (decision point)', '0.5-2', '>2 (extended)'])
    for h in ('all', 'train', 'test'):
        G = F if h == 'all' else F[F.half == h]; grp = [g.y.values for _, g in G.groupby('nqb') if len(g) > 10]
        print(f"   {h:5s} KW p {stats.kruskal(*grp).pvalue:.3f} | " + ' | '.join(f"{k}: n {len(g)} mean {g.y.mean():.2f} med {g.y.median():.2f} reach2 {(g.y >= 2).mean():.0%} ret {g.ret.mean():+.2%}" for k, g in G.groupby('nqb')))
    print(' D3 how far by flip-bar relative volume quintile (cuts from 2019-21 flips): reach 1 / 2 / 3 ATR, median MFE')
    cuts = F[F.half == 'train'].RVOL15.quantile([.2, .4, .6, .8]).values; F['rvq'] = np.searchsorted(cuts, F.RVOL15.values) + 1
    for h in ('train', 'test'):
        G = F[F.half == h]; print(f"   {h:5s} " + ' | '.join(f"Q{q}: {(g.y >= 1).mean():.0%}/{(g.y >= 2).mean():.0%}/{(g.y >= 3).mean():.0%} med {g.y.median():.2f} n{len(g)}" for q, g in G.groupby('rvq')))
    print('   test by era (reach 2 ATR, Q1 vs Q5): ' + ' '.join(f"{e} {(F[(F.era == e) & (F.rvq == 1)].y >= 2).mean():.0%} vs {(F[(F.era == e) & (F.rvq == 5)].y >= 2).mean():.0%}" for e in ERAS))
    SETS[lab] = F
# D4 size gates on the live book
F1 = pd.concat([SETS['15m'], SETS['1h']]); T = pd.read_pickle(SP + 't713A.pkl')['T']; C = T[T.entry >= '2019-08-13'].reset_index(drop=True)
C = C.merge(F1[['tk', 'entry', 'h1', 'R', 'rvq']].drop_duplicates(['tk', 'entry', 'h1']), on=['tk', 'entry', 'h1'], how='left'); bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(w=None):
    Y = C.assign(W=1.0 if w is None else w).sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; pnl = {}; n = 0
    for e, x, r, ww in zip(Y.entry.values, Y.exit.values, Y.ret.values, Y.W.values):
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(x); n += 1; dd = pd.Timestamp(x).normalize(); pnl[dd] = pnl.get(dd, 0.0) + ww * r / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r, n):
    c = mstats(r); return f"  {nm:44s} trades {n:4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
def era_stats(r): return ' | '.join(f"{e} Sh {mstats(r[(r.index.year >= a) & (r.index.year <= b)])[0]:.2f} DD {mstats(r[(r.index.year >= a) & (r.index.year <= b)])[2]:.1%}" for e, (a, b) in E3)
base, nb = book(); print(f'\nD4 SIZE GATES (book rows {len(C)}; gated trades at 0.5x)'); print(fmt('LIVE', base, nb) + ' || ' + era_stats(base))
for nm, mask in (('R=0 (crude + yields rising) 0.5x, 15m track', (C.R == 0) & ~C.h1), ('R=0 0.5x, both tracks', C.R == 0), ('flip-bar RVOL bottom fifth 0.5x, 15m track', (C.rvq == 1) & ~C.h1)):
    w = np.where(mask.fillna(False).values, .5, 1.0); r, n = book(w); ok, ne, p = verdict(r, base, bd)
    print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'} || " + era_stats(r))
