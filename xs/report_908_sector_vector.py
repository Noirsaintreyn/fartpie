"""908 (declared in IDEOLOGY before results): sector ETF above its daily vector -> member stock flips. Run from the repo root."""
import sys, numpy as np, pandas as pd, warnings, statsmodels.api as sm
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
d = pd.read_pickle('/home/claude/data907/out/flips907.pkl'); TREE = pd.read_pickle('/home/claude/data907/out/tree_daily907.pkl')
ERAS = ['18-19', '20-21', '22', '23-24', '25-26']
# sector e (distance to its own daily vector) is not in the flip table: rebuild from the tree's sector state source
sys.path.insert(0, 'xs'); exec(open('xs/report_907_tree.py').read().split("D = {}")[0])        # imports, maps, vec_feats
SE = {}
for k in SECT:
    df = pd.read_parquet(f'/home/claude/data907/bars/{k}_1d.parquet'); f, _ = vec_feats(df); SE[k] = f.e
def prep(F, daily=False):
    F = F[F.mfe_atr.notna()].copy()
    if daily: F = F[~F.open_trade]
    F['y'] = F.mfe_atr.clip(lower=0); yr = F.entry.dt.year; F['half'] = np.where(yr.isin([2019, 2020, 2021]), 'train', 'test')
    F['era'] = np.select([yr <= 2019, yr <= 2021, yr == 2022, yr <= 2024], ERAS[:4], ERAS[4]); F['mon'] = F.entry.dt.strftime('%Y-%m')
    F['sector'] = F.tk.map(S2SEC); F['idx'] = F.sector.map(SEC2IDX); F['idx_st'] = np.where(F.idx == 'NQ', F.NQ_st, F.ES_st)
    F['sec_e'] = [SE[s].asof(t - pd.Timedelta('1D')) if s in SE else np.nan for s, t in zip(F.sector, F.day)]
    F['SB'] = (F.sec_st == 1).astype(int); F['win'] = (F.ret > 0).astype(int); return F
def diff_t(F, col):
    G = F[[col, 'SB', 'mon']].dropna()
    r = sm.OLS(G[col].astype(float), sm.add_constant(G.SB.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(G.mon)[0]}); return r.params['SB'], r.tvalues['SB']
SETS = {'15m': prep(d['F1'][d['F1'].track == '15m']), '1h': prep(d['F1'][d['F1'].track == '1h']), 'daily': prep(d['F2'], True)}
for lab, F in SETS.items():
    b, s_ = F[F.SB == 1], F[F.SB == 0]
    print(f'\n######## {lab} flips n {len(F)} | sector bull {len(b)} ({len(b) / len(F):.0%}) / bear {len(s_)}')
    print(f"  return at exit: bull {b.ret.mean():+.2%} (median {b.ret.median():+.2%}, win {b.win.mean():.0%}) vs bear {s_.ret.mean():+.2%} (median {s_.ret.median():+.2%}, win {s_.win.mean():.0%})")
    print(f"  how far: bull median {b.y.median():.2f} ATR, reach 2 ATR {(b.y >= 2).mean():.0%} vs bear median {s_.y.median():.2f}, reach 2 ATR {(s_.y >= 2).mean():.0%}")
    for col, nm in (('ret', 'return'), ('y', 'MFE_ATR'), ('win', 'win rate')):
        dd, t = diff_t(F, col); a = diff_t(F[F.half == 'train'], col)[0]; c = diff_t(F[F.half == 'test'], col)[0]
        fmtv = (lambda v: f'{v:+.2%}') if col != 'y' else (lambda v: f'{v:+.2f}')
        print(f"  H1 {nm:8s} bull - bear {fmtv(dd)} t {t:5.2f} | train {fmtv(a)} test {fmtv(c)} {'PASS' if t >= 2 and a > 0 and c > 0 else 'fail'} | eras " +
              ' '.join(f"{e} {fmtv(diff_t(F[F.era == e], col)[0])}" for e in ERAS))
    print('  H2 index x sector (mean return, reach 2 ATR, n):')
    for ist in (1, -1):
        print('     index ' + ('bull' if ist == 1 else 'bear') + ': ' + ' | '.join(f"sector {'bull' if sb else 'bear'} {g.ret.mean():+.2%} / {(g.y >= 2).mean():.0%} / n {len(g)}" for sb, g in F[F.idx_st == ist].groupby('SB', sort=False)))
    G = F.dropna(subset=['idx_st']); X = pd.DataFrame({'SB': G.SB, 'IB': (G.idx_st == 1).astype(int)}); r = sm.OLS(G.ret, sm.add_constant(X.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(G.mon)[0]})
    print(f"     return ~ sector bull + index bull: sector {r.params['SB']:+.2%} (t {r.tvalues['SB']:.2f}), index {r.params['IB']:+.2%} (t {r.tvalues['IB']:.2f})")
    print('  H3 by sector (return bull vs bear, n):  ' + ' | '.join(f"{k} {g[g.SB == 1].ret.mean():+.2%} vs {g[g.SB == 0].ret.mean():+.2%} ({(g.SB == 1).sum()}/{(g.SB == 0).sum()})" for k, g in F.groupby('sector') if len(g) >= 60))
    F['eb'] = pd.cut(F.sec_e, [-99, -2, 0, 1, 2.5, 99], labels=['bear, >2 ATR under', 'bear, near', 'bull, 0-1 ATR above', 'bull, 1-2.5 above', 'bull, >2.5 above'])
    print('  H4 sector distance to its vector (mean return / reach 2 ATR / n): ' + ' | '.join(f"{k}: {g.ret.mean():+.2%} / {(g.y >= 2).mean():.0%} / {len(g)}" for k, g in F.groupby('eb')))
F1 = pd.concat([SETS['15m'], SETS['1h']]); T = pd.read_pickle(SP + 't713A.pkl')['T']; C = T[T.entry >= '2019-08-13'].reset_index(drop=True)
C = C.merge(F1[['tk', 'entry', 'h1', 'SB']].drop_duplicates(['tk', 'entry', 'h1']), on=['tk', 'entry', 'h1'], how='left'); bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(w=None):
    Y = C.assign(W=1.0 if w is None else w).sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; pnl = {}; n = 0
    for e, x, r, ww in zip(Y.entry.values, Y.exit.values, Y.ret.values, Y.W.values):
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(x); n += 1; dd = pd.Timestamp(x).normalize(); pnl[dd] = pnl.get(dd, 0.0) + ww * r / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r, n):
    c = mstats(r); return f"  {nm:34s} trades {n:4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
base, nb = book(); print('\nSIZE GATE (sector bear at 0.5x)'); print(fmt('LIVE', base, nb))
for nm, mask in (('sector bear 0.5x, 15m track', (C.SB == 0) & ~C.h1), ('sector bear 0.5x, both tracks', C.SB == 0)):
    w = np.where(mask.fillna(False).values, .5, 1.0); r, n = book(w); ok, ne, p = verdict(r, base, bd); print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
