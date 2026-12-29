"""917 (declared in IDEOLOGY before results): which reads separate jumps from chop-outs at equal stop distance. Run from the repo root after 916."""
import glob, numpy as np, pandas as pd, warnings, statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')
LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; ERAS = ['18-19', '20-21', '22', '23-24', '25-26']
X = pd.read_pickle('/home/claude/data912/out/flips916.pkl').copy()
def rth(b):
    b = b.copy(); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None); b = b.drop_duplicates('t').set_index('t').sort_index()
    m = b.index.hour * 60 + b.index.minute; return b[(m >= 570) & (m < 960)]
for c in ('VWAPd', 'E20d', 'E50d', 'E20s', 'BARS'): X[c] = np.nan
for f in sorted(glob.glob(LSE + '*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_15m')[0]; idx = X.index[X.tk == tk]
    if not len(idx): continue
    b = rth(pd.read_parquet(f)); day = b.index.normalize(); tp = (b.high + b.low + b.close) / 3
    vw = (tp * b.volume).groupby(day).cumsum() / b.volume.groupby(day).cumsum().replace(0, np.nan)
    e20 = b.close.ewm(span=20, adjust=False).mean(); e50 = b.close.ewm(span=50, adjust=False).mean()
    pc = b.close.shift(1); tr = pd.concat([b.high - b.low, (b.high - pc).abs(), (b.low - pc).abs()], axis=1).max(axis=1); a15 = tr.ewm(alpha=1 / 14, adjust=False).mean()
    T = b.index.values; i0 = np.searchsorted(T, X.loc[idx, 't'].values); ie = np.searchsorted(T, X.loc[idx, 'exit'].values, 'right') - 1; i0c = np.clip(i0, 0, len(T) - 1)
    ad = (X.loc[idx, 'ATRP'].values * b.close.values[i0c])
    X.loc[idx, 'VWAPd'] = (b.close.values[i0c] - vw.values[i0c]) / ad; X.loc[idx, 'E20d'] = (b.close.values[i0c] - e20.values[i0c]) / ad
    X.loc[idx, 'E50d'] = (b.close.values[i0c] - e50.values[i0c]) / ad; X.loc[idx, 'E20s'] = (e20.values[i0c] - e20.values[np.clip(i0c - 4, 0, None)]) / ad
    X.loc[idx, 'BARS'] = ie - i0
X['CHOP'] = (X.BARS <= 4).astype(float); X['JUMP'] = (X.runA >= 1).astype(float); X['TOD'] = X.t.dt.hour * 60 + X.t.dt.minute + 15
X['ABOVE_VWAP'] = (X.VWAPd > 0).astype(float); X['ABOVE_E50'] = (X.E50d > 0).astype(float)
X['DQ'] = pd.qcut(X.DIST.rank(method='first'), 5, labels=False); X['lFVOL'] = np.log1p(X.FVOL)
print(f"flips {len(X)}: WIN {X.win.mean():.1%} CHOP {X.CHOP.mean():.1%} JUMP {X.JUMP.mean():.1%}; corr with DIST: " + ' '.join(f"{c} {X[c].corr(X.DIST, method='spearman'):+.2f}" for c in ('VWAPd', 'E20d', 'E50d', 'OI1', 'lFVOL', 'FRNG')))
READS = [('OI1', 1, 'order flow, flip bar'), ('OI4', 1, 'order flow, 4 bars'), ('H20', -1, 'entropy 20 (low better)'), ('H', -1, 'entropy 40 (low better)'),
         ('lFVOL', 1, 'flip-bar relative volume'), ('FRNG', 1, 'flip-bar range'), ('BLEN', 1, 'bear-phase length'), ('BDD', -1, 'bear drawdown (deeper)'), ('TSF', 1, 'bars since prior flip'),
         ('VWAPd', 1, 'close vs session VWAP'), ('E20d', 1, 'close vs EMA20'), ('E50d', 1, 'close vs EMA50'), ('E20s', 1, 'EMA20 slope')]
def strat(col, sign):
    Z = X.dropna(subset=[col]).copy(); Z['T3'] = Z.groupby('DQ')[col].transform(lambda s: pd.qcut(s.rank(method='first'), 3, labels=False))
    B = Z[Z.T3.isin([0, 2])].copy(); B['D'] = ((B.T3 == 2) if sign > 0 else (B.T3 == 0)).astype(float)
    Xm = pd.concat([B[['D']], pd.get_dummies(B.DQ, prefix='dq', drop_first=True).astype(float)], axis=1); Xm = sm.add_constant(Xm); res = {}
    for yv in ('win', 'run', 'pnl', 'CHOP', 'JUMP'):
        r = sm.OLS(B[yv], Xm).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(B.day)[0]})
        hs = {h: sm.OLS(B.loc[B.half == h, yv], Xm.loc[B.half == h]).fit().params['D'] for h in ('train', 'test')}
        es = [sm.OLS(B.loc[B.era == e, yv], Xm.loc[B.era == e]).fit().params['D'] if (B.era == e).sum() > 200 else np.nan for e in ERAS]
        res[yv] = (r.params['D'], r.tvalues['D'], hs['train'], hs['test'], es)
    return res
print('\nEACH READ, best-minus-worst third at EQUAL stop distance (DIST-fifth fixed effects): WIN pts | PEAK | RETURN | CHOP pts | JUMP pts  [t]  (train / test for WIN)')
PASS = []
for col, s, lab in READS:
    R = strat(col, s); w = R['win']; ch = R['CHOP']
    ok = (w[1] >= 2 and w[2] > 0 and w[3] > 0) or (ch[1] <= -2 and ch[2] < 0 and ch[3] < 0)
    if ok: PASS.append(lab)
    print(f"  {lab:28s} WIN {w[0] * 100:+5.1f} [{w[1]:+5.2f}] ({w[2] * 100:+.1f}/{w[3] * 100:+.1f}) | PEAK {R['run'][0]:+.2%} [{R['run'][1]:+5.2f}] | RET {R['pnl'][0]:+.2%} [{R['pnl'][1]:+5.2f}] | "
          f"CHOP {ch[0] * 100:+5.1f} [{ch[1]:+5.2f}] | JUMP {R['JUMP'][0] * 100:+5.1f} [{R['JUMP'][1]:+5.2f}] {'PASS' if ok else ''} | WIN eras " + ' '.join(f"{v * 100:+.1f}" for v in w[4]))
print('\nTIME OF DAY (flip close), inside DIST fifths (mean over fifths):')
X['TB'] = pd.cut(X.TOD, [584, 630, 690, 840, 961], labels=['9:45-10:30', '10:45-11:30', '11:45-14:00', '14:15-16:00'])
for k, g in X.groupby('TB'):
    print(f"  {k:12s} n {len(g):5d} WIN {g.groupby('DQ').win.mean().mean():.1%} PEAK {g.groupby('DQ').run.mean().mean():+.2%} RET {g.groupby('DQ').pnl.mean().mean():+.2%} CHOP {g.groupby('DQ').CHOP.mean().mean():.1%} JUMP {g.groupby('DQ').JUMP.mean().mean():.1%}")
print('\nVWAP / EMA50 side, inside DIST fifths:')
for nm, col in (('above session VWAP', 'ABOVE_VWAP'), ('above EMA50', 'ABOVE_E50')):
    for v, g in X.groupby(col): print(f"  {nm} = {int(v)}: n {len(g):5d} WIN {g.groupby('DQ').win.mean().mean():.1%} PEAK {g.groupby('DQ').run.mean().mean():+.2%} RET {g.groupby('DQ').pnl.mean().mean():+.2%} CHOP {g.groupby('DQ').CHOP.mean().mean():.1%}")
# combined rolling HGB
FE = ['DIST', 'OI1', 'OI4', 'H20', 'H', 'lFVOL', 'FRNG', 'BLEN', 'BDD', 'TSF', 'VWAPd', 'E20d', 'E50d', 'E20s', 'TOD', 'ATRP']
for yv in ('CHOP', 'JUMP'):
    X['P_' + yv] = np.nan
    for mm in sorted(X.m.unique()):
        W = X[(X.m >= mm - 12) & (X.m < mm) & (X.exit < mm.to_timestamp())]; Q = X.m == mm
        if len(W) < 1500: continue
        mdl = HistGradientBoostingClassifier(max_iter=200, max_depth=3, learning_rate=.05, min_samples_leaf=100, random_state=0).fit(W[FE], W[yv]); X.loc[Q, 'P_' + yv] = mdl.predict_proba(X.loc[Q, FE])[:, 1]
print('\nCOMBINED (rolling 12m HGB, out of sample): AUC model | DIST alone | R12')
X['per'] = np.where(X.t.dt.year <= 2021, '2019-21', '2022+'); X.loc[X.t.dt.year == 2018, 'per'] = '2018'
for yv, sgn in (('CHOP', -1), ('JUMP', 1)):
    for per, g in X.dropna(subset=['P_' + yv, 'R12']).groupby('per'):
        print(f"  {yv} {per:7s} n {len(g):5d} base {g[yv].mean():.1%} | model {roc_auc_score(g[yv], g['P_' + yv]):.3f} | DIST {roc_auc_score(g[yv], sgn * g.DIST):.3f} | R12 {roc_auc_score(g[yv], sgn * g.R12):.3f}")
G = X.dropna(subset=['P_CHOP', 'P_JUMP']).copy(); G['score'] = G.P_JUMP.rank(pct=True) - G.P_CHOP.rank(pct=True)
q = pd.qcut(G.score.rank(method='first'), 5, labels=False)
print('  jump-minus-chop score fifths (low -> high): ' + ' | '.join(f"WIN {x.win.mean():.0%} PEAK {x.run.mean():+.2%} RET {x.pnl.mean():+.2%} CHOP {x.CHOP.mean():.0%} JUMP {x.JUMP.mean():.0%} DIST {x.DIST.median():.2f}" for _, x in G.groupby(q)))
print('\nPASS reads:', PASS or 'none')
X.to_pickle('/home/claude/data912/out/flips917.pkl')
