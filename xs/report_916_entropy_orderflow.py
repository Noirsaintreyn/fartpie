"""916 (declared in IDEOLOGY before results): entropy alone, order-flow imbalance alone, on 15m flips; win rate, then peak, then return. Run from the repo root after 915."""
import glob, math, numpy as np, pandas as pd, warnings, statsmodels.api as sm
warnings.filterwarnings('ignore')
LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; ERAS = ['18-19', '20-21', '22', '23-24', '25-26']
X = pd.read_pickle('/home/claude/data912/out/lab915.pkl'); X = X[X.OI4.notna() & X.H.notna()].copy()
def rth(b):
    b = b.copy(); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None); b = b.drop_duplicates('t').set_index('t').sort_index()
    m = b.index.hour * 60 + b.index.minute; return b[(m >= 570) & (m < 960)]
def ent(r, w, nb=10):
    out = np.full(len(r), np.nan)
    for i in range(w, len(r)):
        x = r[i - w + 1:i + 1]; lo, hi = x.min(), x.max()
        if hi <= lo: out[i] = 0.0; continue
        c = np.bincount(np.minimum(((x - lo) / (hi - lo) * nb).astype(int), nb - 1), minlength=nb) / w; c = c[c > 0]; out[i] = -(c * np.log(c)).sum() / np.log(nb)
    return out
Phi = np.vectorize(lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2))))
for c in ('H20', 'H80', 'OI1', 'OI8'): X[c] = np.nan
for f in sorted(glob.glob(LSE + '*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_15m')[0]; idx = X.index[X.tk == tk]
    if not len(idx): continue
    b = rth(pd.read_parquet(f)); r = np.log(b.close).diff().values; dp = b.close.diff(); sd = dp.rolling(96).std().shift(1)
    v = (2 * pd.Series(Phi((dp / sd).fillna(0).values), index=b.index) - 1) * b.volume
    S = pd.DataFrame({'H20': ent(r, 20), 'H80': ent(r, 80), 'OI1': (v / b.volume).where(sd.notna()).values,
                      'OI8': (v.rolling(8).sum() / b.volume.rolling(8).sum()).where(sd.notna()).values}, index=b.index)
    pos = S.index.searchsorted(X.loc[idx, 't'].values)
    for c in S.columns: X.loc[idx, c] = S[c].values[np.clip(pos, 0, len(S) - 1)]
X['win'] = (X.pnl > 0).astype(float); X['runA'] = X.run / X.ATRP; y = X.t.dt.year
X['half'] = np.where(y.isin([2019, 2020, 2021]), 'train', 'test'); X['era'] = np.select([y <= 2019, y <= 2021, y == 2022, y <= 2024], ERAS[:4], ERAS[4]); X['m'] = X.t.dt.to_period('M'); X['day'] = X.t.dt.normalize()
def tcut(col, q=5):
    out = pd.Series(np.nan, index=X.index)
    for mm in sorted(X.m.unique()):
        w = X[(X.m < mm) & (X.m >= mm - 12)][col].dropna()
        if len(w) < 500: continue
        e = np.quantile(w, np.linspace(0, 1, q + 1)[1:-1]); s = X.m == mm; out[s] = np.searchsorted(e, X.loc[s, col].values, side='right')
    return out
TOP = pd.Series(False, index=X.index)
for mm in sorted(X.m.unique()):
    w = X[(X.m < mm) & (X.m >= mm - 12)].R12.dropna()
    if len(w) >= 500: s = X.m == mm; TOP[s] = X.loc[s, 'R12'] >= w.quantile(.8)
X['BIG'] = TOP
def report(col, good_high, label, primary=True):
    X['_q'] = tcut(col)
    for sn, Z in (('ALL flips', X), ("big-move bot's top fifth", X[X.BIG])):
        Z = Z.dropna(subset=['_q']); best, worst = (4, 0) if good_high else (0, 4)
        rows = ' | '.join(f"Q{int(k) + 1}: win {g.win.mean():.1%} peak {g.run.mean():+.2%} ({g.runA.mean():.2f}A) ret {g.pnl.mean():+.2%}" for k, g in Z.groupby('_q'))
        B = Z[Z._q.isin([best, worst])].copy(); B['D'] = (B._q == best).astype(float); out = []
        for yv, f in (('win', lambda v: f'{v * 100:+.1f} pts'), ('run', lambda v: f'{v:+.2%}'), ('pnl', lambda v: f'{v:+.2%}')):
            r = sm.OLS(B[yv], sm.add_constant(B.D)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(B.day)[0]})
            d = lambda g: g[g.D == 1][yv].mean() - g[g.D == 0][yv].mean()
            out.append((yv, r.params['D'], r.tvalues['D'], d(B[B.half == 'train']), d(B[B.half == 'test']), [d(B[B.era == e]) for e in ERAS], f))
        w = out[0]; ok = w[2] >= 2 and w[3] > 0 and w[4] > 0
        print(f"\n{label} | {sn} (n {len(Z)}){'' if primary else '  [sensitivity]'}\n  {rows}")
        for yv, c, t, tr, te, er, f in out:
            print(f"  best-minus-worst fifth {yv:4s}: {f(c)} (t {t:5.2f}) train {f(tr)} test {f(te)} | eras " + ' '.join(f"{e} {f(v)}" for e, v in zip(ERAS, er)))
        if primary: print(f"  -> {'PASS' if ok else 'fail'} on win rate")
report('H', False, 'ENTROPY (40 bars) - low is better')
report('OI4', True, 'ORDER FLOW (4 bars) - high is better')
for sn, Z in (('ALL flips', X), ("big-move bot's top fifth", X[X.BIG])):
    lo, hi = Z[Z.H < .8], Z[Z.H >= .8]
    print(f"\nENTROPY fixed cut, {sn}: < 0.8 n {len(lo)} win {lo.win.mean():.1%} peak {lo.run.mean():+.2%} ret {lo.pnl.mean():+.2%} | >= 0.8 n {len(hi)} win {hi.win.mean():.1%} peak {hi.run.mean():+.2%} ret {hi.pnl.mean():+.2%}")
for col, gh, lab in (('H20', False, 'ENTROPY 20 bars'), ('H80', False, 'ENTROPY 80 bars'), ('OI1', True, 'ORDER FLOW flip bar only'), ('OI8', True, 'ORDER FLOW 8 bars')):
    report(col, gh, lab, primary=False)
X.drop(columns=['_q']).to_pickle('/home/claude/data912/out/flips916.pkl')
