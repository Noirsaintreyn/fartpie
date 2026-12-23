"""833: expected-move model on sub-$5 1h and 4h vector flips (IDEOLOGY 833)."""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from scipy.stats import spearmanr
from vector_pine import run_state_machine
H = pickle.load(open('/home/claude/data833/h1.pkl', 'rb'))
D7 = pd.read_pickle('/home/claude/data772/daily.pkl'); FR = pd.read_pickle('/home/claude/data808/fresh809.pkl'); ALL = {**D7, **FR}
def dfeat(z):
    z = z.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']].dropna(); z.index = pd.to_datetime(z.index).tz_localize(None) if getattr(z.index, 'tz', None) else pd.to_datetime(z.index)
    c, h, l, v = z.close, z.high, z.low, z.volume.astype(float); pc = c.shift(); tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1); atr = tr.ewm(alpha=1 / 14, adjust=False).mean(); r2 = np.log(c / pc) ** 2
    F = pd.DataFrame(dict(ATRP=atr / c, RVd=r2, RVw=r2.rolling(5).mean(), RVm=r2.rolling(22).mean(), D20=np.log(c / c.rolling(20).mean()), D50=np.log(c / c.rolling(50).mean()),
                          D200=np.log(c / c.rolling(200).mean()), R5=np.log(c / c.shift(5)), R20=np.log(c / c.shift(20)), LPX=np.log(c), LDV=np.log((c * v).rolling(20).median()), DV=(c * v).rolling(20).median()))
    return F.shift(1)                                                        # known at the prior close
def flips(b, tf, tk, DF):
    q = b.reset_index().rename(columns={'index': 'dt', 'Datetime': 'dt', 'Date': 'dt'}); q.columns = ['dt'] + list(q.columns[1:])
    reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=np.arange(len(q)))); reg, lv, atr = np.asarray(reg), np.asarray(lv, float), np.asarray(atr, float)
    c, h, v = q.close.values, q.high.values, q.volume.values.astype(float); vm = pd.Series(v).rolling(20).median().shift(1).values; out = []
    pc = np.r_[np.nan, c[:-1]]; trr = np.nanmax(np.c_[q.high - q.low, np.abs(q.high - pc), np.abs(q.low - pc)], axis=1); iatr = pd.Series(trr).ewm(alpha=1 / 14, adjust=False).mean().values
    for i in np.where((reg == 1) & (np.r_[0, reg[:-1]] != 1))[0]:
        if i < 60 or c[i] >= 5: continue
        nx = np.where(reg[i + 1:] != 1)[0]
        if not len(nx): continue
        j = i + 1 + nx[0]; d = pd.Timestamp(q.dt[i]).normalize(); k = DF.index.searchsorted(d, 'right') - 1
        if k < 0: continue
        dfr = DF.iloc[k]
        if not (dfr.DV >= 5e5): continue
        out.append(dict(tk=tk, tf=tf, t=q.dt[i], exit=q.dt[j], px=c[i], RUN=h[i + 1:j + 1].max() / c[i] - 1, ret=c[j] / c[i] - 1, FRNG=(q.high[i] - q.low[i]) / iatr[i] if iatr[i] > 0 else np.nan,
                        FVOL=v[i] / vm[i] if vm[i] > 0 else np.nan, HOUR=pd.Timestamp(q.dt[i]).hour + pd.Timestamp(q.dt[i]).minute / 60, DIST=(c[i] - lv[i]) / atr[i] if atr[i] > 0 else np.nan, **dfr.drop('DV').to_dict()))
    return out
rows = []
for tk, b in H.items():
    if b is None or len(b) < 200 or tk not in ALL: continue
    DF = dfeat(ALL[tk]); b = b[(b.index.time >= pd.Timestamp('09:30').time()) & (b.index.time < pd.Timestamp('16:00').time())]
    rows += flips(b, '1h', tk, DF)
    key = b.index.normalize() + pd.to_timedelta(np.where(b.index.time < pd.Timestamp('13:30').time(), 13.5, 16.0), unit='h')
    b4 = b.groupby(key).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), volume=('volume', 'sum'))
    rows += flips(b4, '4h', tk, DF)
A = pd.DataFrame(rows); A['t'] = pd.to_datetime(A.t); A['exit'] = pd.to_datetime(A.exit); A.to_pickle('/home/claude/data833/flips.pkl')
print(f"flips: 1h {int((A.tf == '1h').sum()):,} | 4h {int((A.tf == '4h').sum()):,} ({A.t.min():%Y-%m} -> {A.t.max():%Y-%m}); names {A.tk.nunique()}")
FEAT = ['ATRP', 'RVd', 'RVw', 'RVm', 'D20', 'D50', 'D200', 'R5', 'R20', 'LPX', 'LDV', 'FRNG', 'FVOL', 'HOUR', 'DIST']; LOGF = {'ATRP', 'RVd', 'RVw', 'RVm', 'FRNG', 'FVOL'}
def model(L, months, minn=150):
    X = L[FEAT].copy()
    for f in LOGF: X[f] = np.log(X[f].clip(lower=1e-8))
    X = X.replace([np.inf, -np.inf], np.nan); y = np.log1p(L.RUN); ok = X.notna().all(axis=1) & y.notna(); P = pd.Series(np.nan, index=L.index); mon = L.t.dt.to_period('M')
    for m in sorted(mon.unique()):
        ms = m.to_timestamp(); tr = ok & (L.exit < ms) & (L.t >= ms - pd.DateOffset(months=months)); te = (mon == m) & X.notna().all(axis=1)
        if tr.sum() < minn or not te.any(): continue
        Am = X[tr].values; mu, sd = Am.mean(0), Am.std(0); sd[sd == 0] = 1; Az = np.c_[np.ones(len(Am)), (Am - mu) / sd]; beta = np.linalg.solve(Az.T @ Az + np.eye(Az.shape[1]), Az.T @ y[tr].values)
        P[te] = np.c_[np.ones(te.sum()), (X[te].values - mu) / sd] @ beta
    return P
for tf in ('1h', '4h'):
    L = A[A.tf == tf].reset_index(drop=True)
    for months in (12, 6):
        L['P'] = model(L, months); Z = L.dropna(subset=['P', 'RUN']).copy()
        if len(Z) < 100: print(f"  {tf} {months}m: only {len(Z)} scored"); continue
        Z['half'] = Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
        Z['big'] = Z.groupby('half').RUN.transform(lambda s: s >= s.quantile(.9)); Z['q'] = Z.groupby('half').P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
        top, bot = Z[Z.q == 5], Z[Z.q == 1]; rho, p = spearmanr(Z.P, Z.RUN)
        halves = ' '.join(f"{h} {spearmanr(g.P, g.RUN)[0]:+.2f} (n {len(g)})" for h, g in Z.groupby('half') if len(g) >= 30)
        print(f"  {tf} {months:2d}m window: scored {len(Z):,} ({Z.t.min():%Y-%m} ->) | rho {rho:+.2f} (p {p:.3f}) by half-year: {halves} | top-10% runs in the top fifth {Z[Z.big].q.eq(5).mean():.0%}"
              f" | median run top {top.RUN.median():.1%} vs bottom {bot.RUN.median():.1%} | +30% {(top.RUN >= .3).mean():.0%} vs {(bot.RUN >= .3).mean():.0%} | +100% {(top.RUN >= 1).mean():.0%} vs {(bot.RUN >= 1).mean():.0%}"
              f" | kept at the vector exit {top.ret.mean():+.1%} vs {bot.ret.mean():+.1%}")
print('  reference daily sub-$5 (829/830): rho +0.23 / +0.22 (22-23 / 24-26), catch 38-39%, +100% top fifth 24% vs bottom 6% ($1-5)')
