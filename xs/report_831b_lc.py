"""831 B: new volatility inputs for the run model - sub-$5 daily and large-cap 15m/1h."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from scipy.stats import spearmanr
from arch import arch_model
def newfeats(z):
    """z: daily OHLC (lowercase). -> DataFrame of the new inputs per day (known at that day's close), GJR next-day vol."""
    c, h, l, o = z.close, z.high, z.low, z.open; r = np.log(c / c.shift()); n = 22
    up = (r.clip(lower=0) ** 2).rolling(n).sum(); dn = (r.clip(upper=0) ** 2).rolling(n).sum(); rv = (r ** 2).rolling(n).sum()
    bv = (np.pi / 2) * (r.abs() * r.abs().shift()).rolling(n).sum()
    ho, lo_, co, oc = np.log(h / o), np.log(l / o), np.log(c / o), np.log(o / c.shift()); rs = ho * (ho - co) + lo_ * (lo_ - co); k = 0.34 / (1.34 + (n + 1) / (n - 1))
    yz = np.sqrt(oc.rolling(n).var() + k * co.rolling(n).var() + (1 - k) * rs.rolling(n).mean()); pk = np.sqrt((np.log(h / l) ** 2).rolling(n).mean() / (4 * np.log(2)))
    out = pd.DataFrame(dict(RSUP=up, RSDN=dn, YZ22=yz, PK22=pk, JUMP=(1 - bv / rv).clip(-1, 1), VOV=r.abs().rolling(n).std() / r.abs().rolling(n).mean(), SKEW60=r.rolling(60).skew()))
    rr = (r * 100).dropna(); out['GJR'] = np.nan
    if len(rr) > 600:
        try:
            f = arch_model(rr.iloc[:500], mean='Constant', vol='GARCH', p=1, o=1, q=1, dist='t', rescale=False).fit(disp='off')
            w, a, g, b_ = f.params['omega'], f.params['alpha[1]'], f.params['gamma[1]'], f.params['beta[1]']; mu = f.params['mu']
            e = rr.values - mu; s2 = np.empty(len(e)); s2[0] = e[:500].var()
            for i in range(1, len(e)): s2[i] = w + (a + g * (e[i - 1] < 0)) * e[i - 1] ** 2 + b_ * s2[i - 1]
            nxt = np.r_[s2[1:], w + (a + g * (e[-1] < 0)) * e[-1] ** 2 + b_ * s2[-1]]            # forecast for the day after each close
            g_ = pd.Series(np.sqrt(nxt) / 100, index=rr.index); g_.iloc[:500] = np.nan; out['GJR'] = g_.reindex(out.index)
        except Exception: pass
    return out
NEW = ['GJR', 'RSUP', 'RSDN', 'YZ22', 'PK22', 'JUMP', 'VOV', 'SKEW60', 'BMAX']; LOGN = {'GJR', 'RSUP', 'RSDN', 'YZ22', 'PK22', 'BMAX'}
def bmax(D, sig_col):
    """sigma x sqrt(median length in days of the stock's last 5 exited flips; pooled 365d median if none) x sqrt(2/pi)"""
    D = D.copy(); D['len'] = (D.exit - D.t).dt.days.clip(lower=1); out = np.full(len(D), np.nan)
    ex = D.sort_values('exit'); pooled = pd.Series(ex.len.values, index=ex.exit).rolling('365D', min_periods=50).median()
    for tk, g in D.groupby('tk'):
        gx = g.sort_values('exit')
        for i, t in zip(g.index, g.t):
            prev = gx[gx.exit < t].len.values[-5:]; k = pooled.index.searchsorted(t) - 1
            L = np.median(prev) if len(prev) else (pooled.iloc[k] if k >= 0 else np.nan); out[D.index.get_loc(i)] = np.sqrt(D.at[i, sig_col] * 252 / 252) * np.sqrt(L) * np.sqrt(2 / np.pi)
    return out
def fit_score(D, base, extra, minn, eras, logset):
    cols = base + extra; X = D[cols].copy()
    for f in cols:
        if f in logset: X[f] = np.log(X[f].clip(lower=1e-10))
    X = X.replace([np.inf, -np.inf], np.nan); y = np.log1p(D.RUN); ok = X.notna().all(axis=1) & y.notna(); P = pd.Series(np.nan, index=D.index); mon = D.t.dt.to_period('M')
    for m in sorted(mon.unique()):
        ms = m.to_timestamp(); tr = ok & (D.exit < ms) & (D.t >= ms - pd.DateOffset(months=12)); te = (mon == m) & X.notna().all(axis=1)
        if tr.sum() < minn or not te.any(): continue
        A = X[tr].values; mu, sd = A.mean(0), A.std(0); sd[sd == 0] = 1; A = np.c_[np.ones(len(A)), (A - mu) / sd]; beta = np.linalg.solve(A.T @ A + np.eye(A.shape[1]), A.T @ y[tr].values)
        P[te] = np.c_[np.ones(te.sum()), (X[te].values - mu) / sd] @ beta
    return P
def evaluate(D, P, eras, mask):
    Z = D[mask].assign(P=P[mask]).dropna(subset=['P', 'RUN']).copy(); Z['big'] = Z.groupby(Z.t.dt.year).RUN.transform(lambda s: s >= s.quantile(.9))
    Z['q'] = Z.groupby(Z.t.dt.year).P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1); out = {}
    for e, a, b in eras:
        m = Z.t.dt.year.between(a, b); out[e] = (spearmanr(Z.P[m], Z.RUN[m])[0], Z[m & Z.big].q.eq(5).mean())
    return out
def run_universe(nm, D, base, logset, minn, eras):
    D['BMAX'] = bmax(D, 'RVm'); common = None; R = {}
    for k, extra in [('M0', [])] + [(f'+{f}', [f]) for f in NEW] + [('+ALL', NEW)]:
        R[k] = fit_score(D, base, extra, minn, eras, logset | LOGN)
    common = np.logical_and.reduce([R[k].notna().values for k in R]) & D.RUN.notna().values
    print(f"\n==== {nm}: scored by every variant {common.sum():,} ====")
    b = evaluate(D, R['M0'], eras, common)
    print(f"  {'M0 (current inputs)':22s} " + ' | '.join(f"{e} rho {v[0]:+.3f} catch {v[1]:.0%}" for e, v in b.items()))
    for k in R:
        if k == 'M0': continue
        v = evaluate(D, R[k], eras, common); better = [e for e in v if v[e][0] > b[e][0] and v[e][1] > b[e][1]]; need = len(eras) if len(eras) == 2 else 2
        print(f"  {k:22s} " + ' | '.join(f"{e} rho {v[e][0]:+.3f} ({v[e][0] - b[e][0]:+.3f}) catch {v[e][1]:.0%}" for e in v) + f" -> {'HELPS' if len(better) >= need else 'no'}")
    return R
# ---------------- sub-$5 daily
src = open('xs/report_830_sub1.py').read(); exec(src[:src.index("F['P'] = m0(F, 150)")])
nf = []
for tk, g in F.groupby('tk'):
    z = bars(tk)
    if z is None: continue
    N = newfeats(z); nf.append(pd.DataFrame(N.reindex(g.t.values).values, index=g.index, columns=N.columns))
F = F.join(pd.concat(nf)); F = F[F.t >= '2018-01-01'].copy()
pass  # sub-$5 part already run (report_831b.log first block)
# ---------------- large caps 15m/1h
s28 = open('xs/report_828_biggest_flips.py').read(); exec(s28[:s28.index("y = C.RUN.values")])
LD = pd.read_pickle('/home/claude/data808/lc_daily.pkl'); nf = []
for tk, g in C.groupby('tk'):
    z = LD.get(tk)
    if z is None: continue
    z = z.rename(columns=str.lower)[['open', 'high', 'low', 'close']].dropna(); z.index = pd.to_datetime(z.index).tz_localize(None) if getattr(z.index, 'tz', None) else pd.to_datetime(z.index)
    N = newfeats(z).shift(1)                                                  # prior close for intraday flips
    nf.append(pd.DataFrame(N.reindex(g.entry.dt.normalize().values, method='ffill').values, index=g.index, columns=N.columns))
C = C.join(pd.concat(nf)).rename(columns={'entry': 't'}); C['RUN'] = C.MFE        # 826/828 stored RUN as log MFE; the scorer expects the raw run
BASE = LOGF + LINF + ['h1']; C['h1'] = C.h1.astype(float)
run_universe('LARGE CAPS 15m/1h', C, BASE, set(LOGF), 500, (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)))
