"""850: the barrier race against an empirical placebo coin, drift-adjusted p0, costs and a bootstrap interval (IDEOLOGY 850)."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
D6 = pd.read_pickle(S + 'daily660.pkl'); D7 = pd.read_pickle('/home/claude/data772/daily.pkl'); FR = pd.read_pickle('/home/claude/data808/fresh809.pkl'); ALL = {**D7, **FR}
R = pd.read_pickle('/home/claude/data833/r841.pkl')
R['era'] = np.where(R.book == 'lc', np.select([R.t.dt.year <= 2021, R.t.dt.year <= 2023], ['19-21', '22-23'], '24-26'), R.t.dt.year.astype(str) + np.where(R.t.dt.month <= 6, 'H1', 'H2'))
R['q'] = R.groupby(['book', 'tf', 'era']).P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
TOP = R[(R.q == 5) & (R.risk > 0) & (R.fc > 0)]; KEY = {(r.book, r.tf, r.tk): g for (r_book, r_tf, r_tk), g in [] for r in []}
G = {k: g for k, g in TOP.groupby(['book', 'tf', 'tk'])}; rng = np.random.default_rng(7)
def race(h, c, i, W, L, cap=3000):
    e = c[i]; up, dn = e * (1 + W), e * (1 - L); hh, cc = h[i + 1:i + 1 + cap], c[i + 1:i + 1 + cap]
    a = np.argmax(hh >= up) if (hh >= up).any() else 10**9; b = np.argmax(cc <= dn) if (cc <= dn).any() else 10**9
    return np.nan if a == b == 10**9 else float(a < b)
def drift_p0(z, t, W, L):
    k = z.index.searchsorted(t.normalize(), 'left') - 1
    if k < 253: return np.nan
    r = np.log(z.close.values[k - 252:k + 1]); d = np.diff(r); mu, s2 = d.mean(), d.var()
    a, b = np.log(1 + W), -np.log(1 - L); th = 2 * mu / s2
    if abs(th) < 1e-9: return b / (a + b)
    return (1 - np.exp(th * b)) / (np.exp(-th * a) - np.exp(th * b))
def dn(z):
    z = z.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']].dropna(); z.index = pd.to_datetime(z.index); return z.sort_index()
rows = []
def run(book, tf, tk, q, z):
    g = G.get((book, tf, tk))
    if g is None: return
    h, c = q.high.values.astype(float), q.close.values.astype(float); idx = q.index
    for r in g.itertuples():
        if r.t not in idx: continue
        i = idx.get_loc(r.t); pf = race(h, c, i, r.fc, r.risk)
        lo, hi = idx.searchsorted(r.t - pd.Timedelta(days=60)), idx.searchsorted(r.t + pd.Timedelta(days=60))
        j = int(rng.integers(lo, max(lo + 1, min(hi, len(idx) - 2)))); pp = race(h, c, j, r.fc, r.risk)
        rows.append(dict(book=book, tf=tf, tk=tk, t=r.t, W=r.fc, L=r.risk, p_flip=pf, p_plac=pp, p0=r.risk / (r.fc + r.risk), p0d=drift_p0(z, r.t, r.fc, r.risk) if z is not None else np.nan))
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    x = pd.read_parquet(f); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = x.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b = b[b.volume > 0]; z = dn(D6[tk]) if tk in D6 else None
    for tf in ('15m', '1h'): run('lc', tf, tk, EM.resample(b, tf, 'pre'), z)
H = pickle.load(open('/home/claude/data833/h1.pkl', 'rb'))
for tk, b in H.items():
    if b is None or len(b) < 200: continue
    b = b.copy(); b.index = pd.to_datetime(b.index); b.index = b.index.tz_localize(None) if b.index.tz is not None else b.index; z = dn(ALL[tk]) if tk in ALL else None
    for tf in ('1h', '4h'): run('sc', tf, tk, EM.resample(b, tf, 'rth'), z)
A = pd.DataFrame(rows); A.to_pickle('/home/claude/data833/r850.pkl')
for (book, tf), Z in A.groupby(['book', 'tf']):
    Z = Z.dropna(subset=['p_flip', 'p_plac']).copy(); cost = .0002 if book == 'lc' else .002; Z['m'] = Z.t.dt.to_period('M'); WL = (Z.W + Z.L).mean()
    d = Z.p_flip.mean() - Z.p_plac.mean(); ms = Z.m.unique(); gi = {m: Z.index[Z.m == m].values for m in ms}; bs = []
    for _ in range(1000):
        s = Z.loc[np.concatenate([gi[m] for m in rng.choice(ms, len(ms))])]; bs.append(s.p_flip.mean() - s.p_plac.mean())
    lo, hi = np.percentile(bs, [5, 95])
    print(f"\n{book} {tf} top fifth: {len(Z):,} races | mean W {Z.W.mean():.1%} L {Z.L.mean():.1%}")
    print(f"   p flip {Z.p_flip.mean():.1%} | placebo (same stock, random time) {Z.p_plac.mean():.1%} | zero-drift p0 {Z.p0.mean():.1%} | drift-adjusted p0 {Z.p0d.mean():.1%}")
    print(f"   p flip - placebo {d:+.1%} (90% interval {lo:+.1%} to {hi:+.1%}) -> edge (W+L)(p - p_placebo) {WL * d:+.2%}, net of costs {WL * d - cost:+.2%} (interval {WL * lo - cost:+.2%} to {WL * hi - cost:+.2%})")
    for e, g in Z.groupby(Z.t.dt.year): print(f"      {e}{' (bear)' if e in (2018, 2022) else ''}: flip {g.p_flip.mean():.0%} vs placebo {g.p_plac.mean():.0%} (n {len(g)})")
