"""839: indicator inputs for the 837 bull flips (VWAP d/w/m, EMAs, volume, ADX14, daily ADX / Gann / YZ / Turtle)."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
D6 = pd.read_pickle(S + 'daily660.pkl'); D7 = pd.read_pickle('/home/claude/data772/daily.pkl'); FR = pd.read_pickle('/home/claude/data808/fresh809.pkl')
def dnorm(z):
    z = z.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']].dropna(); z.index = pd.to_datetime(z.index)
    if getattr(z.index, 'tz', None) is not None: z.index = z.index.tz_localize(None)
    return z.sort_index()
def adx(h, l, c, n=14):
    pc = np.r_[np.nan, c[:-1]]; up = np.r_[np.nan, np.diff(h)]; dn = -np.r_[np.nan, np.diff(l)]
    pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0); tr = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1)
    sm = lambda x: pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().values; atr = sm(tr); pdi = 100 * sm(pdm) / atr; mdi = 100 * sm(mdm) / atr
    dx = 100 * np.abs(pdi - mdi) / np.where(pdi + mdi > 0, pdi + mdi, np.nan); return sm(np.nan_to_num(dx)), (pdi - mdi) / 100
def gann_series(h, l, c):
    n = len(c); top = np.full(n, np.nan); bot = np.full(n, np.nan); d = 1; hh = ll = 0; eh, el = h[0], l[0]; lt = lb = np.nan
    for i in range(1, n):
        if not (h[i] <= h[i - 1] and l[i] >= l[i - 1]): hh = hh + 1 if h[i] > h[i - 1] else 0; ll = ll + 1 if l[i] < l[i - 1] else 0
        if d == 1:
            eh = max(eh, h[i])
            if ll >= 2: lt = eh; d = -1; el = l[i]; hh = 0
        else:
            el = min(el, l[i])
            if hh >= 2: lb = el; d = 1; eh = h[i]; ll = 0
        top[i], bot[i] = lt, lb
    up = np.zeros(n); u = False
    for i in range(2, n):
        if not u and top[i - 1] == top[i - 1] and c[i] > top[i - 1]: u = True
        elif u and bot[i - 1] == bot[i - 1] and c[i] < bot[i - 1]: u = False
        up[i] = u
    return up
def dextra(z):
    o, h, l, c = (z[k].values.astype(float) for k in ('open', 'high', 'low', 'close')); a, di = adx(h, l, c)
    lo = np.log(o / np.r_[np.nan, c[:-1]]); lc = np.log(c / o); rs = np.log(h / c) * np.log(h / o) + np.log(l / c) * np.log(l / o); n = 22; kk = .34 / (1.34 + (n + 1) / (n - 1))
    yz = np.sqrt((pd.Series(lo).rolling(n).var() + kk * pd.Series(lc).rolling(n).var() + (1 - kk) * pd.Series(rs).rolling(n).mean()) * 252).values
    return pd.DataFrame(dict(DADX=a, DDI=di, GANN=gann_series(h, l, c), YZ=yz, D55H=np.log(c / pd.Series(h).rolling(55).max().values), D20L=np.log(c / pd.Series(l).rolling(20).min().values)), index=z.index)
def bextra(q):
    o, h, l, c, v = (q[k].values.astype(float) for k in ('open', 'high', 'low', 'close', 'volume')); pc = np.r_[np.nan, c[:-1]]
    ia = pd.Series(np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1)).ewm(alpha=1 / 14, adjust=False).mean().values; tp = (h + l + c) / 3; F = {}
    for nm, key in (('VWD', q.index.normalize()), ('VWW', q.index.to_period('W-FRI')), ('VWM', q.index.to_period('M'))):
        g = pd.Series(tp * v).groupby(key).cumsum().values / np.where(pd.Series(v).groupby(key).cumsum().values > 0, pd.Series(v).groupby(key).cumsum().values, np.nan); F[nm] = (c - g) / ia
    e = {s: pd.Series(c).ewm(span=s, adjust=False).mean().values for s in (9, 21, 50)}
    F.update(E9=(c - e[9]) / ia, E21=(c - e[21]) / ia, E50=(c - e[50]) / ia, ESP=(e[9] - e[21]) / ia)
    vm = pd.Series(v).rolling(20).median().shift(1).values; F['V5'] = pd.Series(v).rolling(5).mean().values / np.where(vm > 0, vm, np.nan)
    cv = pd.Series(v).groupby(q.index.normalize()).cumsum(); tod = q.index.strftime('%H:%M'); exp_ = cv.groupby(tod).transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    F['RVOLD'] = cv.values / np.where(exp_.values > 0, exp_.values, np.nan); a, di = adx(h, l, c); F['ADX'] = a; F['DI'] = di
    return pd.DataFrame(F, index=q.index)
Dd = pickle.load(open('/home/claude/data833/flips837.pkl', 'rb')); A = Dd['A']; B = A[A.side == 1]; key = {(r.book, r.tf, r.tk, pd.Timestamp(r.t)): ix for ix, r in zip(B.index, B[['book', 'tf', 'tk', 't']].itertuples(index=False))}
OUT = {}
def add(book, tf, tk, q, DX):
    E = bextra(q); di = DX.index
    for t in q.index:
        ix = key.get((book, tf, tk, t))
        if ix is None: continue
        k = di.searchsorted(t.normalize(), 'left') - 1
        OUT[ix] = {**E.loc[t].to_dict(), **(DX.iloc[k].to_dict() if k >= 0 else {})}
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    if tk not in D6: continue
    x = pd.read_parquet(f); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = x.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b = b[b.volume > 0]; DX = dextra(dnorm(D6[tk]))
    for tf in ('15m', '1h'): add('lc', tf, tk, EM.resample(b, tf, 'pre'), DX)
H = pickle.load(open('/home/claude/data833/h1.pkl', 'rb')); ALL = {**D7, **FR}
for tk, b in H.items():
    if b is None or len(b) < 200 or tk not in ALL: continue
    b = b.copy(); b.index = pd.to_datetime(b.index); b.index = b.index.tz_localize(None) if b.index.tz is not None else b.index; DX = dextra(dnorm(ALL[tk]))
    for tf in ('1h', '4h'): add('sc', tf, tk, EM.resample(b, tf, 'rth'), DX)
X = pd.DataFrame.from_dict(OUT, orient='index'); X.to_pickle('/home/claude/data833/feats839.pkl'); print(X.shape, 'of', len(B), 'bull flips'); print(X.describe().T[['mean', '50%']].round(3))
