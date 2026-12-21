"""808 library: data, indicators, the seven strategies' signal generators, books, stats. Rules as declared in IDEOLOGY.md (808)."""
import sys, glob, pickle, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
from vector_pine import run_state_machine

# ------------------------------------------------------------------ data
def load_lc():
    L = pickle.load(open('/home/claude/data808/lc_daily.pkl', 'rb'))
    return {t: v.dropna(subset=['close']) for t, v in L.items() if len(v) > 300}
def load_sc():
    D = pd.read_pickle('/home/claude/data772/daily.pkl'); out = {}
    for tk, q in D.items():
        if q is None or len(q) < 300: continue
        q = q[~q.index.duplicated()].dropna(subset=['close']); q = q[q.close > 0]
        sp = q['stock splits'].fillna(0).values; fac = np.ones(len(q)); f = 1.0
        for k in range(len(q) - 1, -1, -1):
            fac[k] = f
            if sp[k] > 0: f *= sp[k]
        a = pd.DataFrame({'open': q.open * fac, 'high': q.high * fac, 'low': q.low * fac, 'close': q.close * fac, 'volume': q.volume / fac,
                          'dv': q.close * q.volume}, index=q.index)
        out[tk] = a
    return out
def load_px805():
    return pickle.load(open('/home/claude/data805/px805.pkl', 'rb'))
def load_members():
    M = pd.read_csv('/home/claude/data805/src/sp500/S&P 500 Historical Components & Changes (Updated).csv'); M['date'] = pd.to_datetime(M.date)
    M = M.sort_values('date'); return M.date.values, [set(x.split(',')) for x in M.tickers]
def bars4h(tk):
    f = sorted(glob.glob(f'/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/{tk}_15m_*.parquet'))
    if not f: return None
    q = pd.read_parquet(f[-1]); q['datetime'] = pd.to_datetime(q['datetime'], utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)   # Dec 20 (815): cache is UTC
    q = q.drop_duplicates('datetime').set_index('datetime').sort_index(); q = q[q.volume > 0]
    q = q[(q.index.time >= pd.Timestamp('09:30').time()) & (q.index.time < pd.Timestamp('16:00').time())]
    key = q.index.normalize() + pd.to_timedelta(np.where(q.index.time < pd.Timestamp('13:30').time(), 13.5, 16.0), unit='h')
    g = q.groupby(key).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), volume=('volume', 'sum'))
    return g[g.volume > 0]

# ------------------------------------------------------------------ indicators
def atr(h, l, c, n):
    pc = np.r_[c[0], c[:-1]]; tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)]); out = np.full(len(c), np.nan)
    if len(c) < n: return out
    out[n - 1] = tr[:n].mean()
    for i in range(n, len(c)): out[i] = (out[i - 1] * (n - 1) + tr[i]) / n
    return out
def adx(h, l, c, n=14):
    up = np.r_[0, h[1:] - h[:-1]]; dn = np.r_[0, l[:-1] - l[1:]]
    pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    pc = np.r_[c[0], c[:-1]]; tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])
    def ws(x):
        o = np.full(len(x), np.nan); s = np.nan
        for i in range(len(x)):
            if i == n: s = x[1:n + 1].sum()
            elif i > n: s = s - s / n + x[i]
            o[i] = s
        return o
    a, p, m = ws(tr), ws(pdm), ws(mdm); pdi = 100 * p / a; mdi = 100 * m / a
    dx = 100 * np.abs(pdi - mdi) / (pdi + mdi); ad = np.full(len(c), np.nan); s = np.nan
    for i in range(len(c)):
        if i == 2 * n: s = np.nanmean(dx[n + 1:2 * n + 1])
        elif i > 2 * n: s = (s * (n - 1) + dx[i]) / n
        ad[i] = s
    return ad, pdi, mdi

def gann_swings(h, l):
    """2-day swing chart. Returns per bar: last recorded swing top (value, bar), last recorded swing bottom (value, bar), known at that bar."""
    n = len(h); top = np.full(n, np.nan); bot = np.full(n, np.nan); botb = np.full(n, -1); d = 1; hh = ll = 0
    ext_h, ext_l, ext_lb = h[0], l[0], 0; lt, lb, lbb = np.nan, np.nan, -1
    for i in range(1, n):
        inside = h[i] <= h[i - 1] and l[i] >= l[i - 1]
        if not inside:
            hh = hh + 1 if h[i] > h[i - 1] else 0; ll = ll + 1 if l[i] < l[i - 1] else 0
        if d == 1:
            if h[i] > ext_h: ext_h = h[i]
            if ll >= 2: lt = ext_h; d = -1; ext_l, ext_lb = l[i], i; hh = 0
        else:
            if l[i] < ext_l: ext_l, ext_lb = l[i], i
            if hh >= 2: lb, lbb = ext_l, ext_lb; d = 1; ext_h = h[i]; ll = 0
        top[i], bot[i], botb[i] = lt, lb, lbb
    return top, bot, botb

# ------------------------------------------------------------------ strategies -> trades (entry bar, exit bar, entry px, exit px, rank)
def s_gann_swing(q, open_end=False):
    h, l, c = q.high.values, q.low.values, q.close.values; top, bot, _ = gann_swings(h, l); a = atr(h, l, c, 14)
    tr = []; up = False; e = None
    for i in range(2, len(c)):
        if not up and np.isfinite(top[i - 1]) and c[i] > top[i - 1]:
            up = True; e = i; rk = (c[i] - top[i - 1]) / a[i] if a[i] > 0 else 0
        elif up and np.isfinite(bot[i - 1]) and c[i] < bot[i - 1]:
            tr.append((e, i, rk)); up = False
    if open_end and up: tr.append((e, len(c), rk))
    return tr
def s_gann_angle(q, open_end=False):
    h, l, c = q.high.values, q.low.values, q.close.values; _, bot, botb = gann_swings(h, l); a = atr(h, l, c, 14)
    tr = []; inpos = False; used = -1; e = None
    for i in range(2, len(c)):
        b = int(botb[i - 1])
        if not inpos:
            if b < 0 or b == used or not np.isfinite(a[b]): continue
            n = i - b; lo = bot[i - 1]; u = a[b]
            if n > 0 and c[i] > lo + .5 * u * n: inpos = True; e = i; anchor = (b, lo, u); used = b; rk = (c[i] - lo) / (u * n)
        else:
            b0, lo, u = anchor; n = i - b0
            if c[i] < lo + .25 * u * n or c[i] < lo: tr.append((e, i, rk)); inpos = False
    if open_end and inpos: tr.append((e, len(c), rk))
    return tr
def s_turtle(q, ent=55, ex=20, open_end=False):
    h, l, c = q.high.values, q.low.values, q.close.values; N = atr(h, l, c, 20); tr = []; inpos = False
    for i in range(ent, len(c)):
        if not inpos:
            hi = h[i - ent:i].max()
            if c[i] > hi and np.isfinite(N[i]) and N[i] > 0: inpos = True; e = i; stop = c[i] - 2 * N[i]; rk = (c[i] - hi) / N[i]
        else:
            if c[i] < l[i - ex:i].min() or c[i] < stop: tr.append((e, i, rk)); inpos = False
    if open_end and inpos: tr.append((e, len(c), rk))
    return tr
def s_adx(q, open_end=False):
    ad, p, m = adx(q.high.values, q.low.values, q.close.values); tr = []; inpos = False
    ok = (ad >= 25) & (p > m)
    for i in range(1, len(ok)):
        if not inpos and ok[i] and not ok[i - 1]: inpos = True; e = i; rk = ad[i]
        elif inpos and p[i] < m[i]: tr.append((e, i, rk)); inpos = False
    if open_end and inpos: tr.append((e, len(ok), rk))
    return tr
def s_fake4h(g, vector=False, open_end=False):
    h, l, c = g.high.values, g.low.values, g.close.values; tr = []; inpos = False
    if vector:
        reg, lev, _, _ = run_state_machine(g.assign(datetime=g.index)[['open', 'high', 'low', 'close', 'volume', 'datetime']])
        for i in range(1, len(c)):
            if not inpos and reg[i] == 1 and reg[i - 1] == 1 and np.isfinite(lev[i - 1]) and l[i] < lev[i - 1] <= c[i]: inpos = True; e = i; rk = (c[i] - l[i]) / max(c[i], 1e-9)
            elif inpos and reg[i] != 1: tr.append((e, i, rk)); inpos = False
        return tr
    for i in range(20, len(c)):
        if not inpos:
            lo = l[i - 20:i].min()
            if l[i] < lo and c[i] > lo: inpos = True; e = i; stop = l[i]; top = h[i - 20:i].max(); rk = (c[i] - l[i]) / max(c[i], 1e-9)
        else:
            if c[i] < stop or c[i] > top: tr.append((e, i, rk)); inpos = False
    if open_end and inpos: tr.append((e, len(c), rk))
    return tr

# ------------------------------------------------------------------ books
def slot_book(trades, cal, CLm, N, cost, elig=None):
    """trades: (col j, entry day p0, entry px, exit day p1, exit px, rank). Equal slots of 1/N, daily mark-to-market on CLm (cal x names),
    entry and exit at the given prices (signal closes), round-trip cost charged at exit."""
    byp = {}
    for t in trades: byp.setdefault(t[1], []).append(t)
    r = np.zeros(len(cal)); held = {}; n = 0
    for p in range(len(cal)):
        for j in list(held):
            p1, px1, last = held[j]
            if p == p1: r[p] += (px1 / last - 1) / N - cost / N; del held[j]; continue
            c1 = CLm[p, j]
            if np.isfinite(c1) and c1 > 0: r[p] += (c1 / last - 1) / N; held[j] = (p1, px1, c1)
        if p in byp:
            for t in sorted(byp[p], key=lambda z: -z[5]):
                if len(held) >= N: break
                j = t[0]
                if j in held or (elig is not None and not elig[p, j]) or not t[2] > 0 or t[3] < p: continue
                n += 1
                if t[3] == p: r[p] += (t[4] / t[2] - 1) / N - cost / N; continue
                c1 = CLm[p, j]; last = c1 if np.isfinite(c1) and c1 > 0 else t[2]
                r[p] += (last / t[2] - 1) / N; held[j] = (t[3], t[4], last)
    return pd.Series(r, index=cal), n
def timing(pos, ret, cost):
    """pos: 0/1 series decided at close t (held over t+1). ret: daily returns."""
    p = pos.reindex(ret.index).fillna(0).astype(float); chg = p.diff().abs().fillna(p.iloc[0])
    return p.shift(1).fillna(0) * ret - chg * cost / 2
def stats(s):
    s = s.dropna()
    if len(s) < 20 or s.std() == 0: return dict(sh=np.nan, cagr=np.nan, dd=np.nan)
    e = (1 + s).cumprod(); yr = (s.index[-1] - s.index[0]).days / 365.25
    return dict(sh=s.mean() / s.std() * 252 ** .5, cagr=e.iloc[-1] ** (1 / yr) - 1 if e.iloc[-1] > 0 else -1, dd=(e / e.cummax() - 1).min())

def state(q, fn, **kw):
    """1.0 on bars where the strategy holds a long (entered at that bar's close or earlier, not yet exited), else 0.0."""
    z = np.zeros(len(q))
    for e, x, _ in fn(q, open_end=True, **kw): z[e:x] = 1.0
    return pd.Series(z, index=q.index)
