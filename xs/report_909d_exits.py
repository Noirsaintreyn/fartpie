"""909d (declared in IDEOLOGY before results): exits without the vector. Built from 909 in IDEOLOGY before results): buy calls on top expected-move 15m vector flips, priced from the theta chains. Run from the repo root: python3 -I xs/report_909_options_em.py"""
import glob, os, sys, numpy as np, pandas as pd, warnings
from scipy.special import ndtr
warnings.filterwarnings('ignore')
TH = '/home/claude/data906/theta/theta/'; LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; OUT = '/home/claude/data909/'; R = 0.04
X, P = pd.read_pickle('/home/claude/data833/r839_lc_15m.pkl'); X = X.copy(); X['f'] = P['R12']
X['m'] = X.t.dt.to_period('M')
cut80, cut90 = {}, {}
for m in sorted(X.m.unique()):
    w = X[(X.m < m) & (X.m >= m - 12)].f.dropna()
    if len(w) >= 300: cut80[m], cut90[m] = w.quantile(.8), w.quantile(.9)
X['c80'] = X.m.map(cut80); X['c90'] = X.m.map(cut90); X['TOP'] = X.f >= X.c80; X['TOP10'] = X.f >= X.c90
X['q'] = np.nan
for m, g in X.groupby('m'):                                   # forecast fifth vs the trailing window
    w = X[(X.m < m) & (X.m >= m - 12)].f.dropna()
    if len(w) >= 300: X.loc[g.index, 'q'] = np.searchsorted(w.quantile([.2, .4, .6, .8]).values, g.f.values) + 1
NAMES = sorted(set(os.listdir(TH)) & set(X.tk))
X = X[X.tk.isin(NAMES) & X.f.notna() & X.TOP].copy(); X['te'] = X.t + pd.Timedelta('15min'); X['tx'] = X.exit + pd.Timedelta('15min')
mm = X.te.dt.hour * 60 + X.te.dt.minute; X = X[(mm >= 585) & (mm <= 945) & (X.te >= '2018-03-01')]
print('names', len(NAMES), NAMES, '| RTH flips with a forecast', len(X), '| TOP', int(X.TOP.sum()), '| TOP10', int(X.TOP10.sum()), flush=True)
def bs(S, K, T, s):
    T = np.maximum(T, 1e-6); d1 = (np.log(S / K) + (R + .5 * s * s) * T) / (s * np.sqrt(T)); d2 = d1 - s * np.sqrt(T)
    return S * ndtr(d1) - K * np.exp(-R * T) * ndtr(d2)
def ivc(S, K, T, px):
    lo = np.full(len(S), 1e-3); hi = np.full(len(S), 6.0)
    for _ in range(50):
        mid = (lo + hi) / 2; v = bs(S, K, T, mid); up = v < px; lo = np.where(up, mid, lo); hi = np.where(up, hi, mid)
    s = (lo + hi) / 2; return np.where((s > 2e-3) & (s < 5.9), s, np.nan)
def chain(tk):
    C, SP = [], []
    for f in sorted(glob.glob(f'{TH}{tk}/{tk}_*.parquet')):
        x = pd.read_parquet(f, columns=['expiration', 'strike', 'right', 'kind', 'created', 'bid', 'ask'])
        x = x[x.kind == 'eod']; x['d'] = pd.to_datetime(x.created.astype(str).str[:10], errors='coerce'); x['exp'] = pd.to_datetime(x.expiration.astype(str), errors='coerce')
        x = x.dropna(subset=['d', 'exp']); x['dte'] = (x.exp - x.d).dt.days; x = x[(x.dte >= 0) & (x.dte <= 75) & (x.bid > 0) & (x.ask > 0)]
        x['mid'] = (x.bid + x.ask) / 2; x['call'] = x.right.astype(str).str.upper().str[0] == 'C'
        c = x[x.call][['d', 'exp', 'strike', 'mid', 'bid', 'ask', 'dte']]; p = x[~x.call][['d', 'exp', 'strike', 'mid']].rename(columns={'mid': 'pm'})
        cp = c.merge(p, on=['d', 'exp', 'strike']); cp = cp[(cp.dte >= 2) & (cp.dte <= 45)]; cp['gap'] = (cp.mid - cp.pm).abs()
        b = cp.sort_values('gap').groupby(['d', 'exp']).head(1); b['S'] = b.strike + b.mid - b.pm; SP.append(b.groupby('d').S.median()); C.append(c)
    return pd.concat(C).drop_duplicates(['d', 'exp', 'strike']), pd.concat(SP).groupby(level=0).median()
def bars(tk):
    f = sorted(glob.glob(f'{LSE}{tk}_15m_*.parquet'))[-1]; b = pd.read_parquet(f); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    return b.drop_duplicates('t').set_index('t').sort_index()

VARS = {'D-ATM': (1, 1.00), 'W-ATM': (5, 1.00), 'M-ATM': (25, 1.00)}
EXITS = ['VT0.5', 'VT1.0', 'VT1.5', 'VWAP', 'HAWKES', 'VT1.0+VWAP']
def lam(ev, tau=8):
    o = np.zeros(len(ev)); a = np.exp(-1 / tau); s_ = 0.
    for i in range(len(ev)): s_ = s_ * a + ev[i]; o[i] = s_
    return o
def exits_for(H, a, px, atr):
    """H: RTH 15m bars (arrays). a: flip bar index. -> {exit: (time of exit, stock price)}"""
    O_, Hh, Ll, Cc, VW, LA, T = H['open'], H['high'], H['low'], H['close'], H['vwap'], H['lam'], H['tend']
    res = {}; n = len(Cc)
    for nm, k in (('VT0.5', .5), ('VT1.0', 1.0), ('VT1.5', 1.5)):
        tp, sl = px + k * atr, px - .5 * atr
        for j in range(a + 1, n):
            if O_[j] <= sl: res[nm] = (T[j], O_[j]); break
            if O_[j] >= tp: res[nm] = (T[j], O_[j]); break
            if Ll[j] <= sl: res[nm] = (T[j], sl); break
            if Hh[j] >= tp: res[nm] = (T[j], tp); break
    for j in range(a + 1, n):
        if Cc[j] < VW[j]: res['VWAP'] = (T[j], Cc[j]); break
    pk = LA[a]; sl = px - .5 * atr
    for j in range(a + 1, n):
        if O_[j] <= sl: res['HAWKES'] = (T[j], O_[j]); break
        if Ll[j] <= sl: res['HAWKES'] = (T[j], sl); break
        pk = max(pk, LA[j])
        if pk >= 1 and LA[j] <= .25 * pk: res['HAWKES'] = (T[j], Cc[j]); break
    tp = px + atr
    for j in range(a + 1, n):
        if O_[j] >= tp: res['VT1.0+VWAP'] = (T[j], O_[j]); break
        if Hh[j] >= tp: res['VT1.0+VWAP'] = (T[j], tp); break
        if Cc[j] < VW[j]: res['VT1.0+VWAP'] = (T[j], Cc[j]); break
    return res
rows = []
for tk in NAMES:
    G = X[X.tk == tk]
    if not len(G): continue
    C, SPOT = chain(tk); B = bars(tk); dset = pd.DatetimeIndex(sorted(set(C.d)))
    mm_ = B.index.hour * 60 + B.index.minute; rb = B[(mm_ >= 570) & (mm_ < 960)].copy()
    dd_ = rb.index.normalize(); tpv = (rb.high + rb.low + rb.close) / 3 * rb.volume
    rb['vwap'] = tpv.groupby(dd_).cumsum() / rb.volume.groupby(dd_).cumsum().replace(0, np.nan)
    r_ = rb.close.pct_change(); sg = r_.rolling(96).std().shift(1); vm = rb.volume.rolling(96).mean().shift(1); rb['lam'] = lam(((r_ >= sg) & (rb.volume >= vm)).astype(float).values)
    daily = rb.groupby(dd_).agg(high=('high', 'max'), low=('low', 'min'), close=('close', 'last')); pc_ = daily.close.shift(1)
    tr = pd.concat([daily.high - daily.low, (daily.high - pc_).abs(), (daily.low - pc_).abs()], axis=1).max(axis=1); atrd = tr.ewm(alpha=1 / 14, adjust=False).mean().shift(1)
    dclose = daily.close
    H = dict(open=rb.open.values, high=rb.high.values, low=rb.low.values, close=rb.close.values, vwap=rb.vwap.values, lam=rb.lam.values, tend=(rb.index + pd.Timedelta('15min')))
    tidx = rb.index; CI = C.set_index(['exp', 'strike', 'd']).sort_index(); byday = {d: g for d, g in C.groupby('d')}
    def prevday(d):
        i = dset.searchsorted(d) - 1; return dset[i] if i >= 0 else None
    for r in G.itertuples():
        e = r.te.normalize(); p = prevday(e)
        if p is None or p not in SPOT.index or p not in dclose.index: continue
        a = tidx.searchsorted(r.t)
        if a >= len(tidx) or tidx[a] != r.t: continue
        atr = atrd.get(e, np.nan)
        if not np.isfinite(atr): continue
        S0 = SPOT[p] * r.px / dclose[p]; EX = exits_for(H, a, r.px, atr); L = byday.get(p)
        for vn, (mind, mny) in VARS.items():
            ex = sorted(L.exp[(L.exp - e).dt.days >= mind].unique())
            if not ex: continue
            E = ex[0]; ks = np.sort(L[(L.exp == E)].strike.unique()); ks = ks[ks >= S0 * mny]
            if not len(ks): continue
            K = ks[0]
            try: q = CI.loc[(E, K)]
            except KeyError: continue
            def quote(d):
                qq = q[q.index <= d]
                return (qq.iloc[-1], qq.index[-1]) if len(qq) else (None, None)
            def iv_on(d):
                z, dd = quote(d)
                if z is None: return np.nan, np.nan
                T = max(((E + pd.Timedelta('16h')) - (dd + pd.Timedelta('16h'))).total_seconds() / 3.1536e7, 1e-4)
                return ivc(np.array([SPOT.get(dd, np.nan)]), np.array([K]), np.array([T]), np.array([z.mid]))[0], (z.ask - z.bid) / (2 * z.mid)
            iv_p, sp_p = iv_on(p); iv_e, _ = iv_on(e)
            if not np.isfinite(iv_p): continue
            T0 = max(((E + pd.Timedelta('16h')) - r.te).total_seconds() / 3.1536e7, 1e-5); com = .0065
            en_n = bs(S0, K, T0, iv_p) * (1 + sp_p) + com; en_c = bs(S0, K, T0, np.nanmax([iv_p, iv_e])) * (1 + sp_p) + com
            eclose = E + pd.Timedelta('16h')
            for xn in EXITS:
                tx, sx = EX.get(xn, (None, None))
                if tx is None or tx > eclose:                                   # still open at expiry: settle at intrinsic on the expiry close
                    if E not in dclose.index: continue
                    tx, sx, settle = eclose, dclose[E], True
                else: settle = False
                S1 = S0 * sx / r.px; xd = tx.normalize()
                if settle: xv_n = xv_c = max(S1 - K, 0.0); spx = 0.0
                else:
                    iv_x, spx = iv_on(xd); pdx = prevday(xd); iv_xp, _ = iv_on(pdx) if pdx is not None else (iv_x, None)
                    if not np.isfinite(iv_x): iv_x = iv_p
                    if not np.isfinite(iv_xp): iv_xp = iv_x
                    if not np.isfinite(spx): spx = sp_p
                    Tx = max((eclose - tx).total_seconds() / 3.1536e7, 1e-5); xv_n = bs(S1, K, Tx, iv_x); xv_c = bs(S1, K, Tx, min(iv_x, iv_xp))
                ex_n = max(xv_n * (1 - spx) - com, 0.0); ex_c = max(xv_c * (1 - spx) - com, 0.0)
                rows.append(dict(tk=tk, te=r.te, tx=tx, var=vn, exit=xn, settled=settle, dte=(E - e).days, stock_ret=sx / r.px - 1, ret_n=ex_n / en_n - 1, ret_c=ex_c / en_c - 1, hold_h=(tx - r.te).total_seconds() / 3600))
    print(tk, 'done', len(rows), flush=True)
O = pd.DataFrame(rows); O.to_pickle(OUT + 'opt909d.pkl'); print('saved', len(O))
