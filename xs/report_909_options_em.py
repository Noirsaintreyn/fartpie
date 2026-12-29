"""909 (declared in IDEOLOGY before results): buy calls on top expected-move 15m vector flips, priced from the theta chains. Run from the repo root: python3 -I xs/report_909_options_em.py"""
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
X = X[X.tk.isin(NAMES) & X.f.notna()].copy(); X['te'] = X.t + pd.Timedelta('15min'); X['tx'] = X.exit + pd.Timedelta('15min')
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
VARS = {'W-ATM': (5, 1.00), 'W-OTM': (5, 1.03), 'M-ATM': (25, 1.00)} if os.getenv('VARSEL') != 'D' else {'D-ATM': (1, 1.00)}
rows = []
for tk in NAMES:
    G = X[X.tk == tk]
    if not len(G): continue
    C, SPOT = chain(tk); B = bars(tk); days = sorted(set(C.d)); dset = pd.DatetimeIndex(days)
    rth = B[(B.index.hour * 60 + B.index.minute >= 570) & (B.index.hour * 60 + B.index.minute < 960)]; dclose = rth.groupby(rth.index.normalize()).close.last()
    first = rth.groupby(rth.index.normalize()).close.first()                         # close of the 09:30 bar (09:45 price)
    CI = C.set_index(['exp', 'strike', 'd']).sort_index(); byday = {d: g for d, g in C.groupby('d')}
    def prevday(d):
        i = dset.searchsorted(d) - 1; return dset[i] if i >= 0 else None
    for r in G.itertuples():
        e = r.te.normalize(); p = prevday(e)
        if p is None or p not in SPOT.index or p not in dclose.index: continue
        S0 = SPOT[p] * r.px / dclose[p]                                                  # unadjusted entry price
        mx = r.tx.hour * 60 + r.tx.minute; xday = r.tx.normalize()
        if 585 <= mx <= 960: S1a, tx = r.px * (1 + r.pnl), r.tx
        else:
            nd = xday if mx < 585 else xday + pd.Timedelta('1D')
            nxt = first.index[first.index >= nd]
            if not len(nxt): continue
            S1a, tx = first[nxt[0]], nxt[0] + pd.Timedelta('9h45min')
        S1 = S0 * S1a / r.px; xd = tx.normalize()
        L = byday.get(p)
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
            def iv_on(d, S_ref):
                z, dd = quote(d)
                if z is None: return np.nan, np.nan
                T = max(((E + pd.Timedelta('16h')) - (dd + pd.Timedelta('16h'))).total_seconds() / 3.1536e7, 1e-4)
                Sd = SPOT.get(dd, np.nan)
                return ivc(np.array([Sd]), np.array([K]), np.array([T]), np.array([z.mid]))[0], (z.ask - z.bid) / (2 * z.mid)
            iv_p, sp_p = iv_on(p, None); iv_e, _ = iv_on(e, None)
            if not np.isfinite(iv_p): continue
            expired = xd > E
            if expired:
                Sexp = SPOT.get(E, np.nan)
                if not np.isfinite(Sexp) and E in dclose.index: Sexp = S0 * dclose[E] / dclose[p] * dclose[p] / dclose[p]
                xv_n = xv_c = max((Sexp if np.isfinite(Sexp) else S1) - K, 0.0); sp_x = 0.0; xtime = E
            else:
                iv_x, sp_x = iv_on(xd, None); iv_xp, _ = iv_on(prevday(xd) if prevday(xd) is not None else xd, None)
                if not np.isfinite(iv_x): iv_x = iv_p
                if not np.isfinite(iv_xp): iv_xp = iv_x
                Tx = max(((E + pd.Timedelta('16h')) - tx).total_seconds() / 3.1536e7, 1e-5)
                xv_n = bs(S1, K, Tx, iv_x); xv_c = bs(S1, K, Tx, min(iv_x, iv_xp)); sp_x = sp_x if np.isfinite(sp_x) else sp_p
            T0 = max(((E + pd.Timedelta('16h')) - r.te).total_seconds() / 3.1536e7, 1e-5)
            ev_n = bs(S0, K, T0, iv_p); ev_c = bs(S0, K, T0, np.nanmax([iv_p, iv_e]))
            com = 0.65 / 100
            en_n = ev_n * (1 + sp_p) + com; en_c = ev_c * (1 + sp_p) + com
            ex_n = max(xv_n * (1 - sp_x) - com, 0.0); ex_c = max(xv_c * (1 - sp_x) - com, 0.0)
            rows.append(dict(tk=tk, te=r.te, tx=tx, var=vn, f=r.f, q=r.q, TOP=r.TOP, TOP10=r.TOP10, stock_ret=r.pnl, run=r.run, S0=S0, K=K, exp=E, dte=(E - e).days, iv=iv_p,
                             spread=sp_p, prem=en_c, ret_n=ex_n / en_n - 1, ret_c=ex_c / en_c - 1, expired=expired))
    print(tk, 'done', len(rows), flush=True)
O = pd.DataFrame(rows); O.to_pickle(OUT + ('opt909.pkl' if os.getenv('VARSEL') != 'D' else 'opt909_D.pkl')); print('saved', len(O))
