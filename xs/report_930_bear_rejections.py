"""930 (declared in IDEOLOGY before results): bear-side vector rejections on indexes (1985+) and 55 stocks (2018+), reads, eras, 2022 list, now. Run from repo root."""
import sys, glob, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
R924, LSE = '/home/claude/data924/raw', '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
def yj(name):
    r = json.load(open(f'{R924}/{name}_1d.json'))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t).dropna(subset=['close']); d['volume'] = d.volume.fillna(0); return d[~d.index.duplicated(keep='last')]
def shan(x, nb=10):
    x = x[np.isfinite(x)]; lo, hi = x.min(), x.max()
    if hi <= lo: return np.nan
    c = np.bincount(np.minimum(((x - lo) / (hi - lo) * nb).astype(int), nb - 1), minlength=nb) / len(x); c = c[c > 0]; return -(c * np.log(c)).sum() / np.log(nb)
VIX = yj('VIX').close; SPX = yj('GSPC'); VIXP = VIX.rolling(252, min_periods=200).apply(lambda w: (w <= w[-1]).mean(), raw=True)
RV = np.log(SPX.close).diff().rolling(20).std() * np.sqrt(252) * 100; VRP = (VIX - RV)
SK = pd.read_pickle('/home/claude/data867/skew872.pkl')
def ent_series(D): return np.log(D.close).diff().rolling(40).apply(lambda w: shan(w), raw=True)
def events(tk, tf, X, D, htf_rg, ivr=None):
    rg, lv, at, fl = run_state_machine(X); rg = np.asarray(rg); lv = np.asarray(lv, float); at = np.asarray(at, float)
    o, h, l, c = (X[k].values for k in ('open', 'high', 'low', 'close')); n = len(X); idx = X.index
    nxt_bull = np.full(n, -1); last = -1
    for j in range(n - 1, -1, -1):
        if j + 1 < n and rg[j + 1] == 1 and rg[j] == -1: last = j + 1
        nxt_bull[j] = last
    bear_start = np.full(n, -1); s0 = -1
    for j in range(n):
        if rg[j] == -1 and (j == 0 or rg[j - 1] != -1): s0 = j
        bear_start[j] = s0 if rg[j] == -1 else -1
    ent = ent_series(D); seen = set(); out = []
    for i in range(13, n):
        if not (rg[i - 1] == -1 and rg[i] == -1 and np.isfinite(lv[i - 1]) and np.isfinite(at[i - 1]) and at[i - 1] > 0): continue
        if not (h[i] >= lv[i - 1] - .25 * at[i - 1] and c[i] < lv[i - 1]): continue
        j = nxt_bull[i]; ep = c[i]; d = idx[i].normalize()
        if j < 0: ret = np.nan; peak = (ep - l[i + 1:].min()) / ep if i + 1 < n else np.nan; open_ = True
        else: ret = (ep - c[j]) / ep; peak = (ep - l[i + 1:j + 1].min()) / ep if j > i else 0.0; open_ = False
        ph = bear_start[i]; first = ph not in seen; seen.add(ph)
        dp = D.index[D.index <= d]; dprev = dp[-1] if len(dp) else d
        r = dict(tk=tk, tf=tf, t=idx[i], yr=idx[i].year, ret=ret, peak=peak, win=float(ret > 0) if not open_ else np.nan, open=open_, bars=(j - i) if j >= 0 else np.nan,
                 FIRST=first, YOUNG=(i - ph) <= 15, PUSHIN=(h[i] - l[i - 12:i].min()) / at[i - 1] >= 4, CLV=((c[i] - l[i]) / (h[i] - l[i]) <= .3) if h[i] > l[i] else False,
                 level=lv[i - 1], close=c[i], high=h[i])
        hr = htf_rg.asof(d) if htf_rg is not None else np.nan; r['HTF'] = bool(hr == -1) if np.isfinite(hr) else np.nan
        e = ent.asof(dprev); r['LOWENT'] = bool(e <= .807) if np.isfinite(e) else np.nan
        vp = VIXP.asof(dprev); r['VIXLOW'] = bool(vp <= .30) if np.isfinite(vp) else np.nan; r['VIXHIGH'] = bool(vp >= .70) if np.isfinite(vp) else np.nan
        vr = VRP.asof(dprev); r['VRPNEG'] = bool(vr <= 0) if np.isfinite(vr) else np.nan
        if ivr is not None:
            v = ivr[ivr.index <= dprev]; r['IVRICH'] = bool(v.iloc[-1] >= .67) if len(v) and (dprev - v.index[-1]).days <= 5 and np.isfinite(v.iloc[-1]) else np.nan
        out.append(r)
    return out, (rg, lv, at)
def weekly(D): return D.resample('W-FRI').agg(AGG).dropna(subset=['close'])
def reg_series(X): rg, lv, at, fl = run_state_machine(X); return pd.Series(np.asarray(rg, float), index=X.index)
rows = []; NOW = {}
for name, tk in (('NDX', 'NDX'), ('GSPC', 'SPX')):
    D = yj(name); W = weekly(D); wk = reg_series(W)  # weekly regime as of each Friday close, carried to the next week's days
    ev, st = events(tk, 'D', D, D, wk.reindex(D.index, method='ffill')); rows += ev; NOW[(tk, 'D')] = (D, st)
    ev, st = events(tk, 'W', W, D, None); rows += ev; NOW[(tk, 'W')] = (W, st)
IDX = pd.DataFrame(rows)
srows = []
for f in sorted(glob.glob(LSE + '*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_15m')[0]
    if tk == 'SPY': continue
    b = pd.read_parquet(f); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None); b = b.drop_duplicates('t').set_index('t').sort_index()
    m = b.index.hour * 60 + b.index.minute; b = b[(m >= 570) & (m < 960)][['open', 'high', 'low', 'close', 'volume']]; mm = b.index.hour * 60 + b.index.minute
    D = b.groupby(b.index.normalize()).agg(AGG); H4 = b.groupby(b.index.normalize() + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')).agg(AGG)
    sk = SK[SK.tk == tk].set_index('day').sort_index(); sk.index = pd.to_datetime(sk.index)
    ivr = sk.ATM.rolling(252, min_periods=120).apply(lambda w: (w <= w[-1]).mean(), raw=True) if len(sk) else None
    W = weekly(D); wk = reg_series(W); dr = reg_series(D).shift(1)
    ev, _ = events(tk, 'D', D, D, wk.reindex(D.index, method='ffill'), ivr); srows += ev
    ev, _ = events(tk, '4h', H4, D, dr, ivr); srows += ev
STK = pd.DataFrame(srows)
IDX.to_pickle('/home/claude/data928/idx930.pkl'); STK.to_pickle('/home/claude/data928/stk930.pkl')
READS = ['FIRST', 'YOUNG', 'PUSHIN', 'CLV', 'HTF', 'LOWENT', 'VIXLOW', 'VIXHIGH', 'VRPNEG', 'IVRICH']
def s(g): return f"n {len(g):4d} win {g.win.mean():5.1%} peak {g.peak.median():6.2%} ret {g.ret.mean():+6.2%}" if len(g) else 'n 0'
pd.set_option('display.width', 250)
def block(E, label, halves):
    E = E[~E.open].copy(); print(f'\n===== {label}: n {len(E)} closed events =====')
    for h_, m in halves.items(): print(f'  BASE {h_:18s} {s(E[m(E)])}')
    for e_, (a, b_) in {'1985-99': (1985, 1999), '2000-02': (2000, 2002), '2003-07': (2003, 2007), '2008-09': (2008, 2009), '2010-17': (2010, 2017), '2018-19': (2018, 2019), '2020-21': (2020, 2021), '2022': (2022, 2022), '2023-24': (2023, 2024), '2025-26': (2025, 2026)}.items():
        g = E[E.yr.between(a, b_)]
        if len(g): print(f'    era {e_:8s} {s(g)}')
    for rd in READS:
        if rd not in E or E[rd].isna().all(): continue
        ok = True; parts = []
        for h_, m in halves.items():
            g = E[m(E) & E[rd].notna()]; a_ = g[g[rd].astype(bool)]; b_ = g[~g[rd].astype(bool)]
            if len(a_) < 20 or len(b_) < 5: ok = False; parts.append(f'{h_}: n {len(a_)} too few'); continue
            dw = a_.win.mean() - b_.win.mean(); ok &= dw >= .05 and a_.ret.mean() >= b_.ret.mean()
            parts.append(f'{h_}: win {a_.win.mean():.1%} vs {b_.win.mean():.1%} ({dw:+.1%}), peak {a_.peak.median():.2%} vs {b_.peak.median():.2%}, ret {a_.ret.mean():+.2%} vs {b_.ret.mean():+.2%} (n {len(a_)})')
        print(f"  {rd:8s} {'PASS' if ok else 'fail'} | " + ' | '.join(parts))
IH = {'1985-2005': lambda E: E.yr <= 2005, '2006-2026': lambda E: E.yr >= 2006}
SH = {'train 19-21': lambda E: E.yr.between(2019, 2021), 'test 18+22+': lambda E: ~E.yr.between(2019, 2021)}
block(IDX[IDX.tf == 'D'], 'INDEX DAILY (NDX + S&P 500)', IH); block(IDX[IDX.tf == 'W'], 'INDEX WEEKLY (NDX + S&P 500)', IH)
block(STK[STK.tf == 'D'], 'STOCKS DAILY (55 names)', SH); block(STK[STK.tf == '4h'], 'STOCKS 4h (55 names)', SH)
print('\n===== every NDX daily and weekly bear rejection in 2022 (and 2000-02 / 2008 counts) =====')
g = IDX[(IDX.tk == 'NDX') & (IDX.yr == 2022)]
for _, r in g.iterrows():
    print(f"  {r.tf} {r.t.date()} close {r.close:9.2f} level {r.level:9.2f} | short ret {r.ret:+.1%} peak {r.peak:.1%} bars {r.bars:.0f} | " + ' '.join(k for k in READS if r.get(k) is True or r.get(k) == 1.0))
for tf in ('D', 'W'):
    print(f'  NDX {tf} events: 2000-02 {s(IDX[(IDX.tk == "NDX") & (IDX.tf == tf) & IDX.yr.between(2000, 2002) & ~IDX.open])} | 2008-09 {s(IDX[(IDX.tk == "NDX") & (IDX.tf == tf) & IDX.yr.between(2008, 2009) & ~IDX.open])}')
print('\n===== NOW =====')
for (tk, tf), (X, (rg, lv, at)) in NOW.items():
    i = len(X) - 1; print(f"  {tk} {tf}: last bar {X.index[i].date()} H {X.high.values[i]:.2f} C {X.close.values[i]:.2f} | regime {'BEAR' if rg[i] == -1 else 'bull'} level(prev) {lv[i-1]:.2f} ATR {at[i-1]:.2f} -> touch zone >= {lv[i-1] - .25 * at[i-1]:.2f}")
    o = IDX[(IDX.tk == tk) & (IDX.tf == tf)].tail(3)
    for _, r in o.iterrows(): print(f"      event {r.t.date()} {'OPEN' if r.open else f'closed ret {r.ret:+.1%}'} | " + ' '.join(k for k in READS if r.get(k) is True or r.get(k) == 1.0))
