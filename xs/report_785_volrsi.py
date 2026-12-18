"""785: VOL-RSI = 100 x Phi((close - session VWAP) / (close x sigma x sqrt(bars since open / 26))), sigma = HAR forecast or IV proxy. Declared in IDEOLOGY.md before results."""
import sys, json, glob, numpy as np, pandas as pd, warnings
from scipy.stats import norm
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
src = open('xs/report_784_stretch.py').read()
exec(src[:src.index("C['S'] = C.D20")])                                      # frozen 779 flip grade on the same candidates (C, yr, ERAS, RAW, HC, SIDE, prior, clean, naive, ...)
exec(src[src.index('def sim_flips'):src.index('OWN, MECH = [], []')])
import yfinance as yf
def har_sigma(z):                                                             # frozen-669 HAR forecast of the daily Garman-Klass vol (a daily sigma)
    gk = (0.5 * np.log(z.high / z.low) ** 2 - (2 * np.log(2) - 1) * np.log(z.close / z.open) ** 2).clip(lower=1e-8)
    return np.exp(HC['const'] + HC['d1'] * np.log(np.sqrt(gk)) + HC['w5'] * np.log(np.sqrt(gk.rolling(5).mean())) + HC['m22'] * np.log(np.sqrt(gk.rolling(22).mean())))
vx = yf.Ticker('^VIX').history(start='2015-01-01', auto_adjust=False).Close; vx.index = vx.index.tz_localize(None).normalize()
spy = clean(RAW['SPY']); spy.index = naive(spy.index).normalize(); spy = spy[~spy.index.duplicated()]
ys = yf.Ticker('SPY').history(period='6mo', auto_adjust=False).rename(columns=str.lower); ys.index = ys.index.tz_localize(None).normalize(); spy = pd.concat([spy[['open', 'high', 'low', 'close']], ys[ys.index > spy.index.max()][['open', 'high', 'low', 'close']]])
rv_spy = np.log(spy.close).diff().rolling(22).std()
def sigmas(z):
    rv = np.log(z.close).diff().rolling(22).std()
    ivp = (vx / 100 / np.sqrt(252)).reindex(z.index).ffill() * rv / rv_spy.reindex(z.index).ffill()
    return har_sigma(z), ivp
def vrsi_at(H, ks):                                                          # session VWAP + bars since open at bar k (RTH bars only)
    d = H.index.normalize(); tp = ((H.high + H.low + H.close) / 3 * H.volume).values; v = H.volume.values.astype(float); c = H.close.values
    first = pd.Series(np.arange(len(H)), index=H.index).groupby(d).transform('min').values
    cpv, cv = np.concatenate([[0], np.cumsum(tp)]), np.concatenate([[0], np.cumsum(v)])
    out = []
    for k in ks:
        s = first[k]; vw = (cpv[k + 1] - cpv[s]) / max(cv[k + 1] - cv[s], 1e-9); out.append((c[k], vw, k - s + 1))
    return out
def vrsi(c, vw, n, sig): return 100 * norm.cdf((c - vw) / (c * sig * np.sqrt(n / 26))) if sig and sig > 0 else np.nan
C['VH'] = np.nan; C['VI'] = np.nan
for f in sorted(glob.glob(f'{UP}lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]; g = C[C.tk == tk]
    if not len(g) or tk not in RAW: continue
    H = bars15(f); z = clean(RAW[tk]); z.index = naive(z.index).normalize(); z = z[~z.index.duplicated()]; sh, si = sigmas(z)
    ks = [H.index.searchsorted(e) - 1 for e in g.entry]; ok = [k >= 0 for k in ks]
    vals = vrsi_at(H, [max(k, 0) for k in ks]); shp, sip = prior(sh.dropna(), g.entry.values), prior(si.dropna(), g.entry.values)
    C.loc[g.index, 'VH'] = [vrsi(c, vw, n, s) if o else np.nan for (c, vw, n), s, o in zip(vals, shp, ok)]
    C.loc[g.index, 'VI'] = [vrsi(c, vw, n, s) if o else np.nan for (c, vw, n), s, o in zip(vals, sip, ok)]
print(f"785: {C.VH.notna().sum()} candidates with VOL-RSI(HAR), {C.VI.notna().sum()} with VOL-RSI(IV proxy). Median 2019-21: HAR {C[yr <= 2021].VH.median():.1f}, IVp {C[yr <= 2021].VI.median():.1f}; corr(HAR, IVp) {C.VH.corr(C.VI):.2f}; corr(HAR line, 784 stretch) {C.VH.corr(C.D20):.2f}")
order = C.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').index; op = []; took = pd.Series(False, index=C.index)
for j in order:
    e = C.at[j, 'entry']; op = [o for o in op if o > e]
    if len(op) >= N: continue
    op.append(C.at[j, 'exit']); took[j] = True
C['TOOK'] = took
def st(x): return f"{x.ret.mean()*100:+.2f}% w{(x.ret > 0).mean():.0%} n{len(x)}" if len(x) else 'n0'
BK = [('<30', lambda s: s < 30), ('30-50', lambda s: (s >= 30) & (s < 50)), ('50-70', lambda s: (s >= 50) & (s < 70)), ('>70', lambda s: s >= 70)]
for col, nm in (('VH', 'HAR'), ('VI', 'IV proxy')):
    print(f"\n  VOL-RSI({nm}) buckets:")
    for lab, X in (('cand', C), ('taken', C[C.TOOK])):
        xy = X.entry.dt.year
        for en, a, b in ERAS: print(f"   {lab:5s} {en}: " + ' | '.join(f"{bl} {st(X[m(X[col]) & xy.between(a, b)])}" for bl, m in BK))
tr = C[yr <= 2021]; md = float(tr.VH.median()); hi, lo = tr[tr.VH > md].ret.mean(), tr[tr.VH <= md].ret.mean(); fav = 'high' if hi > lo else 'low'
C['PV'] = np.where(C.VH.isna(), np.nan, ((C.VH > md) if fav == 'high' else (C.VH <= md)).astype(float)); C['FG5'] = C.FG + C.PV
print(f"\n  favourable side from 2019-21: {fav} (median {md:.1f}: above {hi*100:+.2f}% vs at/below {lo*100:+.2f}%)")
for lab, X in (('taken', C[C.TOOK]), ('cand', C)):
    xy = X.entry.dt.year
    print(f"   {lab:5s} part on minus off: " + ' | '.join(f"{en} {(X[(X.PV == 1) & xy.between(a, b)].ret.mean() - X[(X.PV == 0) & xy.between(a, b)].ret.mean())*100:+.2f}pp" for en, a, b in ERAS))
    for nm, col, h_, l_ in (('FG  (3-4 minus 0-1)', 'FG', 3, 1), ('FG5 (4-5 minus 0-1)', 'FG5', 4, 1)):
        print(f"   {lab:5s} {nm}: " + ' | '.join(f"{en} {(X[(X[col] >= h_) & xy.between(a, b)].ret.mean() - X[(X[col] <= l_) & xy.between(a, b)].ret.mean())*100:+.2f}pp" for en, a, b in ERAS))
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(keys, asc):
    Y = C.sort_values(['entry'] + keys, ascending=[True] + asc, kind='stable'); op = []; pnl = {}; n = 0
    for e, x, r in zip(Y.entry.values, Y.exit.values, Y.ret.values):
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(x); n += 1; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + r / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r, n):
    c = mstats(r); return f"  {nm:34s} trades {n:4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
base, nb = book(['RATIO', 'h1', 'tk'], [False, True, True]); print('\n  BOOKS (6 slots)'); print(fmt('LIVE (ratio order)', base, nb)); RES = {}
C['PVr'] = C.PV.fillna(0); C['VHr'] = C.VH.fillna(50)
for nm, keys, asc in ((f'RANK favourable VOL-RSI side first', ['PVr', 'RATIO', 'h1', 'tk'], [False, False, True, True]),
                      (f'RANK VOL-RSI {"high" if fav == "high" else "low"} first', ['VHr', 'RATIO', 'h1', 'tk'], [fav != 'high', False, True, True])):
    r, n = book(keys, asc); ok, ne, p = verdict(r, base, bd); RES[nm] = bool(ok); print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
# ---- fresh sample
OLD = {f.split('/')[-1].split('_')[0] for f in glob.glob(f'{UP}lse_ohlcv_cache/*_15m_*.parquet')}
OTHER = sorted(set(src.split("OTHER = [")[1].split(']')[0].replace("'", '').replace('\n', '').replace(' ', '').split(',')))
FR = []
for tk in sorted(set(OTHER) | OLD):
    try:
        z = yf.Ticker(tk).history(period='60d', interval='15m', prepost=False, auto_adjust=False)
        dly = yf.Ticker(tk).history(period='1y', interval='1d', auto_adjust=False)
        if z is None or len(z) < 300 or dly is None or len(dly) < 60: continue
        z.index = z.index.tz_convert('America/New_York').tz_localize(None); H = z.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]
        H = H[(H.index.hour * 60 + H.index.minute >= 570) & (H.index.hour * 60 + H.index.minute < 960) & (H.volume > 0)]
        dly.index = dly.index.tz_localize(None).normalize(); dly = dly.rename(columns=str.lower)[['open', 'high', 'low', 'close']]; sh, si = sigmas(dly)
        fl = sim_flips(H, tk, since=pd.Timestamp('2026-10-21') if tk in OLD else None)
        if not fl: continue
        ks = [H.index.get_loc(z_['t']) for z_ in fl]; vals = vrsi_at(H, ks)
        shp, sip = prior(sh.dropna(), [z_['t'] for z_ in fl]), prior(si.dropna(), [z_['t'] for z_ in fl])
        for z_, (c, vw, n), a, b in zip(fl, vals, shp, sip): FR.append(dict(z_, VH=vrsi(c, vw, n, a), VI=vrsi(c, vw, n, b), old=tk in OLD))
    except Exception as ex: pass
F = pd.DataFrame(FR); F['PV'] = (F.VH > md) if fav == 'high' else (F.VH <= md)
print(f"\n  FRESH SAMPLE ({F.tk.nunique()} names, {len(F)} flips, {F.t.min():%Y-%m-%d} to {F.t.max():%Y-%m-%d}): favourable side {st(F[F.PV])} vs other {st(F[~F.PV])} -> {(F[F.PV].ret.mean() - F[~F.PV].ret.mean())*100:+.2f}pp")
for col, nm in (('VH', 'HAR'), ('VI', 'IV proxy')): print(f"   VOL-RSI({nm}) buckets: " + ' | '.join(f"{bl} {st(F[m(F[col])])}" for bl, m in BK))
g = np.random.default_rng(7); a, b = F[F.PV].ret.values, F[~F.PV].ret.values
print(f"   bootstrap P(favourable side better) {np.mean(np.array([g.choice(a, len(a)).mean() - g.choice(b, len(b)).mean() for _ in range(2000)]) > 0):.0%}")
json.dump(dict(median=md, fav=fav, books=RES), open('/home/claude/data772/s785.json', 'w'))
