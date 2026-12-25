"""872: daily 30-day option skew per name from the ThetaData EOD chains (IDEOLOGY 872)."""
import zipfile, io, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import norm
T = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/theta/theta_backup.zip'
rf = pd.read_csv('/home/claude/data867/fred_DGS3MO.csv'); rf.columns = ['date', 'r']; rf['date'] = pd.to_datetime(rf.date); rf = pd.to_numeric(rf.set_index('date').r, errors='coerce').ffill() / 100
def bs(S, K, t, r, v, call):
    d1 = (np.log(S / K) + (r + v * v / 2) * t) / (v * np.sqrt(t)); d2 = d1 - v * np.sqrt(t)
    return np.where(call, S * norm.cdf(d1) - K * np.exp(-r * t) * norm.cdf(d2), K * np.exp(-r * t) * norm.cdf(-d2) - S * norm.cdf(-d1)), d1
def iv(S, K, t, r, px, call):
    lo, hi = np.full(len(px), 1e-3), np.full(len(px), 5.0)
    for _ in range(60):
        mid = (lo + hi) / 2; p, _ = bs(S, K, t, r, mid, call); hi = np.where(p > px, mid, hi); lo = np.where(p > px, lo, mid)
    v = (lo + hi) / 2; return np.where((v > 2e-3) & (v < 4.9), v, np.nan)
z = zipfile.ZipFile(T); files = sorted(x for x in z.namelist() if x.endswith('.parquet') and '_to_delete' not in x and '/DIA/' not in x)
OUT = []
for n_, f in enumerate(files):
    tk = f.split('/')[1]
    try: d = pd.read_parquet(io.BytesIO(z.read(f)), columns=['expiration', 'strike', 'right', 'created', 'bid', 'ask', 'volume', 'kind'])
    except Exception: continue
    e = d[d.kind == 'eod'].copy()
    if not len(e): continue
    e['day'] = pd.to_datetime(e.created).dt.normalize(); e['exp'] = pd.to_datetime(e.expiration); e['dte'] = (e.exp - e.day).dt.days
    e = e[(e.dte >= 10) & (e.dte <= 60) & (e.bid > 0) & (e.ask >= e.bid)]; e['mid'] = (e.bid + e.ask) / 2; e['call'] = e.right.str.upper().str.startswith('C')
    vol_share = d[d.kind == 'eod'].assign(day=lambda x: pd.to_datetime(x.created).dt.normalize(), call=lambda x: x.right.str.upper().str.startswith('C')).groupby('day').apply(lambda g: g.loc[g.call, 'volume'].sum() / max(g.volume.sum(), 1))
    for day, g in e.groupby('day'):
        ex = g.groupby('exp').dte.first(); ex = ex.iloc[(ex - 30).abs().argsort()].index[0]; g = g[g.exp == ex]
        c, p = g[g.call].set_index('strike').mid, g[~g.call].set_index('strike').mid; ks = c.index.intersection(p.index)
        if len(ks) < 6: continue
        t = g.dte.iat[0] / 365; r = float(rf.asof(day)) if day >= rf.index[0] else .02
        par = (c[ks] - p[ks]).abs().sort_values().index[:5]; S = float(np.median(c[par] - p[par] + par.values * np.exp(-r * t)))
        o = g[(g.call & (g.strike >= S)) | (~g.call & (g.strike <= S))]
        if len(o) < 6: continue
        v = iv(S, o.strike.values, t, r, o.mid.values, o.call.values); _, d1 = bs(S, o.strike.values, t, r, np.nan_to_num(v, nan=.3), o.call.values)
        delta = np.where(o.call.values, norm.cdf(d1), norm.cdf(d1) - 1); ok = np.isfinite(v)
        cm, pm = ok & o.call.values, ok & ~o.call.values
        def at(mask, target):
            x, y = delta[mask], v[mask]; s = np.argsort(x); x, y = x[s], y[s]
            return float(np.interp(target, x, y)) if len(x) >= 2 and x.min() <= target <= x.max() else np.nan
        ivc, ivp = at(cm, .25), at(pm, -.25); atm = np.nanmean([at(cm, .5) if cm.sum() >= 2 else np.nan, at(pm, -.5) if pm.sum() >= 2 else np.nan])
        OUT.append(dict(tk=tk, day=day, S=S, dte=g.dte.iat[0], ATM=atm, IVC25=ivc, IVP25=ivp, RR25=ivc - ivp, CSH=float(vol_share.get(day, np.nan))))
    if n_ % 200 == 0: print(n_, len(files), tk, f.split('_')[-1], len(OUT), flush=True)
K = pd.DataFrame(OUT).sort_values(['tk', 'day']); K.to_pickle('/home/claude/data867/skew872.pkl'); print(K.describe().round(3)); print(K.groupby('tk').size())
