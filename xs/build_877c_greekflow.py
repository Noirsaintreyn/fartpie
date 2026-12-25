"""877c: daily vega / vanna weighted options flow and OI vanna per name (IDEOLOGY 877c)."""
import zipfile, io, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import norm
from multiprocessing import Pool
T = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/theta/theta_backup.zip'
rf = pd.read_csv('/home/claude/data867/fred_DGS3MO.csv'); rf.columns = ['date', 'r']; rf['date'] = pd.to_datetime(rf.date); rf = pd.to_numeric(rf.set_index('date').r, errors='coerce').ffill() / 100
def price(S, K, t, r, v, call):
    d1 = (np.log(S / K) + (r + v * v / 2) * t) / (v * np.sqrt(t)); d2 = d1 - v * np.sqrt(t)
    return np.where(call, S * norm.cdf(d1) - K * np.exp(-r * t) * norm.cdf(d2), K * np.exp(-r * t) * norm.cdf(-d2) - S * norm.cdf(-d1))
def ivv(S, K, t, r, px, call):
    lo, hi = np.full(len(px), 1e-3), np.full(len(px), 5.0)
    for _ in range(50): mid = (lo + hi) / 2; p = price(S, K, t, r, mid, call); hi = np.where(p > px, mid, hi); lo = np.where(p > px, lo, mid)
    v = (lo + hi) / 2; return np.where((v > 2e-3) & (v < 4.9), v, np.nan)
def one(f):
    z = zipfile.ZipFile(T); tk = f.split('/')[1]
    try: d = pd.read_parquet(io.BytesIO(z.read(f)), columns=['expiration', 'strike', 'right', 'created', 'report_date', 'bid', 'ask', 'volume', 'open_interest', 'kind'])
    except Exception: return []
    d['day'] = pd.to_datetime(d.created.where(d.kind == 'eod', d.report_date)).dt.normalize();                 # OI rows: report_date (06:30, prior close OI)
    d['exp'] = pd.to_datetime(d.expiration); d['dte'] = (d.exp - d.day).dt.days; d['call'] = d.right.str.upper().str.startswith('C')
    d = d[(d.dte >= 10) & (d.dte <= 60)]; e = d[d.kind == 'eod'].copy(); oi = d[d.kind == 'oi'][['day', 'exp', 'strike', 'call', 'open_interest']]
    if not len(e): return []
    e = e[(e.bid > 0) & (e.ask >= e.bid)].copy(); e['mid'] = (e.bid + e.ask) / 2; out = []
    Sd = {}
    for day, g in e.groupby('day'):
        ex = g.groupby('exp').dte.first(); ex = ex.iloc[(ex - 30).abs().argsort()].index[0]; g = g[g.exp == ex]
        c, p = g[g.call].set_index('strike').mid, g[~g.call].set_index('strike').mid; ks = c.index.intersection(p.index)
        if len(ks) < 6: continue
        t = g.dte.iat[0] / 365; r = float(rf.asof(day)) if day >= rf.index[0] else .02
        par = (c[ks] - p[ks]).abs().sort_values().index[:5]; Sd[day] = (float(np.median(c[par] - p[par] + par.values * np.exp(-r * t))), r)
    if not Sd: return []
    e = e[e.day.isin(Sd)].copy(); e['S'] = e.day.map(lambda x: Sd[x][0]); e['r'] = e.day.map(lambda x: Sd[x][1]); e['t'] = e.dte / 365
    otm = e[(e.call & (e.strike >= e.S)) | (~e.call & (e.strike <= e.S))].copy()
    otm['iv'] = ivv(otm.S.values, otm.strike.values, otm.t.values, otm.r.values, otm.mid.values, otm.call.values)
    ivk = otm.dropna(subset=['iv']).groupby(['day', 'exp', 'strike']).iv.mean()
    e = e.join(ivk, on=['day', 'exp', 'strike']).dropna(subset=['iv'])
    d1 = (np.log(e.S / e.strike) + (e.r + e.iv ** 2 / 2) * e.t) / (e.iv * np.sqrt(e.t)); d2 = d1 - e.iv * np.sqrt(e.t)
    e['vega'] = e.S * norm.pdf(d1) * np.sqrt(e.t) / 100; e['vanna'] = -norm.pdf(d1) * d2 / e.iv
    e['vv'] = e.volume * e.vega; e['vn'] = e.volume * e.vanna * e.S / 100; e['avn'] = e.vn.abs()
    o = oi.merge(e[['day', 'exp', 'strike', 'call', 'vanna', 'S']], on=['day', 'exp', 'strike', 'call'], how='inner'); o['on'] = o.open_interest * o.vanna * o.S / 100; o['aon'] = o.on.abs()
    G = e.groupby('day').agg(vv=('vv', 'sum'), vn=('vn', 'sum'), avn=('avn', 'sum'), cvv=('vv', lambda s: s[e.loc[s.index, 'call']].sum()),
                             cvol=('volume', lambda s: s[e.loc[s.index, 'call']].sum()), vol=('volume', 'sum'))
    Go = o.groupby('day').agg(on=('on', 'sum'), aon=('aon', 'sum'))
    G = G.join(Go, how='left'); G['tk'] = tk; return [G.reset_index()]
if __name__ == '__main__':
    z = zipfile.ZipFile(T); files = sorted(x for x in z.namelist() if x.endswith('.parquet') and '_to_delete' not in x and '/DIA/' not in x)
    with Pool(2) as p: res = p.map(one, files, chunksize=20)
    D = pd.concat([g for r in res for g in r]).sort_values(['tk', 'day'])
    D['VCS'] = D.cvv / D.vv; D['VNAF'] = D.vn / D.avn; D['VNAOI'] = D.on / D.aon; D['PCV'] = (D.vol - D.cvol) / D.cvol.clip(lower=1)
    D.to_pickle('/home/claude/data867/greekflow877.pkl'); print(D.tk.nunique(), D.day.min().date(), D.day.max().date(), len(D)); print(D[['VCS', 'VNAF', 'VNAOI', 'PCV']].describe().round(3))
