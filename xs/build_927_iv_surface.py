"""927: QQQ implied-vol surfaces for a 3D view (smile at 30 days x date, ATM term structure x date) from the ThetaData EOD chains. Usage: python3 -I build_927_iv_surface.py <theta QQQ dir> <fred 3m csv> <out json>"""
import sys, os, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import norm
TD, RF, OUT = sys.argv[1:4]
rf = pd.read_csv(RF); rf.columns = ['date', 'r']; rf['date'] = pd.to_datetime(rf.date); rf = pd.to_numeric(rf.set_index('date').r, errors='coerce').ffill() / 100
def bs(S, K, t, r, v, call):
    d1 = (np.log(S / K) + (r + v * v / 2) * t) / (v * np.sqrt(t)); d2 = d1 - v * np.sqrt(t)
    return np.where(call, S * norm.cdf(d1) - K * np.exp(-r * t) * norm.cdf(d2), K * np.exp(-r * t) * norm.cdf(-d2) - S * norm.cdf(-d1))
def iv(S, K, t, r, px, call):
    lo, hi = np.full(len(px), 1e-3), np.full(len(px), 5.0)
    for _ in range(50):
        mid = (lo + hi) / 2; p = bs(S, K, t, r, mid, call); hi = np.where(p > px, mid, hi); lo = np.where(p > px, lo, mid)
    v = (lo + hi) / 2; return np.where((v > 2e-3) & (v < 4.9), v, np.nan)
M = np.round(np.arange(0.80, 1.1501, 0.01), 2); TEN = [7, 14, 30, 60, 91, 182, 365]
PER = {'2022': ('2021-10-01', '2022-12-30'), '2020': ('2019-12-02', '2020-06-30'), '2026': ('2025-11-03', '2026-10-13')}
def months(a, b): return pd.period_range(pd.Timestamp(a), pd.Timestamp(b), freq='M')
res = {}
for key, (a, b) in PER.items():
    days, smile, term, spot = [], [], [], []
    for pm in months(a, b):
        f = f'{TD}/QQQ_{pm}.parquet'
        if not os.path.exists(f): continue
        d = pd.read_parquet(f, columns=['expiration', 'strike', 'right', 'created', 'bid', 'ask', 'kind']); e = d[d.kind == 'eod'].copy()
        e['day'] = pd.to_datetime(e.created).dt.normalize(); e['exp'] = pd.to_datetime(e.expiration); e['dte'] = (e.exp - e.day).dt.days
        e = e[(e.dte >= 5) & (e.dte <= 800) & (e.bid > 0) & (e.ask >= e.bid) & ((e.ask - e.bid) <= 0.5 * (e.ask + e.bid))]
        e['mid'] = (e.bid + e.ask) / 2; e['call'] = e.right.str.upper().str.startswith('C')
        for day, g in e.groupby('day'):
            if not (pd.Timestamp(a) <= day <= pd.Timestamp(b)): continue
            r = float(rf.asof(day)); curves = {}; Sd = None
            for ex, h in g.groupby('exp'):
                t = h.dte.iat[0] / 365; c, p = h[h.call].set_index('strike').mid, h[~h.call].set_index('strike').mid; ks = c.index.intersection(p.index)
                if len(ks) < 6: continue
                par = (c[ks] - p[ks]).abs().sort_values().index[:5]; S = float(np.median(c[par] - p[par] + par.values * np.exp(-r * t)))
                if Sd is None or abs(h.dte.iat[0] - 30) < abs(Sd[1] - 30): Sd = (S, h.dte.iat[0])
                o = h[(h.call & (h.strike >= S)) | (~h.call & (h.strike < S))].sort_values('strike')
                if len(o) < 8: continue
                v = iv(S, o.strike.values, t, r, o.mid.values, o.call.values); m = o.strike.values / S; ok = np.isfinite(v)
                if ok.sum() < 8 or m[ok].min() > 0.97 or m[ok].max() < 1.03: continue
                grid = np.interp(M, m[ok], v[ok], left=np.nan, right=np.nan); curves[h.dte.iat[0]] = grid
            if len(curves) < 3 or Sd is None: continue
            T_ = np.array(sorted(curves)); Wv = np.array([curves[k] ** 2 * k / 365 for k in T_])   # total variance per expiry per moneyness
            def cm(tau, col):
                w = Wv[:, col]; okk = np.isfinite(w)
                if okk.sum() < 2 or tau < T_[okk].min() or tau > T_[okk].max(): return np.nan
                return float(np.sqrt(max(np.interp(tau, T_[okk], w[okk]), 1e-8) / (tau / 365)))
            sm = [cm(30, j) for j in range(len(M))]; atm_j = int(np.where(M == 1.0)[0][0]); tm = [cm(k, atm_j) for k in TEN]
            days.append(day); smile.append(sm); term.append(tm); spot.append(Sd[0])
        print(key, pm, len(days), flush=True)
    sm = pd.DataFrame(smile, index=days, columns=M).sort_index(); tm = pd.DataFrame(term, index=days, columns=TEN).sort_index(); sp = pd.Series(spot, index=days).sort_index()
    sm = sm.interpolate(limit=3, limit_area="inside").rolling(3, center=True, min_periods=1).median(); tm = tm.interpolate(limit=3, limit_area="inside").rolling(3, center=True, min_periods=1).median()
    res[key] = dict(dates=[d.strftime('%Y-%m-%d') for d in sm.index], m=[float(x) for x in M], smile=[[None if not np.isfinite(x) else round(x * 100, 2) for x in row] for row in sm.values],
                    ten=TEN, term=[[None if not np.isfinite(x) else round(x * 100, 2) for x in row] for row in tm.values], spot=[round(x, 2) for x in sp.values])
json.dump(res, open(OUT, 'w')); print('saved', OUT, {k: len(v['dates']) for k, v in res.items()})
