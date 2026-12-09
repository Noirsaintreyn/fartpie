"""Report 675 amendment: chain-proxy negative gamma gate on daily flips, ranked by IV/HAR, ATRP, HAR/ATRP."""
import sys, json, glob, os, numpy as np, pandas as pd, warnings, statsmodels.api as sm
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
exec(open('xs/report_675_neggamma_rank.py').read().split('rows = []')[0])          # same loaders, features, labels and eras as the primary
G = pd.read_parquet(MAIN + 'live_data/greeks_daily.parquet'); G['d'] = pd.to_datetime(G.d)
def pct(s): return s.rolling(252, min_periods=60).apply(lambda w: (w[:-1] < w[-1]).mean() + 0.5 * (w[:-1] == w[-1]).mean(), raw=True)
GP = {tk: pct(g.set_index('d').sort_index().gamma_net) for tk, g in G.groupby('tk') if tk not in ('SPY', 'QQQ', 'IWM')}
rows = []
for tk, gp in GP.items():
    if tk not in RAW: continue
    q, F = daily_feats(RAW[tk].dropna(subset=['open', 'high', 'low', 'close']))
    reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); reg = np.asarray(reg); cl = q.close.values; ix = q.index
    for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
        if i < 260 or ix[i] < pd.Timestamp('2018-06-01'): continue
        x = next((j for j in range(i + 1, len(q)) if reg[j] != 1), None)
        if x is None: continue
        g = gp[gp.index <= ix[i]].dropna()
        if not len(g) or (ix[i] - g.index[-1]).days > 5: continue
        f = F[F.index <= ix[i]]; atrp, harf = f.atrp.iat[-1], f.harf.iat[-1]
        iv = np.nan
        if tk in GX:
            gx = GX[tk][GX[tk].index <= ix[i]]
            if len(gx) and (ix[i] - gx.index[-1]).days <= 5: iv = gx.atm_iv.iat[-1]
        ret = cl[x] / cl[i] - 1 - 2 * C
        rows.append(dict(tk=tk, t=ix[i], ret=ret, R=float(np.clip(ret / (atr[i] / cl[i]), -30, 60)), NEG=float(g.iat[-1] <= 1 / 3), IVH=iv / (harf * np.sqrt(252)) if harf > 0 else np.nan, ATRP=atrp, XH=harf / atrp))
D = pd.DataFrame(rows); D['mon'] = D.t.dt.to_period('M').astype(str); D['y'] = D.t.dt.year; D['split'] = np.where((D.y >= 2019) & (D.y <= 2021), 'train', 'test')
exec(open('xs/report_675_neggamma_rank.py').read().split('rows = []')[1].split("print(f'DAILY:")[0].split('D = pd.DataFrame(rows)')[1].split('\n', 1)[1])   # cdiff, rep
print(f'DAILY (proxy gate): {len(D)} bull flips on {D.tk.nunique()} names {D.t.min():%Y-%m} -> {D.t.max():%Y-%m} (NEG_P {int(D.NEG.sum())}); mean R {D.R.mean():+.2f}, mean % {D.ret.mean() * 100:+.2f}')
D['gNEG'] = D.NEG
print('=== reference: NEG_P minus not'); rep('NEG_P - not, R', D, 'gNEG'); rep('NEG_P - not, % return', D, 'gNEG', 'ret')
N = D[D.NEG == 1].copy(); tr = N[N.split == 'train']
print(f'=== within NEG_P flips (n {len(N)}): better tercile minus worse (cuts from 2019-21 NEG_P flips)')
for var, hyp in (('IVH', -1), ('ATRP', 1), ('XH', 1)):
    c = (tr[var] * hyp).quantile([1 / 3, 2 / 3]).values; v = N[var] * hyp
    N[f'g{var}'] = np.where(v >= c[1], 1.0, np.where(v <= c[0], 0.0, np.nan))
    name = {'IVH': 'low IV/HAR (cheap options) - high', 'ATRP': 'high ATRP - low', 'XH': 'high HAR/ATRP (expansion) - low'}[var]
    rep(name + ', R', N, f'g{var}'); rep(name + ', % return', N, f'g{var}', 'ret')
    for k, lab_ in ((1.0, 'better third'), (0.0, 'worse third')):
        z = N[N[f'g{var}'] == k]; print(f'      {var} {lab_}: n {len(z)} win {np.mean(z.ret > 0):.0%} mean {z.ret.mean() * 100:+.2f}% median {z.ret.median() * 100:+.2f}% mean R {z.R.mean():+.2f}')
D.to_pickle(SP + 'e675b.pkl')
