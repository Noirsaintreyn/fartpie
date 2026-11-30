"""Nov 30 2026: the single declared out-of-sample test of 'flip aligned with quarterly anchored-VWAP side' (lead from 561/562: NQ Q-anchor, NQ t+3.1, not admitted). Unseen data: GC (gold) and CL (crude) 1h futures, 2024-06..2026-11 (data/yahoo, never used for VWAP). NQF 1h (same period, overlaps live era) shown as descriptive.
Flip = vector regime change (run_state_machine on 1h bars), enter next bar open, exit at next opposite flip open, both directions; aligned = long flip with prior-bar close above quarterly VWAP (short below). Outcome = signed % return net 2bp. ONE test: GC+CL pooled aligned minus not-aligned, date-clustered; pass = pooled t>=2.0 AND positive in both GC and CL separately. Short history (~2.4y), so a pass would only be a lead."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm
sys.path.insert(0, 'xs'); from vector_pine import run_state_machine; import report_561_anchored_vwap_flips as R
rows = []
for nm in ('GCF', 'CLF', 'NQF'):
    d = pd.read_parquet(f'data/yahoo/{nm}_1h.parquet'); d = d[d.volume > 0]; d.index = pd.to_datetime(d.index)
    reg, lev, atr, _ = run_state_machine(d.assign(datetime=d.index)); vw, sd = R.avwap(d, 'Q', 10 * 23)
    ch = np.flatnonzero((reg[1:] != reg[:-1]) & (reg[1:] != 0) & (reg[:-1] != 0)) + 1; c = d.close.values; o = d.open.values
    for k in range(len(ch) - 1):
        i = ch[k]; e = i + 1; x = ch[k + 1] + 1
        if x >= len(d) or np.isnan(vw[i]): continue
        s = int(reg[i]); rows.append((nm, d.index[i], s, (o[x] / o[e] - 1) * s - 0.0002, (c[i] - vw[i]) * s > 0, (c[i] - vw[i]) / sd[i] * s))
D = pd.DataFrame(rows, columns=['m', 't', 'side', 'r', 'al', 'z']); D['day'] = D.t.dt.normalize()
def one(g, nm):
    X = sm.add_constant(g.al.astype(float)); f = sm.OLS(g.r, X).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.day)[0]})
    print(f'  {nm:<10} n {len(g):4d} aligned {g.r[g.al].mean()*100:+.3f}% (n{int(g.al.sum())}, med {g.r[g.al].median()*100:+.3f}) not {g.r[~g.al].mean()*100:+.3f}% d {f.params.iloc[1]*100:+.3f}pp t{f.tvalues.iloc[1]:+.1f}'); return f.tvalues.iloc[1], f.params.iloc[1]
print('flips', D.m.value_counts().to_dict())
t, d = one(D[D.m != 'NQF'], 'GC+CL pooled'); tg = one(D[D.m == 'GCF'], 'GC'); tc = one(D[D.m == 'CLF'], 'CL'); one(D[D.m == 'NQF'], 'NQF (desc)')
for m in ('GCF', 'CLF'):
    for sd_, nm in ((1, 'long'), (-1, 'short')): one(D[(D.m == m) & (D.side == sd_)], f'{m} {nm}')
print(f'\nPASS = {t >= 2.0 and tg[1] > 0 and tc[1] > 0}  (pooled t {t:+.1f}, GC d {tg[1]*100:+.3f}, CL d {tc[1]*100:+.3f})')
