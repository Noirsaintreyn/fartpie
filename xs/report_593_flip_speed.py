"""Report 593 (Dec 1 2026): Rey: add speed of flip / relative speed to volume+body as ATR-ladder tilts. DECLARED BEFORE RESULTS.
Hypothesis: a flip that arrives fast (large ATR-normalised move into the flip, short bear leg, volume accelerating) is momentum with participation, so reaches more ATR than a slow grind through the level. Daily proxies only (no tape data): SPD1=(c-c[-1])/ATR, SPD3=(c-c[-3])/ATR, SPD5=(c-c[-5])/ATR, LEG=bars since reg last flipped bear, ACC=vol / mean(vol[-4:-1]). Train 2019-21 terciles, score test 2022+ Brier sum vs FLAT and vs the 592 best (BODY); keep only if order matches train/test AND Brier < FLAT.
"""
import pandas as pd, numpy as np, json, warnings, sys; warnings.filterwarnings('ignore'); sys.path.insert(0, '.')
from vector_pine import run_state_machine
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'; f = pd.read_pickle(S + 'flips517.pkl'); f['d'] = pd.to_datetime(f.d); D = pd.read_pickle(S + 'wide_daily_ohlcv.pkl'); rows = []
for tk, g in f.groupby('tk'):
    q = D.get(tk)
    if q is None: continue
    q = q.dropna(subset=['close']).copy(); q.index = pd.DatetimeIndex(q.index); pc = q.close.shift(); a = pd.concat([q.high - q.low, (q.high - pc).abs(), (q.low - pc).abs()], axis=1).max(axis=1).rolling(14).mean()
    try:
        d2 = q.reset_index().rename(columns={q.index.name or 'index': 'datetime'}); reg = np.asarray(run_state_machine(d2)[0])
    except Exception as e: continue
    r = pd.Series(reg, index=q.index); grp = (r != r.shift()).cumsum(); leg = r.groupby(grp).cumcount(); prevleg = leg.shift().where(r != r.shift())
    x = pd.DataFrame(dict(VOLR=q.volume / q.volume.shift().rolling(20).mean(), BODY=(q.close - q.open).abs() / a, SPD1=(q.close - q.close.shift(1)) / a, SPD3=(q.close - q.close.shift(3)) / a, SPD5=(q.close - q.close.shift(5)) / a, LEG=prevleg, ACC=q.volume / q.volume.shift().rolling(3).mean()), index=q.index); rows.append(g.merge(x, left_on='d', right_index=True))
G = pd.concat(rows).dropna(subset=['VOLR', 'BODY', 'ATRP', 'PEAK', 'SPD3', 'SPD5', 'ACC']); G['PA'] = G.PEAK / G.ATRP
tr0 = G[G.yr.between(2019, 2021)]; XS = [1, 2, 3, 5, 8, 13]
def terc(col): c = tr0[col].quantile([1 / 3, 2 / 3]).values; return np.searchsorted(c, G[col].values, side='right')
G['t_flat'] = 0
for k in ('VOLR', 'BODY', 'SPD1', 'SPD3', 'SPD5', 'ACC') + (('LEG',) if G.LEG.notna().sum() > 300 else ()): G['t_' + k] = terc(k) if G[k].notna().all() else 0
G['t_VB'] = G.t_VOLR * 3 + G.t_BODY; G['t_VS'] = G.t_VOLR * 3 + G.t_SPD3
tr = G[G.yr.between(2019, 2021)]; te = G[G.yr >= 2022]
def surv(df, x): return (df.PA.values >= x).mean() if len(df) else np.nan
def brier(key):
    tot = 0
    for x in XS:
        p = {k: surv(tr[tr[key] == k], x) for k in tr[key].unique()}; pr = te[key].map(p).fillna(surv(tr, x)).values; tot += ((pr - (te.PA.values >= x)) ** 2).mean()
    return tot
base = brier('t_flat'); print(f'train {len(tr)} test {len(te)}  FLAT {base:.4f}')
for k in [c for c in G.columns if c.startswith('t_') and c != 't_flat']: b = brier(k); print(f'  {k[2:]:6} {b:.4f} ({(b / base - 1) * 100:+.2f}%)')
for k in ('SPD1', 'SPD3', 'SPD5', 'ACC', 'LEG'):
    if 't_' + k not in G: continue
    print(f' {k}  P(>=3ATR) train|test low/mid/high:', '  '.join(f'{surv(tr[tr["t_" + k] == v], 3) * 100:3.0f}|{surv(te[te["t_" + k] == v], 3) * 100:3.0f}' for v in (0, 1, 2)), '   P(>=8ATR):', '  '.join(f'{surv(tr[tr["t_" + k] == v], 8) * 100:3.0f}|{surv(te[te["t_" + k] == v], 8) * 100:3.0f}' for v in (0, 1, 2)))
