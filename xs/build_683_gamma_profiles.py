"""683: per-day net dealer gamma by strike from Rey's ThetaData backup (prior-close OI + prior-day EOD quotes). Reads the zip directly.
Out: scratchpad/gprof/<TK>.pkl = {date d: (S_prior_unadjusted, strikes float32[], net_gamma float32[] ($ per 1% move, calls +, puts -))}"""
import sys, io, os, zipfile, pickle, numpy as np, pandas as pd, warnings
from multiprocessing import Pool
from scipy.stats import norm
warnings.filterwarnings('ignore')
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'; ZIP = SP + 'theta/theta_backup.zip'; OUT = SP + 'gprof/'
U = 'AAPL ADBE AMD AMZN CAT COST GOOGL IBM JPM META MSFT NVDA ORCL TSLA UNH'.split()
def bs(S, K, T, s, call):
    v = s * np.sqrt(T); d1 = (np.log(S / K) + 0.5 * v * v) / v; d2 = d1 - v
    return np.where(call, S * norm.cdf(d1) - K * norm.cdf(d2), K * norm.cdf(-d2) - S * norm.cdf(-d1))
def implied(px, S, K, T, call):
    lo, hi = np.full(len(px), 0.01), np.full(len(px), 5.0)
    for _ in range(45):
        m = (lo + hi) / 2; over = bs(S, K, T, m, call) > px; hi = np.where(over, m, hi); lo = np.where(over, lo, m)
    out = (lo + hi) / 2; return np.where((out > 0.011) & (out < 4.99), out, np.nan)
def spot_parity(g, day):
    g = g[(g.exp - day).dt.days >= 5]
    if g.empty: return np.nan
    e = g[g.exp == g.exp.min()]; p = e.pivot_table(index='strike', columns='right', values='mid', aggfunc='first')
    if 'CALL' not in p or 'PUT' not in p: return np.nan
    p = p[(p.CALL > 0) & (p.PUT > 0)]
    if len(p) < 3: return np.nan
    p = p.assign(diff=(p.CALL - p.PUT).abs()).nsmallest(3, 'diff'); return float(np.median(p.index.values + p.CALL.values - p.PUT.values))
def one(tk):
    z = zipfile.ZipFile(ZIP); files = sorted(n for n in z.namelist() if n.startswith(f'theta/{tk}/') and n.endswith('.parquet'))
    prof, eods = {}, {}
    for f in files:
        q = pd.read_parquet(io.BytesIO(z.read(f)))
        e = q[q.kind == 'eod'].copy(); o = q[q.kind == 'oi'].copy()
        if len(e):
            e['d'] = pd.to_datetime(e.created.str[:10]); e['exp'] = pd.to_datetime(e.expiration)
            e['mid'] = np.where((e.bid > 0) & (e.ask > 0), (e.bid + e.ask) / 2, e.close)
            for d, g in e.groupby('d'): eods[d] = g[['exp', 'strike', 'right', 'mid']]
        if not len(o): continue
        o['d'] = o.report_date.dt.normalize(); o['exp'] = pd.to_datetime(o.expiration)
        for d, og in o.groupby('d'):
            prior = [x for x in eods if x < d]
            if not prior: continue
            pd_ = max(prior); g = eods[pd_]
            if (d - pd_).days > 5: continue
            S = spot_parity(g, pd_)
            if not S == S or S <= 0: continue
            # ATM IV per expiry from the prior day's quotes
            gg = g[((g.exp - d).dt.days >= 0) & ((g.exp - d).dt.days <= 45)]
            sig = {}
            for ex, ge in gg.groupby('exp'):
                k = ge.strike.values[np.argmin(np.abs(ge.strike.values - S))]; a = ge[ge.strike == k]
                T = max((ex - pd_).days, 0.5) / 365
                if len(a):
                    v = implied(a.mid.values.astype(float), S, k, T, (a.right == 'CALL').values); sig[ex] = np.nanmean(v) if np.isfinite(v).any() else np.nan
            ok = og[((og.exp - d).dt.days >= 0) & ((og.exp - d).dt.days <= 45) & (og.strike >= 0.85 * S) & (og.strike <= 1.15 * S) & (og.open_interest > 0)]
            if ok.empty: continue
            sv = pd.Series(sig, dtype=float); fill = sv.median() if sv.notna().any() else np.nan
            if not fill == fill: continue
            p = ok.pivot_table(index=['exp', 'strike'], columns='right', values='open_interest', aggfunc='sum').fillna(0.0)
            for c in ('CALL', 'PUT'):
                if c not in p: p[c] = 0.0
            ex = p.index.get_level_values(0); K = p.index.get_level_values(1).values.astype(float)
            s = np.array([sig.get(x, np.nan) for x in ex]); s = np.where(np.isfinite(s), s, fill)
            T = np.maximum((ex - d).days.values, 0.5) / 365; v = s * np.sqrt(T); d1 = (np.log(S / K) + 0.5 * v * v) / v
            gam = norm.pdf(d1) / (S * v); net = gam * (p.CALL.values - p.PUT.values) * 100 * S * S * 0.01
            byk = pd.Series(net, index=K).groupby(level=0).sum()
            prof[d] = (S, byk.index.values.astype(np.float32), byk.values.astype(np.float32))
        for x in [x for x in eods if x < max(eods) - pd.Timedelta('10D')]: eods.pop(x)
    pickle.dump(prof, open(OUT + f'{tk}.pkl', 'wb')); return tk, len(prof), (min(prof) if prof else None), (max(prof) if prof else None)
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    with Pool(min(8, os.cpu_count() or 2)) as P:
        for r in P.imap_unordered(one, U): print(r, flush=True)
