"""961 (declared in IDEOLOGY before results): lower-timeframe flips aligned with / bouncing off the 1h / 4h / daily 100 / 200 EMA. 57 stocks, LSE 5m.
Run from the repo root:  python xs/report_961_ema_align.py build|report"""
import sys, glob, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from multiprocessing import Pool
import report_954_htf_rej_ltf as M, report_957_stock_5m as S
SEEDS = 4; PARTS = '/home/claude/data938/e961parts'; OUT = '/home/claude/data938/e961.pkl'; HTFS = ('1h', '4h', 'D'); EMAS = (100, 200)
def run_one(L, tk, src, seed, ltf):
    o, h, l, c = (L[k].values.astype(float) for k in ('open', 'high', 'low', 'close')); n = len(L)
    HT = M.htf_frames(L, ('1h', '4h', 'D')); rgL, lvL, atL, flL = M.vec(L); fi = [i for i, _ in flL]; nxt = {fi[k]: fi[k + 1] for k in range(len(fi) - 1)}
    mids = {}
    for mn in ('1h', '4h'):
        X = HT[mn]; rg = M.vec(X)[0]; pos = np.searchsorted(X.index.values, L.index.values, side='right') - 1; K = len(X)
        mids[mn] = (rg, pos, np.searchsorted(pos, np.arange(K), side='right') - 1, X.close.values, K)
    ctx = {}
    for hn in HTFS:
        H = HT[hn]; at = M.vec(H)[2]; pos = np.searchsorted(H.index.values, L.index.values, side='right') - 1
        cmin = pd.Series(l).groupby(pos).cummin().values; cmax = pd.Series(h).groupby(pos).cummax().values; hl, hh = H.low.values, H.high.values
        for ne in EMAS: ctx[(hn, ne)] = (H.close.ewm(span=ne, adjust=False).mean().values, at, pos, cmin, cmax, hl, hh, ne)
    def ladder(j, s, d, mn):
        rg, pos, last_l, mc, K = mids[mn]; q0 = pos[j]
        if q0 >= 1 and rg[q0 - 1] == s: qa = q0 - 1; a_end = j
        else:
            qa = next((q for q in range(q0, K) if rg[q] == s), None); a_end = last_l[qa] if qa is not None else n
        j2 = nxt.get(j, n - 1)
        if j < j2 <= a_end: e, px = j2, c[j2]
        else:
            q2 = next((q for q in range(qa + 1, K) if rg[q] != s), None) if qa is not None else None
            e, px = (n - 1, c[n - 1]) if q2 is None else (max(last_l[q2], j), mc[q2])
        return s * (px - c[j]) / d, s * (px / c[j] - 1)
    rows = []
    for j, s in flL:
        if j < 300 or j >= n - 1 or not np.isfinite(atL[j]) or atL[j] <= 0: continue
        d = s * (c[j] - lvL[j]) + 0.35 * atL[j]
        if d <= 0: continue
        j2 = nxt.get(j, n - 1); r = dict(tk=tk, src=src, seed=seed, ltf=ltf, side=s, t=L.index[j], R_L=s * (c[j2] - c[j]) / d, ret_L=s * (c[j2] / c[j] - 1))
        for mn in ('1h', '4h'): r[f'R_{mn}'], r[f'ret_{mn}'] = ladder(j, s, d, mn)
        for (hn, ne), (ema, at, pos, cmin, cmax, hl, hh, _) in ctx.items():
            m = pos[j]
            if m < 1 or not np.isfinite(ema[m - 1]) or not np.isfinite(at[m - 1]): r[f'AL_{hn}{ne}'] = np.nan; r[f'TG_{hn}{ne}'] = np.nan; continue
            E_, A = ema[m - 1], at[m - 1]; al = s * (c[j] - E_) > 0
            if s == 1: tg = al and (min(cmin[j], hl[m - 1]) <= E_ + .25 * A)
            else: tg = al and (max(cmax[j], hh[m - 1]) >= E_ - .25 * A)
            r[f'AL_{hn}{ne}'] = float(al); r[f'TG_{hn}{ne}'] = float(tg)
        rows.append(r)
    return rows
def job(f):
    tk = f.split('/')[-1].split('_')[0]; rng = np.random.default_rng(sum(ord(ch) * 71 ** k for k, ch in enumerate(tk)) % 2**32); rows = []
    try:
        base = S.load(f)
        for sd in range(SEEDS + 1):
            Z = base if sd == 0 else M.MC.mirror(base, rng); src = 'real' if sd == 0 else 'null'
            for lt in ('5m', '15m'):
                S._cache.clear(); rows += run_one(Z if lt == '5m' else S.agg(Z, 15), tk, src, sd, lt)
    except Exception:
        import traceback; print(tk, traceback.format_exc()[-300:], flush=True)
    D = pd.DataFrame(rows)
    for col in D.columns:
        if D[col].dtype == 'float64': D[col] = D[col].astype('float32')
    for col in ('tk', 'src', 'ltf'): D[col] = D[col].astype('category')
    out = f'{PARTS}/{tk}.pkl'; D.to_pickle(out); return out
def build():
    os.makedirs(PARTS, exist_ok=True); files = [f for f in sorted(glob.glob(S.LSE + '*_5m_2018-01-01_2026-09-*.parquet')) if not f.split('/')[-1].startswith('HON')]
    with Pool(2, maxtasksperchild=1) as p: res = p.map(job, files, chunksize=1)
    E = pd.concat([pd.read_pickle(x) for x in res], ignore_index=True)
    for col in ('tk', 'src', 'ltf'): E[col] = E[col].astype('category')
    E.to_pickle(OUT); print(len(E), E.tk.nunique(), 'names', E[E.src == 'real'].groupby('ltf', observed=True).size().to_dict())
def report():
    E = pd.read_pickle(OUT); E['yr'] = E.t.dt.year; E['half'] = np.where(E.yr.between(2019, 2021), 'train', 'test')
    E['era'] = pd.cut(E.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26'])
    for x in ('L', '1h', '4h'): E[f'R_{x}'] = E[f'R_{x}'].clip(-10, 10)
    def wt(a, b): a, b = a.dropna(), b.dropna(); return (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b)) if len(a) > 2 and len(b) > 2 else np.nan
    def xr(g, col):        # real-minus-noise mean R, overall and per half / era
        a, b = g[g.src == 'real'][col], g[g.src == 'null'][col]
        hv = {h: g[(g.src == 'real') & (g.half == h)][col].mean() - g[(g.src == 'null') & (g.half == h)][col].mean() for h in ('train', 'test')}
        er = {e: q[q.src == 'real'][col].mean() - q[q.src == 'null'][col].mean() for e, q in g.groupby('era', observed=True) if (q.src == 'real').sum() >= 30}
        return a.mean() - b.mean(), wt(a, b), hv, er, len(a), (g[g.src == 'real'][col] > 0).mean(), g[g.src == 'real'][col.replace('R_', 'ret_')].mean()
    print(f"961 EMA ALIGNMENT: {E.tk.nunique()} stocks, LSE 5m 2018-01 to 2026-09, regular hours. Real vs mirror noise ({SEEDS} seeds). R vs the lower-timeframe stop, clipped +-10.")
    print('cells: n real | WIN | real-minus-noise R (t) | train / test | eras | mean return')
    for lt in ('5m', '15m'):
        for sd, lab in ((1, 'LONGS'), (-1, 'SHORTS')):
            G = E[(E.ltf == lt) & (E.side == sd)]; print(f'\n  ===== {lt} {lab}')
            for ex, exl in (('R_L', f'{lt} exit'), ('R_1h', 'ladder to 1h'), ('R_4h', 'ladder to 4h')):
                d, t, hv, er, nn, w, rt = xr(G, ex); print(f"   -- exit {exl}: ALL flips n {nn} | win {w:.0%} | {d:+.2f} (t {t:+.1f}) | {hv['train']:+.2f} / {hv['test']:+.2f} | ret {rt:+.3%}")
                for hn in HTFS:
                    for ne in EMAS:
                        al, tg = f'AL_{hn}{ne}', f'TG_{hn}{ne}'
                        sets = {'ALIGN': G[G[al] == 1], 'AGAINST': G[G[al] == 0], 'TAG': G[G[tg] == 1], 'ALIGN no tag': G[(G[al] == 1) & (G[tg] == 0)]}
                        S_ = {k: xr(v, ex) for k, v in sets.items()}
                        p1 = all(S_['ALIGN'][2][h] > S_['AGAINST'][2][h] for h in ('train', 'test')) and sum(S_['ALIGN'][3].get(e, -9) > S_['AGAINST'][3].get(e, 9) for e in S_['ALIGN'][3]) >= 4
                        p2 = all(S_['TAG'][2][h] > S_['ALIGN no tag'][2][h] for h in ('train', 'test')) and sum(S_['TAG'][3].get(e, -9) > S_['ALIGN no tag'][3].get(e, 9) for e in S_['TAG'][3]) >= 4
                        win = 'TAG' if p2 else ('ALIGN' if p1 else None)
                        p3 = win is not None and S_[win][0] > 0 and S_[win][1] >= 3 and all(S_[win][2][h] > 0 for h in ('train', 'test'))
                        cell = lambda k: f"{k} {S_[k][4]} {S_[k][5]:.0%} {S_[k][0]:+.2f}(t{S_[k][1]:+.1f}) {S_[k][2]['train']:+.2f}/{S_[k][2]['test']:+.2f} {S_[k][6]:+.2%}"
                        verdict = (' <- PASS ' + win if (sd == 1 and p3) else (' (1)' if p1 else '') + (' (2)' if p2 else ''))
                        print(f"      {hn:2s} EMA{ne}: " + ' | '.join(cell(k) for k in ('ALIGN', 'AGAINST', 'TAG', 'ALIGN no tag')) + verdict)
if __name__ == '__main__':
    {'build': build, 'report': report}[sys.argv[1]]()
