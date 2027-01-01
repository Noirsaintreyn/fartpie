"""962 (declared in IDEOLOGY before results): shorts on distressed names below the daily EMA200 with a bear flip. (A) 57 large caps 5m; (B) Yahoo daily 5y broad universe.
Run from the repo root:  python xs/report_962_distressed_shorts.py buildA|buildB|report"""
import sys, glob, os, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from multiprocessing import Pool
import report_954_htf_rej_ltf as M, report_957_stock_5m as S
SEEDS = 4; PA = '/home/claude/data938/d962A'; OUTA = '/home/claude/data938/d962A.pkl'; OUTB = '/home/claude/data938/d962B.pkl'
def flags(D):
    c = D.close; ema = c.ewm(span=200, adjust=False).mean(); hi = c.rolling(252, min_periods=200).max(); mom = c.shift(21) / c.shift(252) - 1
    below = (c < ema); dist = below & ((mom <= -.30) | (c / hi - 1 <= -.40)); return below.values, dist.values, (mom.values, (c / hi - 1).values)
def runA(L, tk, src, seed):
    o, h, l, c = (L[k].values.astype(float) for k in ('open', 'high', 'low', 'close')); n = len(L)
    HT = M.htf_frames(L, ('1h', '4h', 'D')); rgL, lvL, atL, flL = M.vec(L); fi = [i for i, _ in flL]; nxt = {fi[k]: fi[k + 1] for k in range(len(fi) - 1)}
    X = HT['4h']; rg4 = M.vec(X)[0]; pos4 = np.searchsorted(X.index.values, L.index.values, side='right') - 1; K = len(X); last4 = np.searchsorted(pos4, np.arange(K), side='right') - 1; c4 = X.close.values
    D = HT['D']; below, dist, _ = flags(D); posD = np.searchsorted(D.index.values, L.index.values, side='right') - 1; rows = []
    for j, s in flL:
        if s != -1 or j < 300 or j >= n - 1 or not np.isfinite(atL[j]) or atL[j] <= 0: continue
        m = posD[j]
        if m < 1: continue
        d = s * (c[j] - lvL[j]) + 0.35 * atL[j]
        if d <= 0: continue
        j2 = nxt.get(j, n - 1); q0 = pos4[j]
        if q0 >= 1 and rg4[q0 - 1] == s: qa = q0 - 1; a_end = j
        else:
            qa = next((q for q in range(q0, K) if rg4[q] == s), None); a_end = last4[qa] if qa is not None else n
        if j < j2 <= a_end: e, px = j2, c[j2]
        else:
            q2 = next((q for q in range(qa + 1, K) if rg4[q] != s), None) if qa is not None else None
            e, px = (n - 1, c[n - 1]) if q2 is None else (max(last4[q2], j), c4[q2])
        rows.append(dict(tk=tk, src=src, seed=seed, t=L.index[j], R_L=s * (c[j2] - c[j]) / d, ret_L=s * (c[j2] / c[j] - 1), R_4h=s * (px - c[j]) / d, ret_4h=s * (px / c[j] - 1),
                         below=bool(below[m - 1]), dist=bool(dist[m - 1])))
    return rows
def jobA(f):
    tk = f.split('/')[-1].split('_')[0]; rng = np.random.default_rng(sum(ord(ch) * 73 ** k for k, ch in enumerate(tk)) % 2**32); rows = []
    try:
        base = S.load(f)
        for sd in range(SEEDS + 1):
            Z = base if sd == 0 else M.MC.mirror(base, rng); S._cache.clear(); rows += runA(Z, tk, 'real' if sd == 0 else 'null', sd)
    except Exception:
        import traceback; print(tk, traceback.format_exc()[-300:], flush=True)
    D = pd.DataFrame(rows); out = f'{PA}/{tk}.pkl'; D.to_pickle(out); return out
def runB(D, tk, src, seed):
    rg, lv, at, fl = M.vec(D); c = D.close.values; n = len(D); below, dist, (mom, dd) = flags(D); rows = []
    for k, (i, s) in enumerate(fl):
        if s != -1 or i < 210 or not np.isfinite(at[i]) or at[i] <= 0: continue
        j = fl[k + 1][0] if k + 1 < len(fl) else n - 1; d = s * (c[i] - lv[i]) + .35 * at[i]
        if d <= 0: continue
        rows.append(dict(tk=tk, src=src, seed=seed, t=D.index[i], R=s * (c[j] - c[i]) / d, ret=s * (c[j] / c[i] - 1), hold=j - i, open=k + 1 >= len(fl), below=bool(below[i]), dist=bool(dist[i]), mom=mom[i], dd=dd[i]))
    return rows
def buildA():
    os.makedirs(PA, exist_ok=True); files = [f for f in sorted(glob.glob(S.LSE + '*_5m_2018-01-01_2026-09-*.parquet')) if not f.split('/')[-1].startswith('HON')]
    with Pool(2, maxtasksperchild=1) as p: res = p.map(jobA, files, chunksize=1)
    E = pd.concat([pd.read_pickle(x) for x in res], ignore_index=True); E.to_pickle(OUTA); print(len(E), E[E.src == 'real'].dist.mean())
def buildB():
    import report_946_oos_universe as O
    names = sorted(set(open('/home/claude/data931/universe2.txt').read().split()) | set(open('/home/claude/data958/names.txt').read().split()))
    names = [t for t in names if t not in {'GLD', 'IWM', 'QQQ', 'SLV', 'SMH', 'SOXX', 'TLT', 'XLK', 'SPY', 'BTCUSD'}]; rows = []
    for tk in names:
        p = f'/home/claude/data938/raw/{tk}_1d.json'
        if not os.path.exists(p): continue
        try: D = O.yj(p, True)
        except Exception: continue
        if len(D) < 400: continue
        rng = np.random.default_rng(sum(ord(ch) * 79 ** k for k, ch in enumerate(tk)) % 2**32); rows += runB(D, tk, 'real', 0)
        for sd in range(1, SEEDS + 1): rows += runB(M.MC.mirror(D, rng), tk, 'null', sd)
    E = pd.DataFrame(rows); E.to_pickle(OUTB); print(len(E), E.tk.nunique(), 'names', E[E.src == 'real'].dist.mean())
def report():
    def wt(a, b): a, b = a.dropna(), b.dropna(); return (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b)) if len(a) > 2 and len(b) > 2 else np.nan
    A = pd.read_pickle(OUTA); A['yr'] = A.t.dt.year; A['half'] = np.where(A.yr.between(2019, 2021), 'train', 'test')
    print('962 SHORTS ON DISTRESSED NAMES (below the daily EMA200 and 12-1 <= -30% or drawdown >= 40%).')
    print(f"\n(A) 57 large caps, 5m bear flips, 2018-2026. Distressed share of real short flips: {A[A.src == 'real'].dist.mean():.1%}. cells: n | win | real-minus-noise R (t) | train / test | mean return | by year real-minus-noise R")
    resA = {}
    for ex in ('L', '4h'):
        col = f'R_{ex}'; A[col] = A[col].clip(-10, 10); print(f'  -- exit {"5m vector" if ex == "L" else "ladder to 4h"}')
        for nm, g in (('ALL shorts', A), ('BELOW-ONLY', A[A.below & ~A.dist]), ('DISTRESSED', A[A.dist]), ('above EMA200', A[~A.below])):
            a, b = g[g.src == 'real'], g[g.src == 'null']; d = a[col].mean() - b[col].mean(); t = wt(a[col], b[col])
            hv = {h: a[a.half == h][col].mean() - b[b.half == h][col].mean() for h in ('train', 'test')}; resA[(ex, nm)] = (d, t, hv)
            ys = ' '.join(f"{y % 100:02d} {a[a.yr == y][col].mean() - b[b.yr == y][col].mean():+.2f}({(a.yr == y).sum()})" for y in sorted(a.yr.unique()))
            print(f"     {nm:13s} n {len(a):6d} | win {(a[col] > 0).mean():.0%} | {d:+.2f} (t {t:+.1f}) | {hv['train']:+.2f} / {hv['test']:+.2f} | ret {a[f'ret_{ex}'].mean():+.3%} | {ys}")
        d, t, hv = resA[(ex, 'DISTRESSED')]; ok = d > 0 and t >= 3 and all(v > 0 for v in hv.values()) and d > resA[(ex, 'BELOW-ONLY')][0] and d > resA[(ex, 'ALL shorts')][0]
        print(f"     -> PASS(A, {ex}): {'PASS' if ok else 'FAIL'}")
    B = pd.read_pickle(OUTB); B['yr'] = B.t.dt.year; B['R'] = B.R.clip(-10, 10)
    print(f"\n(B) broad universe ({B.tk.nunique()} stocks), Yahoo daily, daily bear flips held to the daily vector exit, flips {B[B.src == 'real'].t.min():%Y-%m} to {B[B.src == 'real'].t.max():%Y-%m}. Distressed share: {B[B.src == 'real'].dist.mean():.0%}")
    resB = {}
    for nm, g in (('ALL shorts', B), ('BELOW-ONLY', B[B.below & ~B.dist]), ('DISTRESSED', B[B.dist]), ('above EMA200', B[~B.below])):
        a, b = g[g.src == 'real'], g[g.src == 'null']; d = a.R.mean() - b.R.mean(); t = wt(a.R, b.R); yv = {y: a[a.yr == y].R.mean() - b[b.yr == y].R.mean() for y in (2023, 2024, 2025, 2026)}; resB[nm] = (d, t, yv)
        print(f"     {nm:13s} n {len(a):5d} | win {(a.R > 0).mean():.0%} | {d:+.2f} (t {t:+.1f}) | median return {a.ret.median():+.1%} mean {a.ret.mean():+.1%} | median hold {a.hold.median():.0f}d | by year " + ' '.join(f"{y % 100} {v:+.2f}" for y, v in yv.items()))
    d, t, yv = resB['DISTRESSED']; ok = d > 0 and t >= 2 and sum(v > 0 for v in yv.values()) >= 3 and d > resB['BELOW-ONLY'][0] and d > resB['ALL shorts'][0]
    print(f"     -> PASS(B): {'PASS' if ok else 'FAIL'}")
    a = B[(B.src == 'real') & B.dist]; print('     distressed shorts by depth (real): ' + ' | '.join(f"{lab} n {len(q)} win {(q.R > 0).mean():.0%} R {q.R.mean():+.2f}" for lab, q in (('12-1 <= -50%', a[a.mom <= -.5]), ('-50% to -30%', a[(a.mom > -.5) & (a.mom <= -.3)]), ('drawdown only', a[a.mom > -.3]))))
if __name__ == '__main__':
    {'buildA': buildA, 'buildB': buildB, 'report': report}[sys.argv[1]]()
