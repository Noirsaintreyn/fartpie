"""963 (stop-out variants) and 964 (multi-timeframe tree), declared in IDEOLOGY before results. 57 stocks, LSE 5m, 5m LONG flips.
Run from the repo root:  python xs/report_963_964_mtf.py build|report"""
import sys, glob, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from multiprocessing import Pool
import report_954_htf_rej_ltf as M, report_957_stock_5m as S
SEEDS = 4; PARTS = '/home/claude/data938/m963parts'; OUT = '/home/claude/data938/m963.pkl'; TFS = ('15m', '1h', '4h', 'D', 'W')
def run_one(L, tk, src, seed):
    o, h, l, c = (L[k].values.astype(float) for k in ('open', 'high', 'low', 'close')); n = len(L); idx = L.index
    HT = M.htf_frames(L, ('1h', '4h', 'D', 'W')); HT['15m'] = S.agg(L, 15); rgL, lvL, atL, flL = M.vec(L); fi = [i for i, _ in flL]; nxt = {fi[k]: fi[k + 1] for k in range(len(fi) - 1)}
    T = {}
    for tf in TFS:
        X = HT[tf]; rg, lv, at, fl = M.vec(X); pos = np.searchsorted(X.index.values, idx.values, side='right') - 1; K = len(X)
        last = np.searchsorted(pos, np.arange(K), side='right') - 1; flipidx = np.array([i for i, _ in fl]) if fl else np.array([0])
        since = np.full(K, np.nan)
        for k in range(K):
            p = np.searchsorted(flipidx, k, side='right') - 1; since[k] = k - flipidx[p] if p >= 0 else np.nan
        cmin = pd.Series(l).groupby(pos).cummin().values
        ema = {ne: X.close.ewm(span=ne, adjust=False).mean().values for ne in (100, 200)}
        T[tf] = dict(rg=rg, lv=lv, at=at, pos=pos, last=last, close=X.close.values, K=K, since=since, cmin=cmin, ema=ema)
    D = HT['D'].close; mom = (D.shift(21) / D.shift(252) - 1).values
    def line_at5(tf):         # flip line of the last completed bar of tf, for a long, at every 5m bar (nan if that tf is not bull)
        t = T[tf]; p = t['pos'] - 1; ok = p >= 0; pp = np.clip(p, 0, None); ln = t['lv'][pp] - .35 * t['at'][pp]; return np.where(ok & (t['rg'][pp] == 1), ln, np.nan)
    ln4, ln1 = line_at5('4h'), line_at5('1h')
    def align_end(tf, j):     # 5m index at which tf is (or becomes) aligned bull, and the tf bar index of that alignment
        t = T[tf]; q0 = t['pos'][j]
        if q0 >= 1 and t['rg'][q0 - 1] == 1: return j, q0 - 1
        qa = next((q for q in range(q0, t['K']) if t['rg'][q] == 1), None); return (t['last'][qa], qa) if qa is not None else (n, None)
    def vec_exit(tf, qa, j):
        t = T[tf]
        if qa is None: return n - 1, c[n - 1]
        q2 = next((q for q in range(qa + 1, t['K']) if t['rg'][q] != 1), None)
        return (n - 1, c[n - 1]) if q2 is None else (max(t['last'][q2], j), t['close'][q2])
    rows = []
    for j, s in flL:
        if s != 1 or j < 600 or j >= n - 1 or not np.isfinite(atL[j]) or atL[j] <= 0: continue
        d = c[j] - lvL[j] + .35 * atL[j]
        if d <= 0: continue
        j2 = nxt.get(j, n - 1); ex = {}
        a4, q4 = align_end('4h', j); a1, q1 = align_end('1h', j)
        # X1: ladder to 4h
        if j < j2 <= a4: e1, p1 = j2, c[j2]
        else: e1, p1 = vec_exit('4h', q4, j)
        ex['X1'] = (e1, p1)
        # X2: after 4h alignment, first 5m close below the 4h flip line
        if j < j2 <= a4: ex['X2'] = (j2, c[j2])
        else:
            st = max(j, a4) + 1; seg = c[st:e1 + 1] < ln4[st:e1 + 1]; k = np.argmax(seg) if seg.any() else -1
            ex['X2'] = (st + k, c[st + k]) if k >= 0 else (e1, p1)
        # X3: ladder to 1h
        if j < j2 <= a1: ex['X3'] = (j2, c[j2])
        else: ex['X3'] = vec_exit('1h', q1, j)
        # X4: X1, plus a 5m close below the 1h flip line once the 1h is aligned
        e4, p4 = e1, p1
        if not (j < j2 <= a4):
            st = max(j, a1) + 1
            if st <= e1:
                seg = c[st:e1 + 1] < ln1[st:e1 + 1]; k = np.argmax(seg) if seg.any() else -1
                if k >= 0: e4, p4 = st + k, c[st + k]
        ex['X4'] = (e4, p4)
        r = dict(tk=tk, src=src, seed=seed, t=idx[j], stop_atr=d / atL[j], flipbar=(h[j] - l[j]) / atL[j], atrp=atL[j] / c[j], tod=idx[j].hour * 60 + idx[j].minute)
        for x, (e, px) in ex.items():
            r[f'R_{x}'] = (px - c[j]) / d; r[f'ret_{x}'] = px / c[j] - 1; r[f'mae_{x}'] = (l[j + 1:e + 1].min() / c[j] - 1) if e > j else 0.0; r[f'hold_{x}'] = e - j
        for tf in TFS:
            t = T[tf]; m = t['pos'][j]
            if m < 1: continue
            p = m - 1; at = t['at'][p]
            r[f'rg_{tf}'] = t['rg'][p]; r[f'dl_{tf}'] = (c[j] - (t['lv'][p] - t['rg'][p] * .35 * at)) / at if at > 0 else np.nan; r[f'since_{tf}'] = np.log1p(t['since'][p])
            if tf in ('1h', '4h', 'D'):
                for ne in (100, 200): r[f'ema{ne}_{tf}'] = (c[j] - t['ema'][ne][p]) / at if at > 0 else np.nan
            if tf in ('1h', '4h', 'D', 'W'): r[f'tag_{tf}'] = float(t['rg'][p] == 1 and t['cmin'][j] <= t['lv'][p] + .25 * at)
        dm = T['D']['pos'][j] - 1; r['mom12'] = mom[dm] if dm >= 0 else np.nan
        rows.append(r)
    return rows
def job(f):
    tk = f.split('/')[-1].split('_')[0]; rng = np.random.default_rng(sum(ord(ch) * 83 ** k for k, ch in enumerate(tk)) % 2**32); rows = []
    try:
        base = S.load(f)
        for sd in range(SEEDS + 1):
            Z = base if sd == 0 else M.MC.mirror(base, rng); S._cache.clear(); rows += run_one(Z, tk, 'real' if sd == 0 else 'null', sd)
    except Exception:
        import traceback; print(tk, traceback.format_exc()[-400:], flush=True)
    D = pd.DataFrame(rows)
    for col in D.columns:
        if D[col].dtype == 'float64': D[col] = D[col].astype('float32')
    out = f'{PARTS}/{tk}.pkl'; D.to_pickle(out); return out
def build():
    os.makedirs(PARTS, exist_ok=True); files = [f for f in sorted(glob.glob(S.LSE + '*_5m_2018-01-01_2026-09-*.parquet')) if not f.split('/')[-1].startswith('HON')]
    with Pool(2, maxtasksperchild=1) as p: res = p.map(job, files, chunksize=1)
    E = pd.concat([pd.read_pickle(x) for x in res], ignore_index=True); E.to_pickle(OUT); print(len(E), E[E.src == 'real'].shape)
if __name__ == '__main__':
    {'build': build}[sys.argv[1]]()
