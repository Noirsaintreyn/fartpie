"""966 / 967 build (declared in IDEOLOGY before results). Long flips on a lower timeframe (5m or 1m) with higher-timeframe features from 5m bars,
exits X1 (4h ladder) and X2 (first 5m close below the 4h line), peak / return / hold, and (5m only) the expected-move channel's inputs.
Run from the repo root:  python xs/build_966_967.py b5 | b1"""
import sys, glob, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from multiprocessing import Pool
import report_954_htf_rej_ltf as M, report_957_stock_5m as S
TFS = ('15m', '1h', '4h', 'D', 'W'); P5 = '/home/claude/data938/b967parts'; P1 = '/home/claude/data938/b966parts'
OUT5 = '/home/claude/data938/b967.pkl'; OUT1 = '/home/claude/data938/b966_1m.pkl'; NS = np.timedelta64(1, 'm').astype('timedelta64[ns]').astype(np.int64)

def daily_feats(z):          # expmove.daily_feats, verbatim formulas
    c, h, l, v = z.close, z.high, z.low, z.volume.astype(float); pc = c.shift()
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1); atr = tr.ewm(alpha=1 / 14, adjust=False).mean(); r2 = np.log(c / pc) ** 2
    return pd.DataFrame(dict(ATRP=atr / c, RVd=r2, RVw=r2.rolling(5).mean(), RVm=r2.rolling(22).mean(), D20=np.log(c / c.rolling(20).mean()), D50=np.log(c / c.rolling(50).mean()),
                             D200=np.log(c / c.rolling(200).mean()), R5=np.log(c / c.shift(5)), R20=np.log(c / c.shift(20)), LPX=np.log(c), LDV=np.log((c * v).rolling(20).median()),
                             DATR=tr.rolling(14).mean()), index=z.index)

_SPY = {}
def spy():
    if 'ct' not in _SPY:
        a = S.load(glob.glob(S.LSE + 'SPY_15m_*.parquet')[0]); b = S.load(glob.glob(S.LSE + 'SPY_5m_*.parquet')[0])
        a = a[a.index < '2021-01-01']; b = b[b.index >= '2021-01-01']; parts = []
        for x, m in ((a, 15), (b, 5)):
            d = x.index.normalize(); op = x.groupby(d).open.transform('first')
            parts.append(pd.DataFrame(dict(ct=(x.index + pd.Timedelta(minutes=m)).values.astype(np.int64), c=x.close.values, op=op.values, day=d.values.astype(np.int64))))
        z = pd.concat(parts).sort_values('ct'); _SPY.update(ct=z.ct.values, c=z.c.values, op=z.op.values, day=z.day.values)
    return _SPY

def run_ltf(L5, LX, tk, ltf, overlay, HT=None):
    lm = {'5m': 5, '1m': 1, '15m': 15}[ltf]; o, h, l, c = (LX[k].values.astype(float) for k in ('open', 'high', 'low', 'close')); v = LX.volume.values.astype(float)
    n = len(LX); idx = LX.index; ti = idx.values.astype(np.int64); tc = ti + lm * NS
    if HT is None: HT = M.htf_frames(L5, ('1h', '4h', 'D', 'W')); HT['15m'] = S.agg(L5, 15)
    rgL, lvL, atL, flL = M.vec(LX); fi = [i for i, _ in flL]; nxt = {fi[k]: fi[k + 1] for k in range(len(fi) - 1)}
    T = {}
    for tf in TFS:
        X = HT[tf]; rg, lv, at, fl = M.vec(X); pos = np.searchsorted(X.index.values, idx.values, side='right') - 1; K = len(X)
        last = np.searchsorted(pos, np.arange(K), side='right') - 1; fidx = np.array([i for i, _ in fl]) if fl else np.array([0])
        pf = np.searchsorted(fidx, np.arange(K), side='right') - 1; since = np.where(pf >= 0, np.arange(K) - fidx[np.clip(pf, 0, None)], np.nan)
        rstart = np.where(pf >= 0, X.index.values[fidx[np.clip(pf, 0, None)]].astype(np.int64), -1)        # start time of the bar that began the current regime
        cmin = pd.Series(l).groupby(pos).cummin().values; ema = {ne: X.close.ewm(span=ne, adjust=False).mean().values for ne in (100, 200)}
        T[tf] = dict(rg=rg, lv=lv, at=at, pos=pos, last=last, close=X.close.values, K=K, since=since, cmin=cmin, ema=ema, rstart=rstart)
    Dd = HT['D']; mom = (Dd.close.shift(21) / Dd.close.shift(252) - 1).values
    # 5m series for X2 (first 5m close below the 4h line)
    X4 = HT['4h']; rg4, lv4, at4, _ = M.vec(X4); t5 = L5.index.values.astype(np.int64); c5 = L5.close.values.astype(float)
    p4 = np.searchsorted(X4.index.values, L5.index.values, side='right') - 2; pp = np.clip(p4, 0, None); ln4_5 = np.where((p4 >= 0) & (rg4[pp] == 1), lv4[pp] - .35 * at4[pp], np.nan)
    def align_end(tf, j):
        t = T[tf]; q0 = t['pos'][j]
        if q0 >= 1 and t['rg'][q0 - 1] == 1: return j, q0 - 1
        qa = next((q for q in range(max(q0, 0), t['K']) if t['rg'][q] == 1), None); return (t['last'][qa], qa) if qa is not None else (n, None)
    def vec_exit(tf, qa, j):
        t = T[tf]
        if qa is None: return n - 1
        q2 = next((q for q in range(qa + 1, t['K']) if t['rg'][q] != 1), None)
        if q2 is None or t['last'][q2] < 0: return n - 1
        return max(t['last'][q2], j)
    if overlay:
        DF = daily_feats(Dd); DFv = DF.values; dcols = list(DF.columns); dl_, dh_, dv_ = Dd.low.values, Dd.high.values, Dd.volume.values.astype(float); prof = {}
        pc = np.r_[np.nan, c[:-1]]; tr = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1); iatr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().values
        vm = pd.Series(v).rolling(20).median().shift(1).values; tp = (h + l + c) / 3; cpv = np.cumsum(tp * v); cv = np.cumsum(v)
        day = idx.normalize().values.astype(np.int64); dstart = np.searchsorted(day, day, side='left'); dopen = o[dstart]; SP = spy()
        def vw(a, j):
            if a < 0 or a > j: return np.nan
            num = cpv[j] - (cpv[a - 1] if a > 0 else 0); den = cv[j] - (cv[a - 1] if a > 0 else 0); return num / den if den > 0 else np.nan
        def overhead(dk, px):
            if dk < 59: return np.nan
            if dk not in prof:
                lo, hi, vv = dl_[dk - 59:dk + 1], dh_[dk - 59:dk + 1], dv_[dk - 59:dk + 1]; a, b = np.nanmin(lo), np.nanmax(hi); p = np.zeros(40)
                if b > a:
                    e = np.linspace(a, b, 41); i0 = np.clip(np.searchsorted(e, lo) - 1, 0, 39); i1 = np.clip(np.searchsorted(e, hi) - 1, 0, 39)
                    for x0, x1, w in zip(i0, i1, vv): p[x0:x1 + 1] += w / (x1 - x0 + 1)
                prof[dk] = (a, b, p / p.sum() if p.sum() > 0 else None)
            a, b, p = prof[dk]
            if p is None: return np.nan
            e = np.linspace(a, b, 41); mid = (e[:-1] + e[1:]) / 2; return float(p[mid > px].sum())
    rows = []
    for j, s in flL:
        if s != 1 or j < 600 or j >= n - 1 or not np.isfinite(atL[j]) or atL[j] <= 0: continue
        d = c[j] - lvL[j] + .35 * atL[j]
        if d <= 0: continue
        j2 = nxt.get(j, n - 1); a4, q4 = align_end('4h', j)
        e1 = j2 if j < j2 <= a4 else vec_exit('4h', q4, j)
        if j < j2 <= a4: e2 = j2
        else:                                                              # first 5m close below the 4h line after entry / alignment, up to the X1 exit
            st = max(tc[j], tc[min(a4, n - 1)] if a4 > j else tc[j]); lo5 = np.searchsorted(t5, st - 5 * NS, side='right'); hi5 = np.searchsorted(t5, tc[e1] - 5 * NS, side='right')
            seg = c5[lo5:hi5] < ln4_5[lo5:hi5]; k = np.argmax(seg) if seg.any() else -1
            e2 = e1 if k < 0 else min(max(np.searchsorted(ti, t5[lo5 + k] + 5 * NS - lm * NS, side='right') - 1, j + 1), e1)
            px2 = c5[lo5 + k] if k >= 0 else c[e1]
        r = dict(tk=tk, ltf=ltf, t=idx[j], c=c[j], stop_atr=d / atL[j], flipbar=(h[j] - l[j]) / atL[j], atrp=atL[j] / c[j], tod=idx[j].hour * 60 + idx[j].minute)
        for x, e, px in (('X1', e1, c[e1]), ('X2', e2, c[e2] if (j < j2 <= a4) else px2)):
            r[f'ret_{x}'] = px / c[j] - 1; r[f'peak_{x}'] = (h[j + 1:e + 1].max() / c[j] - 1) if e > j else 0.0; r[f'mae_{x}'] = (l[j + 1:e + 1].min() / c[j] - 1) if e > j else 0.0
            r[f'hold_{x}'] = (np.searchsorted(t5, tc[e] - 5 * NS, side='right') - np.searchsorted(t5, tc[j] - 5 * NS, side='right'))          # in 5m bars
        r['open_X1'] = e1 >= n - 1; r['exit_X1'] = idx[e1]; r['exit_X2'] = idx[e2]
        for tf in TFS:
            t = T[tf]; m = t['pos'][j]
            if m < 1: continue
            p = m - 1; at = t['at'][p]
            r[f'rg_{tf}'] = t['rg'][p]; r[f'dl_{tf}'] = (c[j] - (t['lv'][p] - t['rg'][p] * .35 * at)) / at if at > 0 else np.nan; r[f'since_{tf}'] = np.log1p(t['since'][p])
            if tf in ('1h', '4h', 'D'):
                for ne in (100, 200): r[f'ema{ne}_{tf}'] = (c[j] - t['ema'][ne][p]) / at if at > 0 else np.nan
            if tf in ('1h', '4h', 'D', 'W'): r[f'tag_{tf}'] = float(t['rg'][p] == 1 and t['cmin'][j] <= t['lv'][p] + .25 * at)
            if overlay:
                r[f'trig_{tf}'] = (t['lv'][p] + .35 * at) / c[j] - 1 if t['rg'][p] != 1 and at > 0 else np.nan           # distance up to that tf's bull trigger
                a0 = np.searchsorted(ti, t['rstart'][p], side='left') if t['rstart'][p] >= 0 else -1; r[f'avwap_{tf}'] = c[j] / vw(a0, j) - 1 if a0 >= 0 else np.nan
        dm = T['D']['pos'][j] - 1; r['mom12'] = mom[dm] if dm >= 0 else np.nan
        if overlay:
            r['run5'] = h[j + 1:j2 + 1].max() / c[j] - 1; r['exit5'] = idx[j2]; r['exited5'] = j in nxt
            if dm >= 0:
                for k_, nm in enumerate(dcols): r[nm] = DFv[dm, k_]
            r['FRNG'] = (h[j] - l[j]) / iatr[j] if iatr[j] > 0 else np.nan; r['FVOL'] = v[j] / vm[j] if vm[j] > 0 else np.nan
            r['HOUR'] = idx[j].hour + idx[j].minute / 60; r['DIST'] = (c[j] - lvL[j]) / atL[j]; r['IATR'] = iatr[j]
            r['vwap_sess'] = c[j] / vw(dstart[j], j) - 1; r['ovh'] = overhead(dm, c[j])
            q = np.searchsorted(SP['ct'], tc[j], side='right') - 1
            r['spy_ret'] = SP['c'][q] / SP['op'][q] - 1 if q >= 0 and SP['day'][q] == day[j] else np.nan; r['stk_open'] = c[j] - dopen[j]
            kend = min(j2, e1) - 1; stair = []
            if kend > j:
                cc = c[j + 1:kend + 1]; sm = np.maximum.accumulate(h[j + 1:e1 + 1][::-1])[::-1]; best = -np.inf
                for i_, x_ in enumerate(cc):
                    if x_ > best:
                        best = x_; kk = j + 1 + i_; stair.append((kk - j, float(x_), float(sm[kk - j]) if kk < e1 else np.nan, int(np.searchsorted(t5, tc[e1] - 5 * NS, side='right') - np.searchsorted(t5, tc[kk] - 5 * NS, side='right'))))
                        if len(stair) >= 300: break
            r['stair'] = stair
        rows.append(r)
    return rows

def shrink(D):
    for col in D.columns:
        if D[col].dtype == 'float64': D[col] = D[col].astype('float32')
    return D

def job5(f):
    tk = f.split('/')[-1].split('_')[0]
    try: L = S.load(f); S._cache.clear(); D = pd.DataFrame(run_ltf(L, L, tk, '5m', True))
    except Exception:
        import traceback; print(tk, traceback.format_exc()[-600:], flush=True); D = pd.DataFrame()
    out = f'{P5}/{tk}.pkl'; shrink(D).to_pickle(out); return out

def job1(tk):
    try:
        L5 = S.load(glob.glob(f'{S.LSE}{tk}_5m_2018-01-01_2026-09-*.parquet')[0]); L1 = S.load(glob.glob(f'{S.LSE}{tk}_1m_*.parquet')[0])
        L1 = L1[L1.index < L5.index[-1] + pd.Timedelta('5min')]; S._cache.clear(); D = pd.DataFrame(run_ltf(L5, L1, tk, '1m', False))
    except Exception:
        import traceback; print(tk, traceback.format_exc()[-600:], flush=True); D = pd.DataFrame()
    out = f'{P1}/{tk}.pkl'; shrink(D).to_pickle(out); return out

if __name__ == '__main__':
    if sys.argv[1] == 'b5':
        os.makedirs(P5, exist_ok=True); files = [f for f in sorted(glob.glob(S.LSE + '*_5m_2018-01-01_2026-09-*.parquet')) if not f.split('/')[-1].startswith('HON')]
        if len(sys.argv) > 2: files = [f for f in files if f.split('/')[-1].split('_')[0] in sys.argv[2].split(',')]
        with Pool(2, maxtasksperchild=1) as p: res = p.map(job5, files, chunksize=1)
        if len(sys.argv) == 2: E = pd.concat([pd.read_pickle(x) for x in res], ignore_index=True); E.to_pickle(OUT5); print(E.shape)
    else:
        os.makedirs(P1, exist_ok=True); names = ['AAPL', 'AMD', 'META', 'MSFT', 'NVDA', 'TSLA']
        with Pool(2, maxtasksperchild=1) as p: res = p.map(job1, names, chunksize=1)
        E = pd.concat([pd.read_pickle(x) for x in res], ignore_index=True); E.to_pickle(OUT1); print(E.shape)
