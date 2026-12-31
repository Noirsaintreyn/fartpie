"""956 (declared in IDEOLOGY before results): 1h / 4h rejections with 5m entries, exits L / 15m ladder / 1h ladder / HTF. QQQ + SPY (LSE 5m, 20 seeds) and Yahoo 5m stocks (4 seeds).
Run from the repo root:  python xs/report_956_1h4h_5m.py build|report"""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from multiprocessing import Pool
import report_954_htf_rej_ltf as M, report_955_index_5m as X
OUT = '/home/claude/data938/r956.pkl'; COLS = ['grp', 'tk', 'src', 'seed', 'htf', 'arm', 'side', 't', 'R', 'peak', 'ret', 'bars']
def frames(L):
    mm = L.index.hour * 60 + L.index.minute; HT = M.htf_frames(L, ('1h', '4h')); HT['15m'] = L.groupby(L.index.normalize() + pd.to_timedelta(mm // 15 * 15, unit='m')).agg(M.AGG); return HT
def ladders(L, HT, tk, src, seed):
    o, h, l, c = (L[k].values.astype(float) for k in ('open', 'high', 'low', 'close')); n = len(L)
    rgL, lvL, atL, flL = M.vec(L); fi = np.array([i for i, _ in flL]); fs = np.array([s for _, s in flL]); nxt = {fi[k]: fi[k + 1] for k in range(len(fi) - 1)}
    mids = {}
    for mn in ('15m', '1h'):
        Xm = HT[mn]; rg = M.vec(Xm)[0]; pos = np.searchsorted(Xm.index.values, L.index.values, side='right') - 1; K = len(Xm)
        mids[mn] = (rg, pos, np.searchsorted(pos, np.arange(K), side='right') - 1, Xm.close.values, K)
    def trade(j, s, mn):
        if not np.isfinite(atL[j]) or atL[j] <= 0 or j >= n - 1: return None
        d = s * (c[j] - lvL[j]) + 0.35 * atL[j]
        if d <= 0: return None
        rg, pos, last_l, mc, K = mids[mn]; q0 = pos[j]
        if q0 >= 1 and rg[q0 - 1] == s: qa = q0 - 1; a_end = j
        else:
            qa = next((q for q in range(q0, K) if rg[q] == s), None); a_end = last_l[qa] if qa is not None else n
        j2 = nxt.get(j, n - 1)
        if j < j2 <= a_end: e, px = j2, c[j2]
        else:
            q2 = next((q for q in range(qa + 1, K) if rg[q] != s), None) if qa is not None else None
            e, px = (n - 1, c[n - 1]) if q2 is None else (max(last_l[q2], j), mc[q2])
        pk = ((h[j + 1:e + 1].max() - c[j]) if s == 1 else (c[j] - l[j + 1:e + 1].min())) / d if e > j else 0.0
        return s * (px - c[j]) / d, pk, s * (px / c[j] - 1), e - j
    out = []
    for hn, mlist in (('1h', ('15m',)), ('4h', ('15m', '1h'))):
        H = HT[hn]; rg, lv, at, _ = M.vec(H); hh, hl, hc = H.high.values, H.low.values, H.close.values; K = len(H)
        pos = np.searchsorted(H.index.values, L.index.values, side='right') - 1
        cmin = pd.Series(l).groupby(pos).cummin().values; cmax = pd.Series(h).groupby(pos).cummax().values; rej_next = {}
        for k in range(1, K - 1):
            for s in (1, -1):
                if rg[k - 1] == s and rg[k] == s and np.isfinite(lv[k - 1]) and np.isfinite(at[k - 1]):
                    tag = (hl[k] <= lv[k - 1] + .25 * at[k - 1]) if s == 1 else (hh[k] >= lv[k - 1] - .25 * at[k - 1]); hold = (hc[k] > lv[k - 1]) if s == 1 else (hc[k] < lv[k - 1])
                    if tag and hold: rej_next[(k + 1, s)] = True
        d1, d2 = set(), set()
        for j, s in zip(fi, fs):
            m = pos[j]
            if m < 1 or rg[m - 1] != s or not np.isfinite(lv[m - 1]) or not np.isfinite(at[m - 1]): continue
            labs = ['B0']
            if rej_next.get((m, s)) and (m, s) not in d1: d1.add((m, s)); labs.append('E1')
            if (m, s) not in d2:
                Lv, A = lv[m - 1], at[m - 1]; line = Lv - s * .35 * A
                if ((cmin[j] <= Lv + .25 * A) if s == 1 else (cmax[j] >= Lv - .25 * A)) and ((c[j] > line) if s == 1 else (c[j] < line)): d2.add((m, s)); labs.append('E2')
            for mn in mlist:
                r = trade(j, s, mn)
                if r:
                    for lab in labs: out.append((tk, src, seed, hn, f'{lab}-{mn}', s, L.index[j]) + r)
    return out
def run_L(L, grp, tk, seeds, rng):
    rows = []
    for sd in range(seeds + 1):
        Z = L if sd == 0 else M.MC.mirror(L, rng); src = 'real' if sd == 0 else 'null'; HT = frames(Z)
        rows += [(grp,) + r for r in M.arms(Z, {k: HT[k] for k in ('1h', '4h')}, tk, src, sd)] + [(grp,) + r for r in ladders(Z, HT, tk, src, sd)]
    return rows
def job_idx(args):
    sym, seed = args; L = X.load(sym)
    if seed == 0: return run_L(L, sym, sym, 0, None)
    Z = M.MC.mirror(L, np.random.default_rng(2000 * seed + (7 if sym == 'QQQ' else 11))); HT = frames(Z)
    return [(sym,) + r for r in M.arms(Z, {k: HT[k] for k in ('1h', '4h')}, sym, 'null', seed)] + [(sym,) + r for r in ladders(Z, HT, sym, 'null', seed)]
def job_yh(tk):
    L = M.ybars(tk, '5m')
    if L is None or len(L) < 2000: return []
    L = L[(L[['open', 'high', 'low', 'close']] > 0).all(axis=1)]
    try: return run_L(L, 'STOCKS', tk, 4, np.random.default_rng(sum(ord(ch) * 59 ** k for k, ch in enumerate(tk)) % 2**32))
    except Exception as e: print(tk, repr(e)[:200], flush=True); return []
def build():
    with Pool(2) as p:
        a = p.map(job_idx, [(s, k) for s in ('QQQ', 'SPY') for k in range(21)]); b = p.map(job_yh, open('/home/claude/data954/names.txt').read().split())
    E = pd.DataFrame([r for x in a + b for r in x], columns=COLS); E.to_pickle(OUT); print(len(E), E[E.src == 'real'].groupby('grp').size().to_dict())
def report():
    E = pd.read_pickle(OUT); E['R'] = E.R.clip(-10, 10); E['WIN'] = (E.R > 0).astype(float); E['yr'] = E.t.dt.year; E['half'] = np.where(E.yr.between(2019, 2021), 'train', 'test')
    def wt(a, b): a, b = a.dropna(), b.dropna(); return (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b)) if len(a) > 2 and len(b) > 2 else np.nan
    print('956: 1h / 4h rejections with 5m entries. Real vs mirror noise (QQQ / SPY 20 seeds, stocks 4 seeds). R vs the arm\'s stop (5m stop for 5m-entry arms, HTF line for H / B1), clipped +-10.')
    print('cells: n | WIN real/noise | R real/noise (diff, t) | [QQQ: diff train / test] | mean return | median hold (days, 78 5m bars = 1 day)')
    ARMS = {'1h': ['B1', 'B0', 'E1L', 'E2L', 'B0-15m', 'E1-15m', 'E2-15m', 'E1H', 'E2H'], '4h': ['B1', 'B0', 'E1L', 'E2L', 'B0-15m', 'E1-15m', 'E2-15m', 'B0-1h', 'E1-1h', 'E2-1h', 'E1H', 'E2H']}
    S = {}
    for grp in ('QQQ', 'SPY', 'STOCKS'):
        for sd, lab in ((1, 'LONGS'), (-1, 'SHORTS')):
            print(f'\n  ===== {grp} {lab}')
            for hn in ('1h', '4h'):
                for arm in ARMS[hn]:
                    g = E[(E.grp == grp) & (E.htf == hn) & (E.arm == arm) & (E.side == sd)]; a, b = g[g.src == 'real'], g[g.src == 'null']
                    if len(a) < 10: print(f"     {hn} {arm:7s} n {len(a)} too few"); continue
                    per = {'QQQ': ('train', 'test'), 'SPY': ('test',), 'STOCKS': ('test',)}[grp]
                    hv = {h: a[a.half == h].R.mean() - b[b.half == h].R.mean() for h in per}; rt = {h: a[a.half == h].ret.mean() for h in per}
                    d = a.R.mean() - b.R.mean(); t = wt(a.R, b.R); S[(grp, sd, hn, arm)] = dict(d=d, t=t, hv=hv, rt=rt)
                    extra = f" | {hv['train']:+.2f} / {hv['test']:+.2f}" if grp == 'QQQ' else ''
                    print(f"     {hn} {arm:7s} n {len(a):5d} | WIN {a.WIN.mean():.0%}/{b.WIN.mean():.0%} | R {a.R.mean():+.2f}/{b.R.mean():+.2f} ({d:+.2f}, t {t:+.1f}){extra} | ret {a.ret.mean():+.2%} | hold {(a.bars / 78).median():.1f}d")
    print('\n  VERDICTS (longs): real edge in every period | beats B1 (rejection close)')
    for hn in ('1h', '4h'):
        for arm in ARMS[hn]:
            if arm in ('B1',) or arm.startswith('B0'): continue
            ok_e = []; ok_b = []
            for grp in ('QQQ', 'SPY', 'STOCKS'):
                v = S.get((grp, 1, hn, arm)); b1 = S.get((grp, 1, hn, 'B1'))
                if v is None: ok_e.append(False); ok_b.append(False); continue
                ok_e.append(v['d'] > 0 and v['t'] >= 2 and all(x > 0 for x in v['hv'].values()))
                ok_b.append(b1 is not None and all(v['hv'][h] > b1['hv'][h] and v['rt'][h] > b1['rt'][h] for h in v['hv']))
            print(f"   {hn} {arm:7s} edge QQQ/SPY/stocks: {'/'.join('Y' if x else 'n' for x in ok_e)} -> {'PASS' if all(ok_e) else 'fail'} | beats B1: {'/'.join('Y' if x else 'n' for x in ok_b)}")
if __name__ == '__main__':
    {'build': build, 'report': report}[sys.argv[1]]()
