"""954d (declared in IDEOLOGY before results): D / W rejection -> earliest 15m flip -> ladder exit on the 1h or 4h vector. 54 names, mirror noise twin.
Run from the repo root:  python xs/report_954d_ladder.py build|report"""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from multiprocessing import Pool
import report_954_htf_rej_ltf as M
SEEDS = 4; OUT = '/home/claude/data938/ladder954d.pkl'; COLS = ['tk', 'src', 'seed', 'htf', 'arm', 'side', 't', 'R', 'peak', 'ret', 'bars']
def ladder(L, HT, tk, src, seed):
    o, h, l, c = (L[k].values.astype(float) for k in ('open', 'high', 'low', 'close')); n = len(L)
    rgL, lvL, atL, flL = M.vec(L); fi = np.array([i for i, _ in flL]); fs = np.array([s for _, s in flL]); nxt = {fi[k]: fi[k + 1] for k in range(len(fi) - 1)}
    mids = {}
    for mn in ('1h', '4h'):
        X = HT[mn]; rg, _, _, _ = M.vec(X); pos = np.searchsorted(X.index.values, L.index.values, side='right') - 1; K = len(X)
        last_l = np.searchsorted(pos, np.arange(K), side='right') - 1; mids[mn] = (rg, pos, last_l, X.close.values, K)
    def trade(j, s, mn):
        if not np.isfinite(atL[j]) or atL[j] <= 0 or j >= n - 1: return None
        d = s * (c[j] - lvL[j]) + 0.35 * atL[j]
        if d <= 0: return None
        rg, pos, last_l, mc, K = mids[mn]; q0 = pos[j]
        # alignment: the mid timeframe already on side s at the last closed bar before entry, or the first mid bar from the entry's bar that closes on side s
        if q0 >= 1 and rg[q0 - 1] == s: qa = q0 - 1; a_end = j
        else:
            qa = next((q for q in range(q0, K) if rg[q] == s), None); a_end = last_l[qa] if qa is not None else n
        j2 = nxt.get(j, n - 1)
        if j2 <= a_end and j2 > j:                     # the 15m flipped back before the mid timeframe aligned -> protective exit
            e, px = j2, c[j2]
        else:
            q2 = next((q for q in range(qa + 1, K) if rg[q] != s), None) if qa is not None else None
            if q2 is None: e, px = n - 1, c[n - 1]
            else: e, px = max(last_l[q2], j), mc[q2]
        pk = ((h[j + 1:e + 1].max() - c[j]) if s == 1 else (c[j] - l[j + 1:e + 1].min())) / d if e > j else 0.0
        return s * (px - c[j]) / d, pk, s * (px / c[j] - 1), e - j
    out = []
    for hn in ('D', 'W'):
        H = HT[hn]; rg, lv, at, _ = M.vec(H); hh, hl, hc = H.high.values, H.low.values, H.close.values; K = len(H)
        pos = np.searchsorted(H.index.values, L.index.values, side='right') - 1
        cmin = pd.Series(l).groupby(pos).cummin().values; cmax = pd.Series(h).groupby(pos).cummax().values
        rej_next = {}
        for k in range(1, K - 1):
            for s in (1, -1):
                if rg[k - 1] == s and rg[k] == s and np.isfinite(lv[k - 1]) and np.isfinite(at[k - 1]):
                    tag = (hl[k] <= lv[k - 1] + .25 * at[k - 1]) if s == 1 else (hh[k] >= lv[k - 1] - .25 * at[k - 1]); hold = (hc[k] > lv[k - 1]) if s == 1 else (hc[k] < lv[k - 1])
                    if tag and hold: rej_next[(k + 1, s)] = True
        done1, done2 = set(), set()
        for j, s in zip(fi, fs):
            m = pos[j]
            if m < 1 or rg[m - 1] != s or not np.isfinite(lv[m - 1]) or not np.isfinite(at[m - 1]): continue
            t = L.index[j]; labs = ['B0']
            if rej_next.get((m, s)) and (m, s) not in done1: done1.add((m, s)); labs.append('E1')
            if (m, s) not in done2:
                Lv, A = lv[m - 1], at[m - 1]; line = Lv - s * .35 * A
                tagged = (cmin[j] <= Lv + .25 * A) if s == 1 else (cmax[j] >= Lv - .25 * A); holds = (c[j] > line) if s == 1 else (c[j] < line)
                if tagged and holds: done2.add((m, s)); labs.append('E2')
            for mn in ('1h', '4h'):
                r = trade(j, s, mn)
                if r:
                    for lab in labs: out.append((tk, src, seed, hn, f'{lab}-{mn}', s, t) + r)
    return out
def run(f):
    tk = f.split('/')[-1].split('_')[0]; b = pd.read_parquet(f); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = b.drop_duplicates('t').set_index('t').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b['volume'] = b.volume.fillna(0)
    mm = b.index.hour * 60 + b.index.minute; b = b[(mm >= 570) & (mm < 960)]; mm = b.index.hour * 60 + b.index.minute
    L = b.groupby(b.index.normalize() + pd.to_timedelta(mm // 15 * 15, unit='m')).agg(M.AGG); L = L[(L[['open', 'high', 'low', 'close']] > 0).all(axis=1)]
    rng = np.random.default_rng(sum(ord(ch) * 47 ** k for k, ch in enumerate(tk)) % 2**32)        # same seed sequence as 954 (A)
    try:
        rows = ladder(L, M.htf_frames(L, ('1h', '4h', 'D', 'W')), tk, 'real', 0)
        for sd in range(1, SEEDS + 1):
            X = M.MC.mirror(L, rng); rows += ladder(X, M.htf_frames(X, ('1h', '4h', 'D', 'W')), tk, 'null', sd)
        return rows
    except Exception as e: print(tk, repr(e)[:300], flush=True); return []
def build():
    files = [f for f in sorted(glob.glob(M.R9.LSE + '*_15m_*.parquet')) if not f.split('/')[-1].startswith('SPY')]
    with Pool(2) as p: res = p.map(run, files)
    E = pd.DataFrame([r for x in res for r in x], columns=COLS); E.to_pickle(OUT); print(len(E), E[E.src == 'real'].groupby(['htf', 'arm']).size().to_dict())
def report():
    E = pd.read_pickle(OUT); E['R'] = E.R.clip(-10, 10); E['WIN'] = (E.R > 0).astype(float); E['yr'] = E.t.dt.year
    E['half'] = np.where(E.yr.between(2019, 2021), 'train', 'test'); E['era'] = pd.cut(E.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26'])
    A = pd.read_pickle('/home/claude/data938/rej954A.pkl'); A['R'] = A.R.clip(-10, 10); A['yr'] = A.t.dt.year; A['half'] = np.where(A.yr.between(2019, 2021), 'train', 'test')
    def wt(a, b): a, b = a.dropna(), b.dropna(); return (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b))
    print('954d LADDER: D / W rejection -> earliest 15m flip -> exit on the 1h or 4h vector (15m flip-back is the protective exit until the mid timeframe aligns). 54 names, 2018-2026.')
    print('cells: n real | WIN real/noise | R real/noise (diff, t) | real-minus-noise R train / test | eras > 0 | mean return real train / test | median hold (15m bars) | median peak R')
    for sd, lab in ((1, 'LONGS'), (-1, 'SHORTS')):
        print(f'\n  ===== {lab}')
        for hn in ('D', 'W'):
            print(f'  == HTF {hn}')
            for mn in ('1h', '4h'):
                for ent in ('B0', 'E1', 'E2'):
                    g = E[(E.htf == hn) & (E.arm == f'{ent}-{mn}') & (E.side == sd)]; a, b = g[g.src == 'real'], g[g.src == 'null']
                    hv = {h: a[a.half == h].R.mean() - b[b.half == h].R.mean() for h in ('train', 'test')}; rt = {h: a[a.half == h].ret.mean() for h in ('train', 'test')}
                    es = [q[q.src == 'real'].R.mean() - q[q.src == 'null'].R.mean() for _, q in g.groupby('era') if (q.src == 'real').sum() >= 15]; ne = sum(x > 0 for x in es)
                    d = a.R.mean() - b.R.mean(); t = wt(a.R, b.R)
                    line = (f"     {ent}-{mn}  n {len(a):5d} | WIN {a.WIN.mean():.0%}/{b.WIN.mean():.0%} | R {a.R.mean():+.2f}/{b.R.mean():+.2f} ({d:+.2f}, t {t:+.1f}) | {hv['train']:+.2f} / {hv['test']:+.2f} | eras {ne}/{len(es)} | "
                            f"ret {rt['train']:+.2%} / {rt['test']:+.2%} | hold {a.bars.median():.0f} | peak {a.peak.median():.2f}")
                    if ent != 'B0' and sd == 1:
                        b0 = E[(E.htf == hn) & (E.arm == f'B0-{mn}') & (E.side == sd)]; b0d = {h: b0[(b0.src == 'real') & (b0.half == h)].R.mean() - b0[(b0.src == 'null') & (b0.half == h)].R.mean() for h in ('train', 'test')}
                        q = A[(A.htf == hn) & (A.arm == f'{ent}L') & (A.side == sd) & (A.src == 'real')]; qr = {h: q[q.half == h].ret.mean() for h in ('train', 'test')}
                        qh = A[(A.htf == hn) & (A.arm == f'{ent}H') & (A.side == sd) & (A.src == 'real')]; qhr = {h: qh[qh.half == h].ret.mean() for h in ('train', 'test')}
                        p1 = d > 0 and t >= 3 and hv['train'] > 0 and hv['test'] > 0 and ne >= 4; p2 = all(hv[h] > b0d[h] for h in hv); p3 = all(rt[h] > qr[h] for h in rt)
                        line += f"\n            vs B0 {b0d['train']:+.2f} / {b0d['test']:+.2f} | 15m-exit ret {qr['train']:+.2%} / {qr['test']:+.2%} | HTF-exit ret {qhr['train']:+.2%} / {qhr['test']:+.2%} -> (1) {'Y' if p1 else 'n'} (2) {'Y' if p2 else 'n'} (3) {'Y' if p3 else 'n'} -> {'PASS' if p1 and p2 and p3 else 'fail'}"
                    print(line)
if __name__ == '__main__':
    {'build': build, 'report': report}[sys.argv[1]]()
