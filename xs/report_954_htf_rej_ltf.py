"""954 (declared in IDEOLOGY before results, with two amendments): HTF rejection -> lower-timeframe flip entries on STOCKS.
(A) python xs/report_954_htf_rej_ltf.py A build|report  : 54 names, 15m lower timeframe, HTF 1h / 4h / D / W from the same 15m bars, mirror noise twin (4 seeds).
(B) python xs/report_954_htf_rej_ltf.py B5 build|report / B1 build|report : Yahoo 5m (HTF 1h, 4h) or 1m (HTF 1h) for the universe2 stocks, mirror noise twin. Run from the repo root."""
import sys, glob, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from multiprocessing import Pool
from vector_pine import run_state_machine
import report_943_remodel as R9, report_943d_mc_null as MC
AGG = R9.AGG; SEEDS = 4

def htf_frames(L, which):
    """HTF bars from lower-timeframe regular-hours bars, labelled by bar START: 1h at :30, 4h 09:30 / 13:30, D at midnight, W at Monday midnight."""
    mm = L.index.hour * 60 + L.index.minute; day = L.index.normalize(); out = {}
    if '1h' in which: out['1h'] = L.groupby(day + pd.to_timedelta((mm - 30) // 60 * 60 + 30, unit='m')).agg(AGG)
    if '4h' in which: out['4h'] = L.groupby(day + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')).agg(AGG)
    if 'D' in which or 'W' in which:
        D = L.groupby(day).agg(AGG)
        if 'D' in which: out['D'] = D
        if 'W' in which: out['W'] = D.groupby(D.index - pd.to_timedelta(D.index.weekday, unit='D')).agg(AGG)
    return out

def vec(X):
    rg, lv, at, fl = run_state_machine(X[['open', 'high', 'low', 'close', 'volume']]); return np.asarray(rg, float), np.asarray(lv, float), np.asarray(at, float), [(i, s) for i, s in fl]

def arms(L, HT, tk, src, seed):
    o, h, l, c = (L[k].values.astype(float) for k in ('open', 'high', 'low', 'close')); n = len(L)
    rgL, lvL, atL, flL = vec(L); fi = np.array([i for i, _ in flL]); fs = np.array([s for _, s in flL]); out = []
    nxt = {fi[k]: fi[k + 1] for k in range(len(fi) - 1)}
    def ltf_trade(j, s):
        if not np.isfinite(atL[j]) or atL[j] <= 0 or j >= n - 1: return None
        j2 = nxt.get(j, n - 1); d = s * (c[j] - lvL[j]) + 0.35 * atL[j]      # still open at the end of the data -> marked to the last close
        if d <= 0: return None
        pk = ((h[j + 1:j2 + 1].max() - c[j]) if s == 1 else (c[j] - l[j + 1:j2 + 1].min())) / d
        return s * (c[j2] - c[j]) / d, pk, s * (c[j2] / c[j] - 1), j2 - j
    for hn, H in HT.items():
        if len(H) < 40: continue
        rg, lv, at, _ = vec(H); hh, hl, hc = H.high.values, H.low.values, H.close.values; K = len(H)
        pos = np.searchsorted(H.index.values, L.index.values, side='right') - 1
        first_l = np.searchsorted(pos, np.arange(K), side='left')          # first lower-timeframe bar of each HTF bar
        last_l = np.searchsorted(pos, np.arange(K), side='right') - 1
        cmin = pd.Series(l).groupby(pos).cummin().values; cmax = pd.Series(h).groupby(pos).cummax().values
        # first HTF bar >= m whose regime is not s
        na = {}
        for s in (1, -1):
            a = np.full(K + 1, K, int)
            for m in range(K - 1, -1, -1): a[m] = m if rg[m] != s else a[m + 1]
            na[s] = a
        def htf_trade(j, s, m, line):
            d = s * (c[j] - line)
            if d <= 0 or not np.isfinite(d): return None
            m2 = na[s][m]
            if m2 >= K: px = c[n - 1]; e = n - 1                                   # HTF never flipped against before the data ended -> marked to the last close
            else: px = hc[m2]; e = last_l[m2]
            if e <= j: e = j
            pk = ((h[j + 1:e + 1].max() - c[j]) if s == 1 else (c[j] - l[j + 1:e + 1].min())) / d if e > j else 0.0
            return s * (px - c[j]) / d, pk, s * (px / c[j] - 1), e - j
        seen_e2 = set(); rej_next = {}
        for k in range(1, K - 1):
            for s in (1, -1):
                if rg[k - 1] == s and rg[k] == s and np.isfinite(lv[k - 1]) and np.isfinite(at[k - 1]):
                    tag = (hl[k] <= lv[k - 1] + .25 * at[k - 1]) if s == 1 else (hh[k] >= lv[k - 1] - .25 * at[k - 1])
                    hold = (hc[k] > lv[k - 1]) if s == 1 else (hc[k] < lv[k - 1])
                    if tag and hold:
                        rej_next[(k + 1, s)] = True
                        # B1: enter at the rejection close, HTF line after it, HTF exit
                        line = lv[k] - s * .35 * at[k]; d = s * (hc[k] - line); m2 = na[s][k + 1] if k + 1 < K else K
                        if d > 0:
                            if m2 < K: e = last_l[m2]; px = hc[m2]
                            else: e = n - 1; px = c[n - 1]                            # still open at the end -> marked to the last close
                            jj = last_l[k]
                            pk = ((h[jj + 1:e + 1].max() - hc[k]) if s == 1 else (hc[k] - l[jj + 1:e + 1].min())) / d if e > jj else 0.0
                            out.append((tk, src, seed, hn, 'B1', s, H.index[k], s * (px - hc[k]) / d, pk, s * (px / hc[k] - 1), e - jj))
        done_e1 = set()
        for j, s in zip(fi, fs):
            m = pos[j]
            if m < 1 or rg[m - 1] != s or not np.isfinite(lv[m - 1]) or not np.isfinite(at[m - 1]): continue
            t = L.index[j]
            r = ltf_trade(j, s)
            if r: out.append((tk, src, seed, hn, 'B0', s, t) + r)
            # E1: first lower-timeframe flip to s inside the HTF bar after a rejection
            if rej_next.get((m, s)) and (m, s) not in done_e1:
                done_e1.add((m, s)); line = lv[m - 1] - s * .35 * at[m - 1]
                r = ltf_trade(j, s)
                if r: out.append((tk, src, seed, hn, 'E1L', s, t) + r)
                r = htf_trade(j, s, m, line)
                if r: out.append((tk, src, seed, hn, 'E1H', s, t) + r)
            # E2: inside HTF bar m, after the zone was tagged, flip to s while the HTF line still holds
            if (m, s) in seen_e2: continue
            Lv, A = lv[m - 1], at[m - 1]; line = Lv - s * .35 * A
            tagged = (cmin[j] <= Lv + .25 * A) if s == 1 else (cmax[j] >= Lv - .25 * A)
            holds = (c[j] > line) if s == 1 else (c[j] < line)
            if tagged and holds:
                seen_e2.add((m, s))
                r = ltf_trade(j, s)
                if r: out.append((tk, src, seed, hn, 'E2L', s, t) + r)
                r = htf_trade(j, s, m, line)
                if r: out.append((tk, src, seed, hn, 'E2H', s, t) + r)
    return out

COLS = ['tk', 'src', 'seed', 'htf', 'arm', 'side', 't', 'R', 'peak', 'ret', 'bars']
def run_one(L, tk, which, rng):
    L = L[(L[['open', 'high', 'low', 'close']] > 0).all(axis=1)]; rows = arms(L, htf_frames(L, which), tk, 'real', 0)
    for sd in range(1, SEEDS + 1):
        M = MC.mirror(L, rng); rows += arms(M, htf_frames(M, which), tk, 'null', sd)
    return rows

def run_A(f):
    tk = f.split('/')[-1].split('_')[0]; b = pd.read_parquet(f); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = b.drop_duplicates('t').set_index('t').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b['volume'] = b.volume.fillna(0)
    mm = b.index.hour * 60 + b.index.minute; b = b[(mm >= 570) & (mm < 960)]
    L = b.groupby(b.index.normalize() + pd.to_timedelta(mm[(mm >= 570) & (mm < 960)] // 15 * 15, unit='m')).agg(AGG)
    try: return run_one(L, tk, ('1h', '4h', 'D', 'W'), np.random.default_rng(sum(ord(ch) * 47 ** k for k, ch in enumerate(tk)) % 2**32))
    except Exception as e: print(tk, repr(e)[:300], flush=True); return []

RAWB = '/home/claude/data954/raw/'
def ybars(tk, iv):
    parts = [f'{RAWB}{tk}_5m.json'] if iv == '5m' else sorted(glob.glob(f'{RAWB}{tk}_1m_*.json')); fr = []
    for p in parts:
        try: r = json.load(open(p))['chart']['result'][0]
        except Exception: continue
        if 'timestamp' not in r: continue
        q = r['indicators']['quote'][0]; t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)
        fr.append(pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t))
    if not fr: return None
    d = pd.concat(fr).dropna(subset=['open', 'high', 'low', 'close']); d = d[~d.index.duplicated(keep='last')].sort_index(); d['volume'] = d.volume.fillna(0)
    mm = d.index.hour * 60 + d.index.minute; d = d[(mm >= 570) & (mm < 960) & (d.index < '2026-12-31')]
    return d
def run_B(args):
    tk, iv = args; L = ybars(tk, iv)
    if L is None or len(L) < (2000 if iv == '5m' else 4000): return []
    try: return run_one(L, tk, ('1h', '4h') if iv == '5m' else ('1h',), np.random.default_rng(sum(ord(ch) * 53 ** k for k, ch in enumerate(tk)) % 2**32))
    except Exception as e: print(tk, repr(e)[:300], flush=True); return []

def report(path, label, halves=True):
    E = pd.read_pickle(path); E['yr'] = E.t.dt.year; E['WIN'] = (E.R > 0).astype(float); E['R'] = E.R.clip(-10, 10); E['peak'] = E.peak.clip(0, 30)
    E['half'] = np.where(E.yr.between(2019, 2021), 'train', 'test'); E['era'] = pd.cut(E.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26'])
    def wt(a, b): a, b = a.dropna(), b.dropna(); return (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b)) if len(a) > 2 and len(b) > 2 else np.nan
    yrs = (E.t.max() - E.t.min()).days / 365.25; names = E.tk.nunique()
    print(f"954 {label}: {names} names, {E[E.src == 'real'].t.min():%Y-%m-%d} to {E[E.src == 'real'].t.max():%Y-%m-%d}. Real vs mirror noise ({SEEDS} seeds).")
    print('cells: trades per name-year (real) | WIN real/noise | mean R real/noise (real-minus-noise, t) | median peak R real/noise | mean return real')
    res = {}
    for hn in [x for x in ('1h', '4h', 'D', 'W') if x in E.htf.unique()]:
        print(f'  == HTF {hn}')
        for arm in ('B0', 'E1L', 'E2L', 'B1', 'E1H', 'E2H'):
            g = E[(E.htf == hn) & (E.arm == arm)]; r_, n_ = g[g.src == 'real'], g[g.src == 'null']
            if len(r_) < 30: print(f"     {arm:4s} n {len(r_)} too few"); continue
            d = r_.R.mean() - n_.R.mean(); t = wt(r_.R, n_.R); res[(hn, arm)] = dict(d=d, t=t)
            line = f"     {arm:4s} {len(r_) / names / yrs:6.1f}/yr | WIN {r_.WIN.mean():.0%}/{n_.WIN.mean():.0%} | R {r_.R.mean():+.2f}/{n_.R.mean():+.2f} ({d:+.2f}, t {t:+.1f}) | peak {r_.peak.median():.2f}/{n_.peak.median():.2f} | ret {r_.ret.mean():+.2%}"
            if halves:
                hv = {}
                for hf in ('train', 'test'):
                    a, b = r_[r_.half == hf], n_[n_.half == hf]; hv[hf] = (a.R.mean() - b.R.mean(), a.WIN.mean() >= b.WIN.mean(), a.ret.mean())
                ne = 0; es = []
                for e, q in g.groupby('era'):
                    a, b = q[q.src == 'real'], q[q.src == 'null']
                    if len(a) < 15: continue
                    x = a.R.mean() - b.R.mean(); ne += x > 0; es.append(f"{e} {x:+.2f}")
                res[(hn, arm)].update(hv=hv, ne=ne, nera=len(es))
                line += f" | real-noise R train {hv['train'][0]:+.2f} test {hv['test'][0]:+.2f} | eras {ne}/{len(es)}: " + ' '.join(es)
            print(line)
            for sd in (1, -1):
                a, b = r_[r_.side == sd], n_[n_.side == sd]
                if len(a) >= 30: print(f"          {'long ' if sd == 1 else 'short'}: n {len(a)} WIN {a.WIN.mean():.0%}/{b.WIN.mean():.0%} R {a.R.mean():+.2f}/{b.R.mean():+.2f} ({a.R.mean() - b.R.mean():+.2f}, t {wt(a.R, b.R):+.1f}) ret {a.ret.mean():+.2%}")
    print('\n  VERDICTS')
    for (hn, arm), v in res.items():
        if arm in ('B0', 'B1'): continue
        if halves:
            edge = v['d'] > 0 and v['t'] >= 3 and v['hv']['train'][1] and v['hv']['test'][1] and v['ne'] >= min(4, v['nera'])
            ref = res.get((hn, 'B0' if arm.endswith('L') else 'B1'))
            better = ref is not None and all(v['hv'][h][0] > ref['hv'][h][0] for h in ('train', 'test'))
            if arm.endswith('H') and ref is not None: better = better and all(v['hv'][h][2] > ref['hv'][h][2] for h in ('train', 'test'))
        else:
            edge = v['d'] > 0 and v['t'] >= 3; ref = res.get((hn, 'B0' if arm.endswith('L') else 'B1')); better = ref is not None and v['d'] > ref['d']
        print(f"   HTF {hn:2s} {arm}: real edge {'YES' if edge else 'no'} | {'adds context vs B0' if arm.endswith('L') else 'earlier beats B1'}: {'YES' if better else 'no'}")

if __name__ == '__main__':
    part, stage = sys.argv[1], sys.argv[2]
    if part == 'A':
        P = '/home/claude/data938/rej954A.pkl'
        if stage == 'build':
            files = [f for f in sorted(glob.glob(R9.LSE + '*_15m_*.parquet')) if not f.split('/')[-1].startswith('SPY')]
            with Pool(2) as p: res = p.map(run_A, files)
            E = pd.DataFrame([r for x in res for r in x], columns=COLS); E.to_pickle(P); print(len(E), E.groupby(['htf', 'arm', 'src']).size().unstack().to_string())
        else: report(P, 'A (54 names, 15m lower timeframe, regular hours)')
    else:
        iv = '5m' if part == 'B5' else '1m'; P = f'/home/claude/data938/rej954{part}.pkl'
        if stage == 'build':
            names = open('/home/claude/data954/names.txt').read().split()
            with Pool(2) as p: res = p.map(run_B, [(t, iv) for t in names])
            E = pd.DataFrame([r for x in res for r in x], columns=COLS); E.to_pickle(P); print(len(E), E.tk.nunique(), 'names')
        else: report(P, f'{part} (Yahoo {iv}, universe2 stocks, through Dec 30 2026)', halves=False)
