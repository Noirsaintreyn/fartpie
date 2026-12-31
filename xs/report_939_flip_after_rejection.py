"""939 (declared in IDEOLOGY before results): LTF flips WITH a higher-timeframe rejection (daily / 4h) vs aligned LTF flips without one. Run from the repo root."""
import sys, glob, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
from multiprocessing import Pool
LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; YR = '/home/claude/data938/raw'; AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
PAIRS = (('D', '1h'), ('D', '15m'), ('4h', '15m'), ('4h', '1h')); W = 2

def frames(b):
    """b: RTH bars at 15m or finer -> dict of 15m, 1h (:30), 4h (09:30 / 13:30), daily, each with an 'end' time (bar close)."""
    m = b.index.hour * 60 + b.index.minute; b = b[(m >= 570) & (m < 960)]; mm = b.index.hour * 60 + b.index.minute; day = b.index.normalize()
    out = {}
    k15 = day + pd.to_timedelta(mm // 15 * 15, unit='m'); out['15m'] = b.groupby(k15).agg(AGG)
    k1 = day + pd.to_timedelta((mm - 30) // 60 * 60 + 30, unit='m'); out['1h'] = b.groupby(k1).agg(AGG)
    k4 = day + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m'); out['4h'] = b.groupby(k4).agg(AGG)
    out['D'] = b.groupby(day).agg(AGG)
    for tf, X in out.items():
        if tf == 'D': X['end'] = X.index + pd.Timedelta('16h')
        else:
            step = {'15m': 15, '1h': 60, '4h': 240}[tf]; e = X.index + pd.Timedelta(minutes=step); X['end'] = e.where(e.hour * 60 + e.minute <= 960, X.index.normalize() + pd.Timedelta('16h'))
    return out

def vstate(X):
    rg, lv, at, fl = run_state_machine(X[['open', 'high', 'low', 'close', 'volume']]); return np.asarray(rg), np.asarray(lv, float), np.asarray(at, float), [(i, s) for i, s in fl]

def nxt_flip(fl, n, sgn):
    arr = np.full(n, -1); j = -1; ps = {i for i, s in fl if s == sgn}
    for i in range(n - 1, -1, -1):
        arr[i] = j
        if i in ps: j = i
    return arr

def analyse(F, tk):
    S = {tf: vstate(X) for tf, X in F.items()}; out = []
    for htf, ltf in PAIRS:
        H, L = F[htf], F[ltf]; rgH, lvH, atH, flH = S[htf]; rgL, lvL, atL, flL = S[ltf]
        hO, hH, hL, hC = H.open.values, H.high.values, H.low.values, H.close.values; nH = len(H); endH = H['end'].values
        nxH = {1: nxt_flip(flH, nH, 1), -1: nxt_flip(flH, nH, -1)}
        rej = np.zeros(nH, int)
        for i in range(1, nH):
            if not np.isfinite(lvH[i - 1]) or not np.isfinite(atH[i - 1]): continue
            if rgH[i - 1] == 1 and rgH[i] == 1 and hL[i] <= lvH[i - 1] + .25 * atH[i - 1] and hC[i] > lvH[i - 1]: rej[i] = 1
            elif rgH[i - 1] == -1 and rgH[i] == -1 and hH[i] >= lvH[i - 1] - .25 * atH[i - 1] and hC[i] < lvH[i - 1]: rej[i] = -1
        # for each LTF bar: the HTF bar that has CLOSED most recently (by end time), its regime, and whether a rejection closed in the last W HTF bars
        cL, hLL, lLL = L.close.values, L.high.values, L.low.values; endL = L['end'].values; nL = len(L)
        kH = np.searchsorted(endH, endL, side='right') - 1
        nxL = {1: nxt_flip(flL, nL, 1), -1: nxt_flip(flL, nL, -1)}
        used_rej = set()
        for i, s in flL:
            k = kH[i]
            if k < W or i + 1 >= nL: continue
            if rgH[k] != s: continue                                   # HTF regime must agree with the LTF flip
            win = [q for q in range(k - W + 1, k + 1) if rej[q] == s]
            grp = 'AFTER' if win else 'ALIGNED'
            if grp == 'AFTER':
                q = win[-1]
                if q in used_rej: continue                            # first LTF flip after each rejection only
                used_rej.add(q)
            jL = nxL[-s][i]
            if jL < 0: continue
            ent = cL[i]; retL = s * (cL[jL] / ent - 1); pkL = (hLL[i + 1:jL + 1].max() / ent - 1) if s == 1 else (1 - lLL[i + 1:jL + 1].min() / ent)
            stopL = abs(ent - lvL[i]); RL = s * (cL[jL] - ent) / stopL if stopL > 0 else np.nan
            # X_HTF: hold to the HTF vector exit (first HTF flip against, after the HTF bar k); exit price = that HTF bar's close
            jH = nxH[-s][k]
            if jH >= 0:
                xpx = hC[jH]; xend = endH[jH]; seg = (endL > endL[i]) & (endL <= xend)
                pkH = ((hLL[seg].max() / ent - 1) if s == 1 else (1 - lLL[seg].min() / ent)) if seg.any() else 0.0
                retH = s * (xpx / ent - 1); stopH = abs(ent - lvH[k]); RH = s * (xpx - ent) / stopH if stopH > 0 else np.nan
            else: retH = pkH = RH = np.nan
            out.append(dict(tk=tk, pair=f'{htf}->{ltf}', side='long' if s == 1 else 'short', grp=grp, t=L.index[i], yr=L.index[i].year,
                            retL=retL, pkL=pkL, RL=RL, retH=retH, pkH=pkH, RH=RH))
    return out

def run_lse(f):
    tk = f.split('/')[-1].split('_')[0]
    b = pd.read_parquet(f); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = b.drop_duplicates('t').set_index('t').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b['volume'] = b.volume.fillna(0)
    try: return [dict(r, set='55') for r in analyse(frames(b), tk)]
    except Exception as e: print(tk, e, flush=True); return []

def run_y(s):
    try:
        r = json.load(open(f'{YR}/{s}_60m.json'))['chart']['result'][0]; q = r['indicators']['quote'][0]
        t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)
        b = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t).dropna(subset=['close']); b['volume'] = b.volume.fillna(0)
        b = b[~b.index.duplicated(keep='last')]; b = b[(b.index.minute == 30) & (b.index.normalize() < pd.Timestamp('2026-12-30'))]
        F = frames(b); F.pop('15m')
        out = []
        for row in analyse({**F, '15m': F['1h']}, s):                  # 15m not available: keep only pairs with 1h flips
            if row['pair'] in ('D->1h', '4h->1h'): out.append(dict(row, set='110'))
        return out
    except Exception as e: return []

if __name__ == '__main__':
    files = sorted(glob.glob(LSE + '*_15m_*.parquet')) + [sorted(glob.glob(LSE + 'QQQ_5m_*.parquet'))[-1]]
    n55 = {f.split('/')[-1].split('_')[0] for f in files}
    oth = [s for s in open('/home/claude/data931/universe2.txt').read().split() if s not in n55 and s not in ('IWM', 'SMH', 'SOXX', 'XLK', 'GLD', 'SLV', 'TLT')]
    with Pool(2) as p: A = p.map(run_lse, files); B = p.map(run_y, oth)
    E = pd.DataFrame([r for x in A + B for r in x]); E.to_pickle('/home/claude/data938/flipafter939.pkl')
    E['half'] = np.where(E.yr.between(2019, 2021), 'train', 'test'); E['era'] = pd.cut(E.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26'])
    def st(g, x):
        r, pk, R = g['ret' + x], g['pk' + x], g['R' + x].clip(-10, 10)
        return f"n {len(g):6d} win {r.gt(0).mean():5.1%} peak {pk.median():6.2%} ret {r.mean():+6.2%} R {R.mean():+.2f}"
    for st_ in ('55', '110'):
        print(f'\n################ {st_} names ################')
        for pair in [p for p in ('D->1h', 'D->15m', '4h->15m', '4h->1h')]:
            for side in ('long', 'short'):
                G = E[(E.set == st_) & (E.pair == pair) & (E.side == side)]
                if not len(G): continue
                a, b = G[G.grp == 'AFTER'], G[G.grp == 'ALIGNED']
                print(f'\n== {pair} {side}')
                for x, nm in (('L', 'X_LTF (LTF vector exit)'), ('H', 'X_HTF (hold to the HTF exit)')):
                    print(f'   {nm}:  AFTER {st(a, x)}  |  ALIGNED {st(b, x)}')
                    if st_ == '55':
                        hv = []
                        for hf in ('train', 'test'):
                            aa, bb = a[a.half == hf], b[b.half == hf]
                            hv.append((aa['ret' + x].gt(0).mean(), aa['R' + x].clip(-10, 10).mean(), bb['ret' + x].gt(0).mean(), bb['R' + x].clip(-10, 10).mean()))
                        ok = all(h[0] > h[2] and h[1] > h[3] for h in hv)
                        print(f"      train win {hv[0][0]:.1%} R {hv[0][1]:+.2f} vs {hv[0][2]:.1%} {hv[0][3]:+.2f} | test win {hv[1][0]:.1%} R {hv[1][1]:+.2f} vs {hv[1][2]:.1%} {hv[1][3]:+.2f} -> {'BEATS' if ok else 'no'}")
                        er = G.groupby(['era', 'grp']).apply(lambda g: g['ret' + x].gt(0).mean()).unstack()
                        if 'AFTER' in er and 'ALIGNED' in er: print('      win by era (AFTER/ALIGNED): ' + ' '.join(f"{e}: {r_.AFTER:.0%}/{r_.ALIGNED:.0%}" for e, r_ in er.iterrows() if pd.notna(r_.AFTER)))
