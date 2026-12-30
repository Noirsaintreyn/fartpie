"""934 (declared before results): mark the HL with candle shape / volume (S1-S6) vs the 5-bar pivot (E2p5), 3-bar (E2p3), early trigger (E4), flip (E0). Run from repo root."""
import sys, glob, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
import report_933_hh_hl as M
from multiprocessing import Pool
SIGS = ('S1', 'S2', 'S3', 'S4', 'S5', 'S6')
def analyse(X, tk, tf):
    o, h, l, c, v = (X[k].values for k in ('open', 'high', 'low', 'close', 'volume')); n = len(X)
    rg, lv, at, fl = run_state_machine(X); lv = np.asarray(lv, float); at = np.asarray(at, float); va = pd.Series(v).rolling(20, min_periods=10).mean().shift(1).values
    ph5 = M.pivots(h, 5, True); pl5, pl3 = M.pivots(l, 5, False), M.pivots(l, 3, False); out = []
    rng = np.maximum(h - l, 1e-12); body = np.abs(c - o); lw = np.minimum(o, c) - l; clv = (c - l) / rng
    for k, (i, s) in enumerate(fl):
        if s != 1 or k == 0 or k + 1 >= len(fl) or not np.isfinite(lv[i]): continue
        p0, j = fl[k - 1][0], fl[k + 1][0]; B = l[p0:i + 1].min(); prior = np.where(np.isfinite(ph5[:i + 1]))[0]
        if not len(prior): continue
        hh = next((t for t in range(i + 1, j + 1) if c[t] > ph5[prior[-1]]), None); r = dict(tk=tk, tf=tf, t=X.index[i], yr=X.index[i].year)
        def trade(e, pfx, plo=None):
            if e is None or e >= j: return
            ent, stp = c[e], lv[e]; r[pfx + 'ret'] = c[j] / ent - 1; r[pfx + 'peak'] = h[e + 1:j + 1].max() / ent - 1 if j > e else 0.0
            r[pfx + 'R'] = (c[j] - ent) / (ent - stp) if ent > stp else np.nan; r[pfx + 'stop'] = (ent - stp) / at[e]
            if plo is not None: r[pfx + 'offlow'] = (ent - plo) / at[e]
        trade(i, 'E0_')
        if hh is None: out.append(r); continue
        for P, pl in ((5, pl5), (3, pl3)):
            e = next((t for t in range(hh + 1, j + 1) if np.isfinite(pl[t]) and pl[t] > B), None); trade(e, f'E2p{P}_', pl[e] if e is not None else None)
        # walk the pullback once and record the first bar each signal fires
        st = next((t for t in range(hh + 1, j + 1) if c[t] < c[t - 1]), None)
        if st is None: out.append(r); continue
        plo = np.inf; got = {}; e4 = None; pv = []
        for t in range(st, j + 1):
            newlow = l[t] < plo; plo = min(plo, l[t])
            if plo <= B: break
            pv.append(v[t] / va[t] if va[t] > 0 else np.nan)
            vr = v[t] / va[t] if va[t] > 0 else np.nan
            if e4 is None and t > st and c[t] > h[t - 1]: e4 = t
            cand = {'S1': newlow and lw[t] >= 2 * body[t] and lw[t] >= .5 * rng[t] and clv[t] >= .6,
                    'S2': newlow and clv[t] >= 2 / 3,
                    'S3': t > st and c[t - 1] < o[t - 1] and c[t] > o[t] and c[t] >= o[t - 1] and o[t] <= c[t - 1],
                    'S4': newlow and vr >= 1.5 and clv[t] >= .5,
                    'S5': t > st and np.nanmean(pv[:-1]) < .8 and c[t] > o[t] and vr >= 1.2 if len(pv) > 1 else False,
                    'S6': newlow and vr >= 2.0}
            for sname, ok in cand.items():
                if ok and sname not in got: got[sname] = (t, plo)
            if len(got) == len(SIGS) and e4 is not None: break
        trade(e4, 'E4_', plo if e4 is not None else None)
        for sname, (t, pl_) in got.items(): trade(t, sname + '_', pl_)
        out.append(r)
    return out
def run_lse(f):
    tk = f.split('/')[-1].split('_15m')[0]
    if tk == 'SPY': return []
    b = pd.read_parquet(f); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = b.drop_duplicates('t').set_index('t').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b['volume'] = b.volume.fillna(0)
    m = b.index.hour * 60 + b.index.minute; b = b[(m >= 570) & (m < 960)]; mm = b.index.hour * 60 + b.index.minute; day = b.index.normalize()
    H1 = b.groupby(day + pd.to_timedelta((mm - 30) // 60 * 60 + 30, unit='m')).agg(M.AGG); H4 = b.groupby(day + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')).agg(M.AGG); D = b.groupby(day).agg(M.AGG)
    return [dict(r, set='55') for tf, X in (('1h', H1), ('4h', H4), ('D', D)) for r in analyse(X, tk, tf)]
def run_y(s):
    R = '/home/claude/data931/raw'
    def load(f, daily=False):
        r = json.load(open(f))['chart']['result'][0]; q = r['indicators']['quote'][0]
        t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)
        d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t.normalize() if daily else t).dropna(subset=['close']); d['volume'] = d.volume.fillna(0); return d[~d.index.duplicated(keep='last')]
    try: H = load(f'{R}/{s}_60m.json'); D = load(f'{R}/{s}_1d.json', True)
    except Exception: return []
    m = H.index.hour * 60 + H.index.minute; H = H[(m >= 570) & (m < 960) & (H.index.minute == 30)]; H = H[H.index.normalize() < pd.Timestamp('2026-12-30')]; D = D[D.index < pd.Timestamp('2026-12-30')]
    if len(H) < 1000: return []
    mm = H.index.hour * 60 + H.index.minute; H4 = H.groupby(H.index.normalize() + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')).agg(M.AGG)
    return [dict(r, set='110') for tf, X in (('1h', H), ('4h', H4), ('D', D)) for r in analyse(X[['open', 'high', 'low', 'close', 'volume']], s, tf)]
if __name__ == '__main__':
    lse = sorted(glob.glob(M.LSE + '*_15m_*.parquet')); n55 = {f.split('/')[-1].split('_15m')[0] for f in lse}
    oth = [s for s in open('/home/claude/data931/universe2.txt').read().split() if s not in n55 and s not in ('SPY', 'QQQ', 'IWM', 'SMH', 'SOXX', 'XLK', 'GLD', 'SLV', 'TLT')]
    with Pool(2) as p: A = p.map(run_lse, lse); Bv = p.map(run_y, oth)
    E = pd.DataFrame([r for x in A + Bv for r in x]); E.to_pickle('/home/claude/data928/candle934.pkl'); E['half'] = np.where(E.yr.between(2019, 2021), 'train', 'test')
    VS = ('E0', 'E2p5', 'E2p3', 'E4') + SIGS; res = {}
    for st in ('55', '110'):
        for tf in ('1h', '4h', 'D'):
            G = E[(E.set == st) & (E.tf == tf)]; print(f'\n== {st} names, {tf}')
            for vname in VS:
                g = G[G.get(vname + '_ret', pd.Series(dtype=float)).notna()] if vname + '_ret' in G else G.iloc[:0]
                if not len(g): continue
                w, cr = g[vname + '_ret'].gt(0).mean(), g[vname + '_R'].clip(-10, 10).mean(); res[(st, tf, vname, 'all')] = (w, cr)
                hv = ''
                if st == '55':
                    for hf in ('train', 'test'):
                        gg = g[g.half == hf]; res[(st, tf, vname, hf)] = (gg[vname + '_ret'].gt(0).mean(), gg[vname + '_R'].clip(-10, 10).mean())
                    hv = ' | ' + ' '.join(f"{hf} win {res[(st, tf, vname, hf)][0]:.1%} clipR {res[(st, tf, vname, hf)][1]:+.2f}" for hf in ('train', 'test'))
                off = f" off-low {g[vname + '_offlow'].median():.2f} ATR" if vname + '_offlow' in g and g[vname + '_offlow'].notna().any() else ''
                print(f"   {vname:5s} n {len(g):5d} win {w:5.1%} peak {g[vname + '_peak'].median():6.2%} ret {g[vname + '_ret'].mean():+6.2%} clipR {cr:+.2f} medR {g[vname + '_R'].median():+.2f} stop {g[vname + '_stop'].median():.2f} ATR{off}{hv}")
    print('\nVERDICT (beats E2p5: win AND clipped R higher on both sets, and both halves on the 55):')
    for tf in ('1h', '4h', 'D'):
        for sname in SIGS + ('E4',):
            keys = [('55', 'train'), ('55', 'test'), ('110', 'all')]
            ok = all((st_, tf, sname, hf) in res and res[(st_, tf, sname, hf)][0] > res[(st_, tf, 'E2p5', hf)][0] and res[(st_, tf, sname, hf)][1] > res[(st_, tf, 'E2p5', hf)][1] for st_, hf in keys)
            print(f'   {tf} {sname}: {"BEATS E2p5" if ok else "no"}')
