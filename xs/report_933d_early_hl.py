"""933d (declared before results): entry location of the HL entry (E2) and an earlier HL trigger (E4). Run from repo root."""
import sys, glob, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
import report_933_hh_hl as M
from multiprocessing import Pool
def analyse(X, tk, tf):
    h, l, c = X.high.values, X.low.values, X.close.values; rg, lv, at, fl = run_state_machine(X); lv = np.asarray(lv, float); at = np.asarray(at, float); out = []
    PV = {P: (M.pivots(h, P, True), M.pivots(l, P, False)) for P in (3, 5)}
    for k, (i, s) in enumerate(fl):
        if s != 1 or k == 0 or k + 1 >= len(fl) or not np.isfinite(lv[i]): continue
        p0, j = fl[k - 1][0], fl[k + 1][0]; B = l[p0:i + 1].min()
        ph5 = PV[5][0]; prior = np.where(np.isfinite(ph5[:i + 1]))[0]
        if not len(prior): continue
        RH = ph5[prior[-1]]; hh = next((t for t in range(i + 1, j + 1) if c[t] > RH), None)
        r = dict(tk=tk, tf=tf, t=X.index[i], yr=X.index[i].year)
        def trade(e, pfx, plo=None):
            if e is None or e >= j: return
            ent, stp = c[e], lv[e]; r[pfx + 'ret'] = c[j] / ent - 1; r[pfx + 'peak'] = h[e + 1:j + 1].max() / ent - 1 if j > e else 0.0
            r[pfx + 'R'] = (c[j] - ent) / (ent - stp) if ent > stp else np.nan; hi = h[i:e + 1].max()
            r[pfx + 'below_high_atr'] = (hi - ent) / at[e]; r[pfx + 'stop_atr'] = (ent - stp) / at[e]
            if plo is not None: r[pfx + 'above_low_atr'] = (ent - plo) / at[e]
            if hh is not None: r[pfx + 'below_hh_close'] = ent < c[hh]
        trade(i, 'E0_')
        if hh is None: out.append(r); continue
        for P in (3, 5):
            pl = PV[P][1]; e = next((t for t in range(hh + 1, j + 1) if np.isfinite(pl[t]) and pl[t] > B), None)
            trade(e, f'E2p{P}_', pl[e] if e is not None else None)
        # E4: first down close after the HH starts the pullback; buy the first close above the prior bar's high with the pullback low above B
        e4 = None; started = False; plo = np.inf
        for t in range(hh + 1, j + 1):
            if not started:
                if c[t] < c[t - 1]: started = True; plo = l[t]
                continue
            plo = min(plo, l[t])
            if plo <= B: break
            if c[t] > h[t - 1]: e4 = t; break
        trade(e4, 'E4_', plo if e4 is not None else None)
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
    lse = sorted(glob.glob(M.LSE + '*_15m_*.parquet')); names55 = {f.split('/')[-1].split('_15m')[0] for f in lse}
    oth = [s for s in open('/home/claude/data931/universe2.txt').read().split() if s not in names55 and s not in ('SPY', 'QQQ', 'IWM', 'SMH', 'SOXX', 'XLK', 'GLD', 'SLV', 'TLT')]
    with Pool(2) as p: A = p.map(run_lse, lse); Bv = p.map(run_y, oth)
    E = pd.DataFrame([r for x in A + Bv for r in x]); E.to_pickle('/home/claude/data928/hl933d.pkl'); E['half'] = np.where(E.yr.between(2019, 2021), 'train', 'test')
    for st in ('55', '110'):
        for tf in ('1h', '4h', 'D'):
            G = E[(E.set == st) & (E.tf == tf)]; print(f'\n== {st} names, {tf}')
            for v in ('E0_', 'E2p3_', 'E2p5_', 'E4_'):
                g = G[G[v + 'ret'].notna()]
                loc = f"| above HL low {g[v + 'above_low_atr'].median():.2f} ATR, below post-flip high {g[v + 'below_high_atr'].median():.2f} ATR, below HH close {g[v + 'below_hh_close'].mean():.0%}" if v != 'E0_' else ''
                halves = ''
                if st == '55': halves = ' | ' + ' '.join(f"{hf}: win {g[g.half == hf][v + 'ret'].gt(0).mean():.1%} clipR {g[g.half == hf][v + 'R'].clip(-10, 10).mean():+.2f}" for hf in ('train', 'test'))
                print(f"   {v[:-1]:5s} n {len(g):5d} win {g[v + 'ret'].gt(0).mean():5.1%} peak {g[v + 'peak'].median():6.2%} ret {g[v + 'ret'].mean():+6.2%} clipR {g[v + 'R'].clip(-10, 10).mean():+.2f} medR {g[v + 'R'].median():+.2f} stop {g[v + 'stop_atr'].median():.2f} ATR {loc}{halves}")
