"""933 (declared in IDEOLOGY before results): HH -> HL -> next vector on flips; entries E0-E3, exit X1; pivots P = 3/5/8; 1h / 4h / daily regular hours. Run from repo root."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
from multiprocessing import Pool
LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}; PS = (3, 5, 8)
def pivots(v, P, hi):
    """value at pivot bar k, available at confirm bar k+P: strict on the left, >= / <= on the right (like the vector's pivots)."""
    n = len(v); conf = np.full(n, np.nan)
    for k in range(P, n - P):
        c = v[k]; left = v[k - P:k]; right = v[k + 1:k + P + 1]
        if (c > left.max() and c >= right.max()) if hi else (c < left.min() and c <= right.min()): conf[k + P] = c
    return conf
def analyse(X, tk, tf):
    o, h, l, c = (X[k].values for k in ('open', 'high', 'low', 'close')); n = len(X)
    rg, lv, at, fl = run_state_machine(X); lv = np.asarray(lv, float); at = np.asarray(at, float); out = []
    PV = {P: (pivots(h, P, True), pivots(l, P, False)) for P in PS}
    for k, (i, s) in enumerate(fl):
        if k == 0 or k + 1 >= len(fl): continue
        p0, j = fl[k - 1][0], fl[k + 1][0]
        if not np.isfinite(lv[i]) or not np.isfinite(at[i]): continue
        d = s  # +1 long, -1 short; mirror by working on signed prices
        H_, L_ = (h, l) if d == 1 else (-l, -h); C_ = c if d == 1 else -c; LV = lv if d == 1 else -lv
        B = L_[p0:i + 1].min()
        for P in PS:
            ph, pl = PV[P] if d == 1 else (-PV[P][1], -PV[P][0])   # for shorts: "pivot highs" of the mirrored series are pivot lows of price
            prior = np.where(np.isfinite(ph[:i + 1]))[0]
            if not len(prior): continue
            RH = ph[prior[-1]]
            hh = next((t for t in range(i + 1, j + 1) if C_[t] > RH), None)
            hls = [t for t in range(i + 1, j + 1) if np.isfinite(pl[t]) and pl[t] > B]
            hl_after = next((t for t in hls if hh is not None and t > hh), None); hl_any = hls[0] if hls else None
            def ratch(t):
                if t is None: return np.nan
                tgt = pl[t] - .15 * at[t - P] if t - P >= 0 else np.nan
                return float(any(LV[u] > LV[u - 1] + 1e-9 and abs(LV[u] - tgt) <= .15 * at[u] for u in range(t, j + 1)))
            def trade(e):
                if e is None or e >= j: return (np.nan,) * 4
                ent, stp = C_[e], LV[e]; ret = (C_[j] - ent) / abs(ent); pk = (H_[e + 1:j + 1].max() - ent) / abs(ent)
                R = (C_[j] - ent) / (ent - stp) if ent > stp else np.nan; return ret, pk, R, (ent - stp) / at[e]
            r = dict(tk=tk, tf=tf, P=P, side='long' if d == 1 else 'short', t=X.index[i], yr=X.index[i].year, HH=hh is not None, HL_any=hl_any is not None,
                     HL_after_HH=hl_after is not None, ratchet_at_HL=ratch(hl_after if hl_after is not None else hl_any))
            for nm, e in (('E0', i), ('E1', hh), ('E2', hl_after), ('E3', hl_any)):
                r[nm + '_ret'], r[nm + '_peak'], r[nm + '_R'], r[nm + '_stopATR'] = trade(e)
            # X1: from the flip, trail to every confirmed HL - 0.15 ATR; exit first close below or at the vector exit
            stp, ex = LV[i], j
            for t in range(i + 1, j + 1):
                if np.isfinite(pl[t]) and pl[t] - .15 * at[t] > stp and pl[t] > B: stp = pl[t] - .15 * at[t]
                if C_[t] < stp and t < j: ex = t; break
            ent = C_[i]; r['X1_ret'] = (C_[ex] - ent) / abs(ent); r['X1_peak'] = (H_[i + 1:ex + 1].max() - ent) / abs(ent) if ex > i else 0.0
            r['X1_R'] = (C_[ex] - ent) / (ent - LV[i]) if ent > LV[i] else np.nan; r['X1_bars'] = ex - i; r['E0_bars'] = j - i
            out.append(r)
    return out
def run(f):
    tk = f.split('/')[-1].split('_15m')[0]
    if tk == 'SPY': return []
    b = pd.read_parquet(f); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = b.drop_duplicates('t').set_index('t').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b['volume'] = b.volume.fillna(0)
    m = b.index.hour * 60 + b.index.minute; b = b[(m >= 570) & (m < 960)]; mm = b.index.hour * 60 + b.index.minute; day = b.index.normalize()
    H1 = b.groupby(day + pd.to_timedelta((mm - 30) // 60 * 60 + 30, unit='m')).agg(AGG)
    H4 = b.groupby(day + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')).agg(AGG); D = b.groupby(day).agg(AGG)
    out = []
    for tf, X in (('1h', H1), ('4h', H4), ('D', D)):
        try: out += analyse(X, tk, tf)
        except Exception as e: print(tk, tf, e, flush=True)
    return out
if __name__ == '__main__':
    with Pool(2) as p: R = p.map(run, sorted(glob.glob(LSE + '*_15m_*.parquet')))
    E = pd.DataFrame([r for x in R for r in x]); E.to_pickle('/home/claude/data928/hhhl933.pkl')
    E['half'] = np.where(E.yr.between(2019, 2021), 'train', 'test'); E['era'] = pd.cut(E.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26'])
    pd.set_option('display.width', 260); pd.set_option('display.max_rows', 400)
    for side in ('long', 'short'):
        print(f'\n################ {side.upper()} ################')
        for tf in ('1h', '4h', 'D'):
            for P in PS:
                G = E[(E.side == side) & (E.tf == tf) & (E.P == P)]
                if not len(G): continue
                ph = G.HH.mean(); hl_hh = G[G.HH].HL_any.mean(); hl_no = G[~G.HH].HL_any.mean(); rat = G.ratchet_at_HL.mean()
                print(f'\n== {tf} P={P}: flips {len(G)} | HH before exit {ph:.1%} | HL given HH {hl_hh:.1%} vs given no HH {hl_no:.1%} | vector ratchets to that HL {rat:.1%}')
                for v in ('E0', 'E1', 'E2', 'E3', 'X1'):
                    g = G[G[v + '_ret'].notna()]
                    line = f"   {v}: n {len(g):5d} win {g[v + '_ret'].gt(0).mean():5.1%} peak {g[v + '_peak'].median():6.2%} ret {g[v + '_ret'].mean():+6.2%} R {g[v + '_R'].mean():+5.2f}"
                    if v in ('E0', 'E1', 'E2', 'E3'): line += f" stop {g[v + '_stopATR'].median():.2f} ATR"
                    hv = []
                    for hf in ('train', 'test'):
                        a = g[g.half == hf]; b0 = G[(G.half == hf) & G.E0_ret.notna()]; hv.append((a[v + '_ret'].gt(0).mean(), a[v + '_R'].mean(), b0.E0_ret.gt(0).mean(), b0.E0_R.mean()))
                    if v != 'E0':
                        ok = all(x[0] > x[2] and x[1] > x[3] for x in hv); line += f" | train win {hv[0][0]:.1%} R {hv[0][1]:+.2f} vs E0 {hv[0][2]:.1%} {hv[0][3]:+.2f}; test win {hv[1][0]:.1%} R {hv[1][1]:+.2f} vs E0 {hv[1][2]:.1%} {hv[1][3]:+.2f} -> {'BEATS E0' if ok else 'no'}"
                    print(line)
        print(f'\n  {side} mean R by era (P=5):')
        Z = E[(E.side == side) & (E.P == 5)]
        print(pd.concat({v: Z.pivot_table(index='tf', columns='era', values=v + '_R', aggfunc='mean') for v in ('E0', 'E1', 'E2', 'E3', 'X1')}).round(2).to_string())
