"""Report 699 (declared in IDEOLOGY.md 699): VIX relief (VR) and name vol relief (NR, 404 N1) as risk gates on the options signal models and the sub-$5 daily alert."""
import sys, numpy as np, pandas as pd, statsmodels.api as sm, warnings, yfinance as yf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
MAIN = '/home/claude/wt_main/live_data/'

def nr_table(names, RAW):
    out = {}; miss = [t for t in names if t not in RAW]
    if miss:
        Y = yf.download(miss, start='2016-06-01', end='2026-12-09', auto_adjust=True, progress=False, group_by='ticker', threads=True)
        for t in miss:
            try: c = (Y[t] if len(miss) > 1 else Y)['Close'].dropna()
            except Exception: continue
            if len(c) > 60: out[t] = c
    for t in names:
        if t in RAW: out[t] = RAW[t].close.dropna()
    G = {}
    for t, c in out.items():
        c.index = pd.to_datetime(c.index).tz_localize(None) if getattr(c.index, 'tz', None) else pd.to_datetime(c.index)
        rv = np.log(c).diff().rolling(10).std(); G[t] = (rv <= rv.rolling(20).mean()).astype(float).where(rv.notna() & rv.rolling(20).mean().notna())
    return G

def gate_at(G, tk, day):
    s = G.get(tk)
    if s is None: return np.nan
    k = s.index.searchsorted(day) - 1                    # prior close
    return s.iloc[k] if k >= 0 else np.nan

def evaluate(D, gate, lab):
    out = {}
    print(f"\n{lab}: {len(D)} trades; gate open on {np.nanmean(D[gate]):.0%}")
    for h, m in (('train 19-21', D.y.between(2019, 2021)), ('test 22+', D.y >= 2022), ('all', D.y > 0)):
        S = D[m & D[gate].notna()]; k, s = S[S[gate] == 1], S[S[gate] == 0]
        if len(k) < 20 or len(s) < 20: print(f"  {h}: too few"); continue
        tail = lambda x: np.mean(x.ret <= 2 * S[S.ret < 0].ret.median())
        mm = sm.OLS(S.ret.values, sm.add_constant(S[gate].values)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(S.mon)[0]})
        out[h] = (mm.params[1], mm.tvalues[1], tail(k), tail(s))
        print(f"  {h:11s} kept {len(k):5d}: mean {k.ret.mean():+.2%} win {np.mean(k.ret > 0):.1%} big-loss {tail(k):.1%} | skipped {len(s):5d}: mean {s.ret.mean():+.2%} win {np.mean(s.ret > 0):.1%} big-loss {tail(s):.1%} | kept - skipped {mm.params[1]:+.2%} [t {mm.tvalues[1]:+.1f}]")
    ok = all(h in out and out[h][0] > 0 for h in ('train 19-21', 'test 22+')) and out.get('all', (0, 0))[1] >= 2 and out['all'][2] <= out['all'][3]
    print(f"  -> {'PASS' if ok else 'fail'}"); return ok

if __name__ == '__main__':
    RAW = pd.read_pickle(SP + 'daily660.pkl')
    vx = yf.download('^VIX', start='2016-06-01', end='2026-12-09', progress=False, auto_adjust=False)['Close']; vx = vx.iloc[:, 0] if isinstance(vx, pd.DataFrame) else vx; vx.index = pd.to_datetime(vx.index).tz_localize(None)
    VR = (vx <= vx.rolling(20).mean()).astype(float)
    def vr_at(day): k = VR.index.searchsorted(day) - 1; return VR.iloc[k] if k >= 0 else np.nan
    res = {}
    # ---- options signal models (distinct flips per model tag and timeframe)
    M = pd.read_csv(MAIN + 'model_flips.csv', parse_dates=['entry']); M['day'] = M.entry.dt.normalize(); M['y'] = M.entry.dt.year; M['mon'] = M.entry.dt.strftime('%Y-%m')
    G = nr_table(sorted(M.tk.unique()), RAW)
    M['VR'] = [vr_at(d) for d in M.day]; M['NR'] = [gate_at(G, t, d) for t, d in zip(M.tk, M.day)]
    D = M.drop_duplicates(['tk', 'entry', 'tf'])
    for gate in ('VR', 'NR'):
        res[('options models, all', gate)] = evaluate(D, gate, f'OPTIONS MODELS (distinct flips), gate {gate}')
        for tag in sorted(M.tag.unique()):
            res[(f'options {tag}', gate)] = evaluate(M[M.tag == tag], gate, f'  model {tag}, gate {gate}')
    # ---- sub-$5 daily alert history
    S = pd.read_csv(MAIN.replace('live_data/', '') + 'flip_history.csv', parse_dates=['d']); S['ret'] = S.r; S['y'] = S.d.dt.year; S['mon'] = S.d.dt.strftime('%Y-%m')
    G2 = nr_table(sorted(S.tk.unique()), RAW)
    S['VR'] = [vr_at(d) for d in S.d]; S['NR'] = [gate_at(G2, t, d) for t, d in zip(S.tk, S.d)]
    for gate in ('VR', 'NR'): res[('sub-$5 daily', gate)] = evaluate(S, gate, f'SUB-$5 DAILY ALERT, gate {gate}')
    print('\nVERDICT 699: ' + ', '.join(f"{a} {g} {'PASS' if v else 'fail'}" for (a, g), v in res.items()))
