"""Report 751 (IDEOLOGY 751): council of experts - recent trade histories of other systems (TF vector flips, EMA crosses, RSI2) + options + vol, on the 720 pooled long flips."""
import os, sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from joblib import Parallel, delayed
from report_689_reversal_regime import SP
from report_707_learner_largecap import clean
from report_713_dealer_learner import online, naive
from report_718_intraday_learner import day_cut, mstats
from report_720_forest_runners import FEATS as F720
from report_740_afml_lc import build as build740, wbook, verdict, ec, E3, ogbm
from vector_pine import run_state_machine
COST = 0.001; TFS = ('15m', '1h', '4h'); EMAS = (20, 50, 100, 200)

def rsi(c, n):
    d = c.diff(); up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean(); return 100 - 100 / (1 + up / dn)

def sys_trades(q, tk):
    c = q.close; out = []
    for n in EMAS:
        e = c.ewm(span=n, adjust=False).mean(); above = (c > e).values; i = 1
        while i < len(c):
            if above[i] and not above[i - 1] and i > n:
                j = i + 1
                while j < len(c) and above[j]: j += 1
                if j >= len(c): break
                out.append((f'EMA{n}', tk, c.index[i], c.index[j], c.iloc[j] / c.iloc[i] - 1 - 2 * COST)); i = j
            else: i += 1
    r2 = rsi(c, 2).values; i = 1
    while i < len(c):
        if r2[i] < 10:
            j = i + 1
            while j < len(c) and r2[j] <= 70: j += 1
            if j >= len(c): break
            out.append(('RSI2', tk, c.index[i], c.index[j], c.iloc[j] / c.iloc[i] - 1 - 2 * COST)); i = j + 1
        else: i += 1
    reg = np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0])
    for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
        k = i + 1
        while k < len(reg) and reg[k] == 1: k += 1
        if k < len(reg): out.append(('VD', tk, c.index[i], c.index[k], c.iloc[k] / c.iloc[i] - 1 - 2 * COST))
    return out

def memory(times, ex_t, ex_net, n=300):
    """mean net and win of the last n trades with exit < time"""
    o = np.argsort(ex_t); et, nt = ex_t[o], ex_net[o]; cs = np.r_[0, np.cumsum(nt)]; cw = np.r_[0, np.cumsum(nt > 0)]
    k = np.searchsorted(et, times, side='left'); lo = np.maximum(0, k - n); cnt = k - lo
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(cnt >= min(n, 30), (cs[k] - cs[lo]) / cnt, np.nan), np.where(cnt >= min(n, 30), (cw[k] - cw[lo]) / cnt, np.nan)

if __name__ == '__main__':
    T = build740(); RAW = pd.read_pickle(SP + 'daily660.pkl'); names = sorted(T.tk.unique())
    rows = []; state = {}
    for tk in names:
        q = clean(RAW[tk]).dropna(subset=['open', 'high', 'low', 'close']); q.index = naive(pd.DatetimeIndex(q.index)); q = q[~q.index.duplicated()].sort_index()
        rows += sys_trades(q, tk); c = q.close
        st = pd.DataFrame({f'DE{n}': c / c.ewm(span=n, adjust=False).mean() - 1 for n in EMAS}); st['RSI2'] = rsi(c, 2); st['RSI14'] = rsi(c, 14); state[tk] = st.shift(1)   # known at the prior close
    S = pd.DataFrame(rows, columns=['sys', 'tk', 'inn', 'out', 'net'])
    print('751 system trades on the 54 names (daily, 10bp/side): ' + ', '.join(f"{k} n {len(g)} mean {g.net.mean():+.2%} win {(g.net > 0).mean():.0%}" for k, g in S.groupby('sys')), flush=True)
    ft = T.t.values.astype('datetime64[ns]'); fd = T.t.dt.normalize().values.astype('datetime64[ns]')
    for k, g in S.groupby('sys'):                                         # daily systems: exits strictly before the flip's date (closed by the prior close)
        m, w = memory(fd, g.out.values.astype('datetime64[ns]'), g.net.values); T[f'U_{k}'] = m; T[f'UW_{k}'] = w
    for tf in TFS:                                                         # intraday TF memory: flips of that timeframe exited before the flip time
        g = T[T.tf == tf]; m, w = memory(ft, g.exit.values.astype('datetime64[ns]'), g.net.values); T[f'TFM_{tf}'] = m; T[f'TFW_{tf}'] = w
    T['TFM_D'], T['TFW_D'] = T['U_VD'], T['UW_VD']
    for k in [f'EMA{n}' for n in EMAS] + ['RSI2']:                         # name's own last 5 trades of each system
        T[f'N_{k}'] = np.nan; g = S[S.sys == k]
        for tk, gg in g.groupby('tk'):
            ix = T.index[T.tk == tk]; m, _ = memory(fd[ix], gg.out.values.astype('datetime64[ns]'), gg.net.values, n=5); T.loc[ix, f'N_{k}'] = m
    for tk in names:
        ix = T.index[T.tk == tk]; st = state[tk]; j = st.index.searchsorted(T.loc[ix, 't'].dt.normalize().values, side='right') - 1
        for c in st.columns: T.loc[ix, c] = np.where(j >= 0, st[c].values[np.clip(j, 0, None)], np.nan)
    EXP = [c for c in T.columns if c.startswith(('U_', 'UW_', 'TFM_', 'TFW_', 'N_', 'DE'))] + ['RSI2', 'RSI14', 'PRATE', 'HWIN', 'HN']
    OPT = [f for f in F720 if f in ('IVS', 'OWNGEX', 'OWNDEX', 'OWNVAN', 'OWNCHM', 'GEX', 'DEX', 'VAN', 'CHM', 'VTS', 'VVIX', 'VRP', 'VIXZ', 'OWNCTA', 'SKEW')]
    VOL = [f for f in ('ATRP', 'HRV1', 'HRV5', 'HRV22', 'DATRP') if f in T.columns]
    F = EXP + OPT + VOL + ['TF_' + tf for tf in TFS]; X = T[F].astype(float).replace([np.inf, -np.inf], np.nan).clip(-50, 50); T[F] = X.fillna(X.median()).fillna(0)
    print(f"  inputs: {len(EXP)} expert / memory, {len(OPT)} options, {len(VOL)} vol", flush=True)
    T['TREND_ON'] = np.nan; um = pd.Series(T.U_EMA50.values, index=T.t); med = um.rolling('365D', min_periods=200).median().values; T['TREND_ON'] = (T.U_EMA50.values > med).astype(float); T.loc[np.isnan(med), 'TREND_ON'] = np.nan
    print('  per-flip mean net by TREND_ON (EMA50 systems paying lately) and era: ' + ' | '.join(f"{tf}: " + ' '.join(f"{e} {T[(T.tf == tf) & (T.TREND_ON == 1) & T.t.dt.year.between(a, b)].net.mean():+.2%}/{T[(T.tf == tf) & (T.TREND_ON == 0) & T.t.dt.year.between(a, b)].net.mean():+.2%}" for e, (a, b) in E3) for tf in TFS), flush=True)
    res = Parallel(n_jobs=2)(delayed(f)(*a) for f, a in ((online, (T, 't', F)), (ogbm, (T, F))))
    T['COUNCIL_LR'] = res[0]; T['COUNCIL_GBM'] = res[1][0] if isinstance(res[1], tuple) else res[1]
    G = pd.read_pickle(SP + 'c740/G300.pkl'); T['G300'] = G.s
    for tf in TFS:
        Q = T[T.tf == tf].copy(); cd = 365 if tf == '4h' else 90
        for v in ('COUNCIL_LR', 'COUNCIL_GBM', 'G300'): Q[v + '_c'] = day_cut(Q, v, days=cd)
        S2 = Q[Q[['COUNCIL_LR_c', 'COUNCIL_GBM_c', 'G300_c']].notna().all(axis=1) & Q.TREND_ON.notna()].copy(); bd = pd.bdate_range(S2.t.min().normalize(), S2.exit.max().normalize())
        ra, na = wbook(S2, 'net', bd, rng=np.random.default_rng(1)); ca = mstats(ra)
        rnd = np.quantile([mstats(wbook(S2[np.random.default_rng(200 + i).random(len(S2)) < .2], 'net', bd, rng=np.random.default_rng(300 + i))[0])[0] for i in range(50)], .9)
        print(f"\n751 {tf} books from {S2.t.min():%Y-%m-%d} ({len(S2)} flips): ALL trades {na} CAGR {ca[1]:+.1%} Sharpe {ca[0]:.2f} maxDD {ca[2]:.1%} | " + ' '.join(f"{e} {ec(ra, a, b):+.1%}" for e, (a, b) in E3) + f" | rand-20% 90th {rnd:.2f}")
        V = {'TREND_ON': (S2[S2.TREND_ON == 1], dict(rng=np.random.default_rng(1)), False), 'COUNCIL_LR': (S2[S2.COUNCIL_LR >= S2.COUNCIL_LR_c], {}, True),
             'COUNCIL_GBM': (S2[S2.COUNCIL_GBM >= S2.COUNCIL_GBM_c], {}, True), 'G300 (ref)': (S2[S2.G300 >= S2.G300_c], {}, True)}
        for nm, (Dd, kw, learner) in V.items():
            key = nm.split(' ')[0] if learner else 'net'; r, n = wbook(Dd, key, bd, **kw); c = mstats(r); ok, ne, p = verdict(r, ra, bd); ok = ok and (c[0] > rnd if learner else True)
            print(f"  {nm:11s} trades {n:5d} mean net {Dd.net.mean():+.2%} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
                  + f" | eras {ne}/3, P {p:.0%} -> {('PASS' if ok else 'fail') if 'ref' not in nm else 'reference'}", flush=True)
    from sklearn.ensemble import GradientBoostingClassifier
    m = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=.05, random_state=0).fit(T[F].values, T.y.values)
    print('\n  descriptive (one tree on all flips): top inputs ' + ', '.join(f"{k} {v:.0%}" for k, v in pd.Series(m.feature_importances_, index=F).sort_values(ascending=False).head(10).items()))
