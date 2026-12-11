"""Report 697 (declared in IDEOLOGY.md 697): the high-probability selector as a slot book, with and without vol-relief gates. Daily MTM on closes, Rey's fills."""
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from sklearn.linear_model import LogisticRegression
import yfinance as yf
SPX = set(t.replace('.', '-') for t in json.load(open('sp500_tickers.json')))
COST = 0.0004

def metrics(eq, mask=None):
    r = eq.pct_change().fillna(0)
    if mask is not None: r = r[mask]
    if len(r) < 20: return dict(CAGR=np.nan, Sharpe=np.nan, MDD=np.nan, W12=np.nan, Calmar=np.nan)
    path = (1 + r).cumprod(); yrs = len(r) / 252; cagr = path.iloc[-1] ** (1 / yrs) - 1; mdd = (path / path.cummax() - 1).min()
    w12 = (path / path.shift(252) - 1).min() if len(path) > 252 else np.nan
    return dict(CAGR=cagr, Sharpe=r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan, MDD=mdd, W12=w12, Calmar=cagr / abs(mdd) if mdd < 0 else np.nan)

def book(trades, C, K, order='score', seed=0):
    """trades: DataFrame tk, t (entry day), exit, net, score. C: closes (days x names). Equal 1/K of equity per entry."""
    days = C.index; rets = C.pct_change().fillna(0); rng = np.random.default_rng(seed)
    by_entry = {d: g for d, g in trades.groupby('t')}; cash = 1.0; pos = {}; eq = []; taken = []; used = []
    for d in days:
        for tk in list(pos):                                   # mark to market
            p = pos[tk]
            if d > p['t']: p['val'] *= 1 + rets.at[d, tk]
        for tk in [k for k, p in pos.items() if p['exit'] == d]:  # exits at this close
            p = pos.pop(tk); cash += p['val'] * (1 - COST); taken.append(p['net'])
        E = cash + sum(p['val'] for p in pos.values())
        if d in by_entry:
            g = by_entry[d]; g = g[~g.tk.isin(pos)]
            g = g.sort_values('score', ascending=False) if order == 'score' else g.iloc[rng.permutation(len(g))]
            for _, r in g.iterrows():
                if len(pos) >= K: break
                if r.exit <= d or r.tk not in C.columns: continue
                amt = min(E / K, cash)
                if amt <= 0: break
                cash -= amt; pos[r.tk] = dict(t=d, exit=r.exit, val=amt * (1 - COST), net=r.net)
        eq.append(cash + sum(p['val'] for p in pos.values())); used.append(len(pos))
    return pd.Series(eq, index=days), np.array(taken), np.mean(used)

if __name__ == '__main__':
    T = pd.read_pickle(SP + 'tables695.pkl')['daily']; L = T[(T.px >= 5) & T.tk.isin(SPX)].copy()
    F = ['PUSH_Z', 'GAPSHARE', 'RVOL', 'RISK', 'ATRP', 'MKT', 'E_UP', 'E_DN', 'RS5']; tr = L.y.between(2019, 2021)
    X = L[F].astype(float).clip(-50, 50); med = X[tr].median(); mu = X[tr].fillna(med).mean(); sd = X[tr].fillna(med).std().replace(0, 1); Xs = ((X.fillna(med) - mu) / sd).values
    lg = LogisticRegression(C=0.5, max_iter=3000).fit(Xs[tr.values], (L[tr].net > 0).astype(int)); L['score'] = lg.predict_proba(Xs)[:, 1]; cut = L[tr].score.quantile(0.8)
    E = pd.read_pickle(SP + 'e682.pkl')[['tk', 't', 'exit']]; L = L.merge(E, on=['tk', 't'], how='inner')
    RAW = pd.read_pickle(SP + 'daily660.pkl'); names = sorted(set(L.tk))
    C = pd.concat({t: RAW[t].close for t in names}, axis=1); C.index = pd.to_datetime(C.index).tz_localize(None) if getattr(C.index, 'tz', None) else pd.to_datetime(C.index)
    C = C[(C.index >= '2017-06-01')].ffill()
    lr = np.log(C).diff(); rv10 = lr.rolling(10).std(); relief = (rv10 <= rv10.rolling(20).mean()).shift(1)
    vx = yf.download('^VIX', start='2016-06-01', end='2026-12-09', progress=False, auto_adjust=False)['Close']; vx = (vx.iloc[:, 0] if isinstance(vx, pd.DataFrame) else vx); vx.index = pd.to_datetime(vx.index).tz_localize(None)
    vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C.index).ffill()
    L['GATE_N'] = [bool(relief.at[t, tk]) if t in relief.index else False for tk, t in zip(L.tk, L.t)]; L['GATE_V'] = [bool(vrel.get(t, False)) for t in L.t]
    top = L[L.score >= cut]
    print(f"697: {len(L)} large-cap daily flips with exits ({L.t.min():%Y-%m} -> {L.t.max():%Y-%m}); selector cut {cut:.3f} -> top {len(top)} ({len(top) / len(L):.0%}); "
          f"top flips passing name relief {top.GATE_N.mean():.0%}, VIX relief {top.GATE_V.mean():.0%}, both {(top.GATE_N & top.GATE_V).mean():.0%}")
    idx = C.index; halves = {'train 19-21': (idx >= '2019-01-01') & (idx < '2022-01-01'), 'test 18+22-26': ((idx >= '2018-01-01') & (idx < '2019-01-01')) | (idx >= '2022-01-01')}
    eras = {'2018': (idx >= '2018-01-01') & (idx < '2019-01-01'), '19-21': halves['train 19-21'], '22-23': (idx >= '2022-01-01') & (idx < '2024-01-01'), '24-26': idx >= '2024-01-01'}
    out = {}
    for K in (6, 10):
        V = {'B0 all flips': (L, 'random'), 'B1 selector top 20%': (top, 'score'), 'B2 + name vol relief': (top[top.GATE_N], 'score'),
             'B3 + VIX relief': (top[top.GATE_V], 'score'), 'B4 + both': (top[top.GATE_N & top.GATE_V], 'score')}
        print(f"\n=== {K} slots ===")
        for lab, (D, order) in V.items():
            seeds = range(20) if order == 'random' else [0]; res = [book(D, C, K, order, s) for s in seeds]
            def avg(f):
                vals = [f(e) for e, _, _ in res]; return {k: np.nanmean([v[k] for v in vals]) for k in vals[0]}
            full = avg(lambda e: metrics(e, idx >= '2018-01-01')); hv = {h: avg(lambda e, m=m: metrics(e, m)) for h, m in halves.items()}; ev = {k: avg(lambda e, m=m: metrics(e, m)) for k, m in eras.items()}
            tk_ = np.concatenate([t for _, t, _ in res]); used = np.mean([u for _, _, u in res]); out[(K, lab)] = (full, hv, ev)
            print(f"{lab:22s} trades {len(tk_) / len(res):6.0f} | win {np.mean(tk_ > 0):.1%} | median {np.median(tk_):+.2%} | slots used {used:.1f}/{K} | 2018-26 CAGR {full['CAGR']:+.1%} Sharpe {full['Sharpe']:.2f} "
                  f"maxDD {full['MDD']:.1%} worst12m {full['W12']:+.1%} Calmar {full['Calmar']:.2f}")
            print('    halves: ' + ' | '.join(f"{h} CAGR {v['CAGR']:+.1%} DD {v['MDD']:.1%} Calmar {v['Calmar']:.2f}" for h, v in hv.items()))
            print('    eras:   ' + ' | '.join(f"{k} {v['CAGR']:+.1%} (DD {v['MDD']:.1%})" for k, v in ev.items()))
        b1 = out[(K, 'B1 selector top 20%')]
        for lab in ('B2 + name vol relief', 'B3 + VIX relief', 'B4 + both'):
            g = out[(K, lab)]; ok = all(g[1][h]['Calmar'] > b1[1][h]['Calmar'] and g[1][h]['MDD'] > b1[1][h]['MDD'] for h in halves) and g[1]['test 18+22-26']['CAGR'] >= 0.8 * b1[1]['test 18+22-26']['CAGR']
            print(f"  {lab} vs B1: {'PASS' if ok else 'fail'} (win-rate condition checked in the trade line)")
