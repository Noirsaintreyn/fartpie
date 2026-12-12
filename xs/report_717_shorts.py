"""Report 717 (declared in IDEOLOGY.md 717): does the 300-flip look-back learner spot good SHORTS on daily S&P bear flips; and are the long model's worst bull flips shortable.
Run from the repo root: python3 xs/report_717_shorts.py"""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_705_online_learner import build_wide, FW, F9, SPX
from report_707_learner_largecap import clean
from report_713_dealer_learner import online, naive, yclose
from report_713b_greeks_only import trailing_cut
from vector_pine import run_state_machine

SF = ['RISK_S', 'ATRP_S', 'RVOL_S', 'R1', 'R5', 'R20', 'GAP', 'HI252', 'LO252', 'RS5_S', 'MKT_S']
COSTS, BORROW = 0.0004, 0.005

def mstats(r):
    e = (1 + r).cumprod(); y = len(r) / 252; return r.mean() / r.std() * np.sqrt(252), e[-1] ** (1 / y) - 1, (e / np.maximum.accumulate(e) - 1).min()

def prate(L):
    ev = L.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0
    for d, g in L.groupby('t'):
        while p < len(ev) and ev[p][0] < d: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        b = gw / gn if gn else 0.3
        for ix, tk in zip(g.index, g.tk): pr[ix] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20)
    return pd.Series(pr)

if __name__ == '__main__':
    from report_697_highprob_book import book, metrics
    RAW = pd.read_pickle(SP + 'daily660.pkl'); spy = clean(RAW['SPY']); sr1 = spy.close.pct_change(); sr5 = spy.close.pct_change(5); rows = []
    for tk in sorted(SPX & set(RAW)):
        q = clean(RAW[tk])
        if len(q) < 300 or tk == 'SPY': continue
        reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); reg, lv, atr = np.asarray(reg), np.asarray(lv, float), np.asarray(atr, float)
        o, c, v, ix = q.open.values, q.close.values, q.volume.values.astype(float), q.index; n = len(q)
        for i in np.where((reg == -1) & (np.r_[0, reg[:-1]] != -1))[0]:
            if i < 260 or ix[i] < pd.Timestamp('2017-06-01') or c[i] < 5: continue
            j = i + 1
            while j < n and reg[j] == -1: j += 1
            done = j < n; j = min(j, n - 1); hold = (ix[j] - ix[i]).days
            rows.append(dict(tk=tk, t=ix[i], exit=ix[j] if done else pd.NaT, mark=ix[j], net=-(c[j] / c[i] - 1) - 2 * COSTS - BORROW * hold / 365,
                             RISK_S=(lv[i] - c[i]) / atr[i] if atr[i] > 0 else np.nan, ATRP_S=atr[i] / c[i], RVOL_S=v[i] / max(np.median(v[i - 20:i]), 1), R1=c[i] / c[i - 1] - 1, R5=c[i] / c[i - 5] - 1,
                             R20=c[i] / c[i - 20] - 1, GAP=o[i] / c[i - 1] - 1, HI252=c[i] / c[i - 251:i + 1].max() - 1, LO252=c[i] / c[i - 251:i + 1].min() - 1,
                             RS5_S=(c[i] / c[i - 5] - 1) - sr5.get(ix[i], np.nan), MKT_S=sr1.get(ix[i], np.nan)))
    L = pd.DataFrame(rows).sort_values('t').reset_index(drop=True); L['y'] = (L.net > 0).astype(int)
    print(f"717: {len(L)} daily S&P bear flips (px >= $5) from {L.t.min():%Y-%m-%d}; exited {L.exit.notna().mean():.0%}; all-flip short mean {L.net.mean():+.2%}, median {L.net.median():+.2%}, win {L.y.mean():.0%}", flush=True)
    L['exit_f'] = L.exit.fillna(pd.Timestamp('2100-01-01')); Lw = L.rename(columns={'exit': 'exit_raw', 'exit_f': 'exit'})
    Lw = build_wide(Lw, RAW); print('wide features built', flush=True)
    WF = FW[len(F9):]; FS = SF + WF
    X = Lw[FS].astype(float).replace([np.inf, -np.inf], np.nan).clip(-50, 50); Lw[FS] = X.fillna(X.median()); Lw['PRATE'] = prate(Lw)
    Lw['SC'] = online(Lw, 't', FS + ['PRATE']); print('scored', flush=True)
    Lw['p80'] = trailing_cut(Lw.t.values, Lw.SC.values, 365, .8); S = Lw[Lw.SC.notna() & Lw.p80.notna()].copy(); st = S.t.min(); S['y_'] = S.t.dt.year
    ERA = (('2018', (2018, 2018)), ('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))
    top = S.SC >= S.p80
    print(f"\nA candidates ({len(S)} scored from {st:%Y-%m-%d}): short mean net / win, top 20% vs all")
    print('  ' + ' | '.join(f"{n} {S[top & S.y_.between(a, b)].net.mean():+.2%} ({S[top & S.y_.between(a, b)].y.mean():.0%}) vs {S[S.y_.between(a, b)].net.mean():+.2%} ({S[S.y_.between(a, b)].y.mean():.0%})" for n, (a, b) in ERA))
    C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    Cs = (1 - C_.pct_change().fillna(0)).cumprod()                                                        # short position value path (daily-rebalanced short)
    vx = yclose('^VIX'); vhi = (vx > vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['INV'] = [bool(vhi.get(t, False)) for t in S.t]
    idx = C_.index; eras = {'19-21': (idx >= '2019-01-01') & (idx < '2022-01-01'), '22-23': (idx >= '2022-01-01') & (idx < '2024-01-01'), '24-26': idx >= '2024-01-01'}
    B = S.assign(exit=S.mark, score=S.SC)
    for lab, pool in (('NO GATE', B), ('INVERSE VIX GATE', B[B.INV])):
        eq, tk_, _ = book(pool[pool.SC >= pool.p80], Cs, 6, 'score'); f = metrics(eq, idx >= st); ev_ = {k: metrics(eq, m & (idx >= st))['CAGR'] for k, m in eras.items()}; r = eq.pct_change().fillna(0)[idx >= st]
        mon = r.index.to_period('M'); blocks = [np.where(mon == m)[0] for m in mon.unique()]; rng = np.random.default_rng(7); A = r.values
        bs = np.array([mstats(A[np.concatenate([blocks[k] for k in rng.integers(0, len(blocks), len(blocks))])])[0] for _ in range(3000)])
        rs = []
        for i in range(100):
            keep = np.random.default_rng(100 + i).random(len(pool)) < 0.2; e2, _, _ = book(pool[keep], Cs, 6, 'random', seed=i); rs.append(metrics(e2, idx >= st)['Sharpe'])
        rs = np.array(rs); ok = sum(x > 0 for x in ev_.values()) >= 2 and np.mean(bs > 0) >= .9 and f['Sharpe'] > np.quantile(rs, .9)
        print(f"\nB {lab}: short book 6 slots, learner top 20%: trades {len(tk_)} win {np.mean(tk_ > 0):.0%} avg {np.mean(tk_):+.2%} | CAGR {f['CAGR']:+.1%} Sharpe {f['Sharpe']:.2f} maxDD {f['MDD']:.1%} | eras " + ' '.join(f"{k} {x:+.1%}" for k, x in ev_.items()))
        print(f"  bootstrap P(Sharpe > 0) {np.mean(bs > 0):.0%} | C random 20% subsets: Sharpe median {np.median(rs):.2f}, 90th pct {np.quantile(rs, .9):.2f}, learner percentile {np.mean(rs < f['Sharpe']):.0%} -> {'PASS' if ok else 'FAIL'}", flush=True)
    # ---------------- D: shorting the long model's worst bull flips
    from report_705_online_learner import FW as FWL
    E = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); E['t'] = naive(E.t); E['exit'] = naive(E.exit); E['PRATE'] = prate(E)
    E['POOL'] = online(E, 't', FWL + ['PRATE']); E['p10'] = trailing_cut(E.t.values, E.POOL.values, 365, .1); E = E[E.POOL.notna() & E.p10.notna()]; E['y_'] = E.t.dt.year; bot = E.POOL <= E.p10
    print(f"\nD long POOL model's bottom 10% of bull flips: LONG mean net (shorting them makes money only if negative), median, vs all bull flips")
    print('  ' + ' | '.join(f"{n} {E[bot & E.y_.between(a, b)].net.mean():+.2%} (med {E[bot & E.y_.between(a, b)].net.median():+.2%}, n {int((bot & E.y_.between(a, b)).sum())}) vs {E[E.y_.between(a, b)].net.mean():+.2%}" for n, (a, b) in ERA))
