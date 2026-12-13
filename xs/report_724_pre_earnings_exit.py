"""Report 724 (declared in IDEOLOGY.md 724): exit daily bull positions at the close before a known earnings reaction when they sit near the vector stop.
Run from the repo root."""
import sys, numpy as np, pandas as pd, warnings
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import clean
from report_713_dealer_learner import online, naive, yclose
from report_713b_greeks_only import trailing_cut
from vector_pine import run_state_machine

NEAR, FAR, COST = 2.6, 4.96, 0.0004
ERA = (('2018', (2018, 2018)), ('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))

def mstats(r):
    r = np.asarray(r); e = np.cumprod(1 + r); y = len(r) / 252; return r.mean() / r.std() * np.sqrt(252), e[-1] ** (1 / y) - 1, (e / np.maximum.accumulate(e) - 1).min()

if __name__ == '__main__':
    from report_697_highprob_book import book, metrics
    from report_705_online_learner import FW
    L = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
    RAW = pd.read_pickle(SP + 'daily660.pkl'); E = pd.read_pickle(SP + 'earn690.pkl'); E['acc'] = pd.to_datetime(E.acc, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    info = {}; chk = []
    for tk, g in L.groupby('tk'):
        q = clean(RAW[tk]); ix = q.index; c = q.close.values
        reg, lvl, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); lvl, atr = np.asarray(lvl, float), np.asarray(atr, float)
        a = E[E.tk == tk].acc; rx = np.array([], int)
        if len(a):
            day = a.dt.normalize().values; late = ((a.dt.hour * 60 + a.dt.minute) >= 960).values
            rx = np.unique(np.where(late, np.searchsorted(ix.values, day, side='right'), np.searchsorted(ix.values, day, side='left'))); rx = rx[rx < len(ix)]
        for r_ in g.itertuples():
            i, j = ix.searchsorted(r_.t), ix.searchsorted(r_.exit)
            if i >= len(ix) or j >= len(ix) or ix[i] != r_.t or ix[j] != r_.exit: continue
            chk.append(abs((c[j] / c[i] - 1 - 2 * COST) - r_.net) < 1e-3); ks = rx[(rx > i) & (rx <= j)]
            if not len(ks): info[r_.Index] = dict(has=False); continue
            k = ks[0]; p = k - 1; rd = (c[p] - (lvl[p] - 0.35 * atr[p])) / atr[p] if atr[p] > 0 else np.nan
            info[r_.Index] = dict(has=True, kday=ix[k], pday=ix[p], RISKD=rd, net_exit=c[p] / c[i] - 1 - 2 * COST, pre=c[p] / c[i] - 1)
    I = pd.DataFrame.from_dict(info, orient='index'); L = L.join(I); L['has'] = L.has.fillna(False).astype(bool)
    print(f"724: {len(L)} daily bull flips; net reproduced from bars on {np.mean(chk):.1%}; flips with earnings inside the hold {L.has.mean():.0%}")
    H = L[L.has & L.RISKD.notna()].copy(); H['yr'] = H.t.dt.year; H['mon'] = H.kday.dt.strftime('%Y-%m'); H['d'] = H.net_exit - H.net
    H['RT'] = np.where(H.RISKD < NEAR, 'NEAR', np.where(H.RISKD > FAR, 'FAR', 'MID'))
    print('\n(1) trade level, flips holding through earnings: exit-before minus hold (net), by distance to the vector stop at the prior close')
    for rt in ('NEAR', 'MID', 'FAR'):
        z = H[H.RT == rt]; z = z.assign(one=1.0); t = smf.ols('d ~ 1', z).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(z.mon)[0]}).tvalues['Intercept']
        print(f"  {rt:4s} n {len(z):5d} | hold mean {z.net.mean():+.2%} (median {z.net.median():+.2%}) vs exit-before {z.net_exit.mean():+.2%} (median {z.net_exit.median():+.2%}) | exit minus hold {z.d.mean():+.2%} (t {t:+.1f}) | eras "
              + ' '.join(f"{n} {z[z.yr.between(a, b)].d.mean():+.2%}" for n, (a, b) in ERA))
    # (2) the live high-prob book
    ev = L.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0
    for d, g in L.groupby('t'):
        while p < len(ev) and ev[p][0] < d: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        b = gw / gn if gn else 0.3
        for ix_, tk in zip(g.index, g.tk): pr[ix_] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20)
    L['PRATE'] = pd.Series(pr); L['POOL'] = online(L, 't', FW + ['PRATE']); L['p80'] = trailing_cut(L.t.values, L.POOL.values, 365, .8)
    S = L[L.POOL.notna() & L.p80.notna()].copy(); st = S.t.min()
    C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    vx = yclose('^VIX'); vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
    B0 = S[(S.POOL >= S.p80) & S.GATE].assign(score=lambda d: d.POOL); idx = C_.index
    eras = {'19-21': (idx >= '2019-01-01') & (idx < '2022-01-01'), '22-23': (idx >= '2022-01-01') & (idx < '2024-01-01'), '24-26': idx >= '2024-01-01'}
    def variant(D, rule):
        D = D.copy(); m = D.has & D.RISKD.notna() & (rule(D))
        D.loc[m, 'exit'] = D.loc[m, 'pday']; D.loc[m, 'net'] = D.loc[m, 'net_exit']; return D, int(m.sum())
    V = {'HOLD': (B0, 0), 'EXIT_NEAR': variant(B0, lambda D: D.RISKD < NEAR), 'EXIT_ALL': variant(B0, lambda D: D.RISKD > -1e9)}; Bk, R = {}, {}
    print(f"\n(2) high-prob book (POOL top 20%, VIX gate, 6 slots) from {st:%Y-%m-%d}; candidates {len(B0)}, with earnings inside the hold {int(B0.has.sum())}")
    for nm, (D, nx) in V.items():
        eq, tk_, _ = book(D, C_, 6, 'score'); f = metrics(eq, idx >= st); ev_ = {k: metrics(eq, m & (idx >= st))['CAGR'] for k, m in eras.items()}; Bk[nm] = (f, ev_); R[nm] = eq.pct_change().fillna(0)[idx >= st]
        print(f"  {nm:9s} early exits applied to {nx:3d} candidates | trades {len(tk_)} win {np.mean(tk_ > 0):.0%} | CAGR {f['CAGR']:+.1%} Sharpe {f['Sharpe']:.2f} maxDD {f['MDD']:.1%} | eras " + ' '.join(f"{k} {v:+.1%}" for k, v in ev_.items()))
    Rm = pd.DataFrame(R); mon = Rm.index.to_period('M'); blocks = [np.where(mon == m)[0] for m in mon.unique()]; g = np.random.default_rng(7); A = Rm.values
    O = pd.DataFrame([[mstats(A[ix_, j])[0] for j in range(A.shape[1])] for ix_ in (np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))]) for _ in range(5000))], columns=Rm.columns)
    b = Bk['HOLD']
    for nm in ('EXIT_NEAR', 'EXIT_ALL'):
        x = Bk[nm]; ne = sum(x[1][e] >= b[1][e] for e in eras); pb = np.mean(O[nm] > O.HOLD); ok = x[0]['Sharpe'] > b[0]['Sharpe'] and x[0]['MDD'] >= b[0]['MDD'] and ne >= 2 and pb >= .8
        print(f"  {nm} vs HOLD: Sharpe {x[0]['Sharpe']:.2f} vs {b[0]['Sharpe']:.2f}, maxDD {x[0]['MDD']:.1%} vs {b[0]['MDD']:.1%}, eras >= {ne}/3, bootstrap P(better) {pb:.0%}" + (f" -> {'WIRE' if ok else 'do not wire'}" if nm == 'EXIT_NEAR' else ' (reference)'))
