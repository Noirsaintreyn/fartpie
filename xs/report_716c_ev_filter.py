"""Report 716c (declared in IDEOLOGY.md 716c): EV300 as a loser filter inside the POOL book. Run from the repo root."""
import sys, glob, os, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_713_dealer_learner import online, naive, yclose, prior
from report_713b_greeks_only import trailing_cut
from report_716_payoff import VOLX, f_ev, walk, mstats

if __name__ == '__main__':
    from report_697_highprob_book import book, metrics
    from report_705_online_learner import FW
    L = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
    ev = L.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0
    for d, g in L.groupby('t'):
        while p < len(ev) and ev[p][0] < d: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        b = gw / gn if gn else 0.3
        for ix, tk in zip(g.index, g.tk): pr[ix] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20)
    L['PRATE'] = pd.Series(pr)
    RAW = pd.read_pickle(SP + 'daily660.pkl'); IV = {}
    for f in glob.glob('/home/claude/wt_main/live_data/gex/*.csv'):
        q = pd.read_csv(f, parse_dates=['date']).set_index('date').sort_index(); q.index = naive(q.index); IV[os.path.basename(f)[:-4]] = q.atm_iv.where(q.atm_iv > 0).dropna()
    rows = []
    for tk, g in L.groupby('tk'):
        c = RAW[tk].close.copy(); c.index = naive(c.index); c = c[c > 0].dropna(); r = np.log(c).diff(); r2 = r ** 2
        h1, h5, h22 = np.log(r.abs() + 1e-3), np.log(np.sqrt(r2.rolling(5).mean()) + 1e-4), np.log(np.sqrt(r2.rolling(22).mean()) + 1e-4); rv22a = np.sqrt(r2.rolling(22).mean() * 252)
        for ix, t in zip(g.index, g.t):
            iv = prior(IV[tk], t) if tk in IV else np.nan; rv = prior(rv22a, t)
            rows.append(dict(ix=ix, HRV1=prior(h1, t), HRV5=prior(h5, t), HRV22=prior(h22, t), IVS=iv, IVRV=iv / rv if pd.notna(iv) and rv > 0 else np.nan))
    L = L.join(pd.DataFrame(rows).set_index('ix'))
    vix = yclose('^VIX'); spy = RAW['SPY'].close.copy(); spy.index = naive(spy.index); srv = np.sqrt((np.log(spy).diff() ** 2).rolling(22).mean() * 252) * 100
    L['LVIX'] = [np.log(prior(vix, t)) for t in L.t]; vr = (vix / srv.reindex(vix.index).ffill()).dropna(); L['VIXRV'] = [prior(vr, t) for t in L.t]
    L['HASIV'] = L.IVS.notna().astype(float); print('coverage: ' + ', '.join(f"{k} {L[k].notna().mean():.0%}" for k in VOLX), flush=True)
    for k in ('IVS', 'IVRV'): L[k] = L[k].clip(0, 5).fillna(0)
    for k in ('HRV1', 'HRV5', 'HRV22', 'LVIX', 'VIXRV'): L[k] = L[k].clip(-20, 20).fillna(L[k].median())
    PF = FW + ['PRATE']; PV = PF + VOLX
    L['POOL'] = online(L, 't', PF); L['EV300'] = walk(L, PV, 300, f_ev); print('scored', flush=True)
    L['y_'] = L.t.dt.year
    for c in ('POOL', 'EV300'): L[c + '_p80'] = trailing_cut(L.t.values, L[c].values, 365, .8)
    L['EV_q'] = np.nan; tt = L.t.values; v = L.EV300.values; qs = np.full((len(L), 4), np.nan)
    for d in np.unique(tt):
        a, b = np.searchsorted(tt, d - np.timedelta64(365, 'D')), np.searchsorted(tt, d); w = v[a:b]; w = w[~np.isnan(w)]
        if len(w) >= 100: qs[tt == d] = np.quantile(w, [.2, .4, .6, .8])
    L['EV_q'] = np.where(np.isnan(qs[:, 0]) | np.isnan(v), np.nan, (v[:, None] >= qs).sum(axis=1) + 1); L['EV_med'] = qs[:, 1] * 0 + np.nan
    med = np.full(len(L), np.nan)
    for d in np.unique(tt):
        a, b = np.searchsorted(tt, d - np.timedelta64(365, 'D')), np.searchsorted(tt, d); w = v[a:b]; w = w[~np.isnan(w)]
        if len(w) >= 100: med[tt == d] = np.median(w)
    L['EV_med'] = med
    S = L[L[['POOL', 'POOL_p80', 'EV300', 'EV_med', 'EV_q']].notna().all(axis=1)].copy(); st = S.t.min()
    ERA = (('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))
    print(f"716c: {len(S)} candidates from {st:%Y-%m-%d}. Mean net / win by EV300 quintile (1 = lowest EV):")
    for n, (a, b) in ERA:
        x = S[S.y_.between(a, b)]; g = x.groupby('EV_q').agg(net=('net', 'mean'), win=('y', 'mean'), n=('y', 'size'), med=('net', 'median'))
        print(f"  {n}: " + ' | '.join(f"Q{int(q)} {r.net:+.1%} (med {r.med:+.1%}, win {r.win:.0%}, n {int(r.n)})" for q, r in g.iterrows()))
    top = S[S.POOL >= S.POOL_p80]; print('  inside POOL top 20%, EV bottom half vs top half mean net: ' + ' | '.join(f"{n} {top[top.y_.between(a, b) & (top.EV300 < top.EV_med)].net.mean():+.1%} vs {top[top.y_.between(a, b) & (top.EV300 >= top.EV_med)].net.mean():+.1%}" for n, (a, b) in ERA))
    C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    vrel = (vix <= vix.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
    idx = C_.index; eras = {'19-21': (idx >= '2019-01-01') & (idx < '2022-01-01'), '22-23': (idx >= '2022-01-01') & (idx < '2024-01-01'), '24-26': idx >= '2024-01-01'}
    V = {'POOL': S[(S.POOL >= S.POOL_p80) & S.GATE], 'POOL_EVF': S[(S.POOL >= S.POOL_p80) & S.GATE & (S.EV300 >= S.EV_med)]}; Bk, R = {}, {}
    print(f'\nBook, 6 slots, VIX gate, POOL order, from {st:%Y-%m-%d}')
    for c, D in V.items():
        eq, tk_, _ = book(D.assign(score=D.POOL), C_, 6, 'score'); full = metrics(eq, idx >= st); ev_ = {k: metrics(eq, m & (idx >= st)) for k, m in eras.items()}; Bk[c] = (full, ev_); R[c] = eq.pct_change().fillna(0)[idx >= st]
        print(f"  {c:8s} trades {len(tk_):4d} win {np.mean(tk_ > 0):.0%} avg {np.mean(tk_):+.1%} | CAGR {full['CAGR']:+.1%} Sharpe {full['Sharpe']:.2f} maxDD {full['MDD']:.1%} | eras " + ' '.join(f"{k} {v['CAGR']:+.1%}" for k, v in ev_.items()))
    Rm = pd.DataFrame(R); mon = Rm.index.to_period('M'); blocks = [np.where(mon == m)[0] for m in mon.unique()]; rng = np.random.default_rng(7); A = Rm.values; out = []
    for _ in range(5000):
        ix = np.concatenate([blocks[k] for k in rng.integers(0, len(blocks), len(blocks))]); out.append([mstats(A[ix, j])[0] for j in range(2)])
    O = pd.DataFrame(out, columns=Rm.columns); b, g = Bk['POOL'], Bk['POOL_EVF']; ne = sum(g[1][e]['CAGR'] >= b[1][e]['CAGR'] for e in eras); pb = np.mean(O.POOL_EVF > O.POOL)
    ok = g[0]['Sharpe'] > b[0]['Sharpe'] and g[0]['MDD'] >= b[0]['MDD'] and ne >= 2 and pb >= .8
    print(f"  POOL_EVF vs POOL: Sharpe {g[0]['Sharpe']:.2f} vs {b[0]['Sharpe']:.2f}, maxDD {g[0]['MDD']:.1%} vs {b[0]['MDD']:.1%}, eras >= {ne}/3, bootstrap P(better) {pb:.0%} -> {'REPLACE' if ok else 'keep POOL'}")
