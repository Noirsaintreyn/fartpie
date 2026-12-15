"""Report 740 B (IDEOLOGY 740): AFML sample weights (uniqueness, |return|, both, decay) and probability bet sizing on the high-prob book (715 POOL)."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from report_689_reversal_regime import SP
from report_713_dealer_learner import naive, yclose
from report_713b_greeks_only import trailing_cut
from report_697_highprob_book import book as hbook, COST
from report_705_online_learner import FW
from report_740_afml_lc import verdict, mstats, ec, E3

def online_w(T, feats, window=300, weight=None):
    sc = pd.Series(np.nan, index=T.index); p0 = pd.Series(np.nan, index=T.index); ex = T.sort_values('exit'); xv = ex.exit.values; day = T.t.dt.normalize()
    for d in np.sort(day.unique()):
        Wn = ex.iloc[:np.searchsorted(xv, d)].tail(window); today = T.index[day == d]
        if len(Wn) < min(window, 300) or Wn.y.nunique() < 2: continue
        w = None
        if weight in ('uniq', 'both', 'decay'): w = Wn.UNIQ.values.copy()
        if weight in ('ret', 'both'): ar = np.abs(Wn.net.values); w = (ar / ar.mean()) * (w if w is not None else 1)
        if weight == 'decay': w = w * np.linspace(0.25, 1.0, len(Wn))
        if w is not None: w = w / w.mean()
        m_, s_ = Wn[feats].mean(), Wn[feats].std().replace(0, 1).fillna(1)
        lg = LogisticRegression(C=0.1, max_iter=500).fit((Wn[feats] - m_) / s_, Wn.y, sample_weight=w)
        sc[today] = lg.predict_proba((T.loc[today, feats] - m_) / s_)[:, 1]; p0[today] = Wn.y.mean()
    return sc, p0

def sbook(trades, C, K):
    """697 book with a size column m (fraction of a 1/K slot)"""
    days = C.index; rets = C.pct_change().fillna(0); by = {d: g for d, g in trades.groupby('t')}; cash = 1.0; pos = {}; eq = []; n = 0
    for d in days:
        for tk in list(pos):
            if d > pos[tk]['t']: pos[tk]['val'] *= 1 + rets.at[d, tk]
        for tk in [k for k, p in pos.items() if p['exit'] == d]: cash += pos.pop(tk)['val'] * (1 - COST)
        E = cash + sum(p['val'] for p in pos.values())
        if d in by:
            for _, r in by[d][~by[d].tk.isin(pos)].sort_values('score', ascending=False).iterrows():
                if len(pos) >= K: break
                if r.exit <= d or r.tk not in C.columns: continue
                amt = min(E / K * r.m, cash)
                if amt <= 0: break
                cash -= amt; pos[r.tk] = dict(t=d, exit=r.exit, val=amt * (1 - COST)); n += 1
        eq.append(cash + sum(p['val'] for p in pos.values()))
    return pd.Series(eq, index=days), n

if __name__ == '__main__':
    RAW = pd.read_pickle(SP + 'daily660.pkl')
    L = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
    ev = L.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0
    for d, g in L.groupby('t'):
        while p < len(ev) and ev[p][0] < d: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        b = gw / gn if gn else 0.3
        for ix, tk in zip(g.index, g.tk): pr[ix] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20)
    L['PRATE'] = pd.Series(pr); F = FW + ['PRATE']
    days = pd.bdate_range(L.t.min(), L.exit.max()); a = np.searchsorted(days.values, L.t.values); b = np.searchsorted(days.values, L.exit.values)
    cnt = np.zeros(len(days) + 1); np.add.at(cnt, a, 1); np.add.at(cnt, b + 1, -1); c = np.cumsum(cnt)[:-1]; inv = np.r_[0, np.cumsum(1 / np.maximum(c, 1))]
    L['UNIQ'] = (inv[b + 1] - inv[a]) / (b - a + 1)
    print(f"740 B: {len(L)} S&P daily flips; mean concurrency {c[c > 0].mean():.0f} open flips per day; mean uniqueness {L.UNIQ.mean():.3f}", flush=True)
    V = {'POOL': dict(), 'POOL_UNIQ': dict(weight='uniq'), 'POOL_RET': dict(weight='ret'), 'POOL_BOTH': dict(weight='both'), 'POOL_DECAY': dict(window=1500, weight='decay')}
    for v, kw in V.items():
        L[v], L[v + '_p0'] = online_w(L, F, **kw); L[v + '_c'] = trailing_cut(L.t.values, L[v].values, 365, .8); L[v + '_m50'] = trailing_cut(L.t.values, L[v].values, 365, .5)
        print('  scored', v, flush=True)
    cols = [x for v in V for x in (v, v + '_c')]; S = L[L[cols].notna().all(axis=1)].copy(); st = S.t.min()
    C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    vx = yclose('^VIX'); vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
    idx = C_.index; R = {}; bd = idx[idx >= st]
    print(f"  book from {st:%Y-%m-%d} (all variants scored)")
    for v in V:
        B0 = S[(S[v] >= S[v + '_c']) & S.GATE].assign(score=lambda d, v=v: d[v]); eq, tk_, _ = hbook(B0, C_, 6, 'score'); r = eq.pct_change().fillna(0)[idx >= st]; R[v] = r; c = mstats(r)
        print(f"  {v:11s} trades {len(tk_):4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3), flush=True)
    for nm, v in (('POOL_SIZE', 'POOL'), ('BOTH_SIZE', 'POOL_BOTH')):
        p = S[v].clip(1e-4, 1 - 1e-4); z = (p - S[v + '_p0']) / np.sqrt(p * (1 - p)); S['m'] = 2 * norm.cdf(z) - 1
        B0 = S[(S[v] >= S[v + '_m50']) & (S.m > 0) & S.GATE].assign(score=lambda d, v=v: d[v]); eq, n = sbook(B0, C_, 6); r = eq.pct_change().fillna(0)[idx >= st]; R[nm] = r; c = mstats(r)
        print(f"  {nm:11s} trades {n:4d} (mean size {B0.m.mean():.2f} of a slot) | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3), flush=True)
    for v in [x for x in R if x != 'POOL']:
        ok, ne, pb = verdict(R[v], R['POOL'], bd, vol_match=v.endswith('SIZE')); c, cb = mstats(R[v]), mstats(R['POOL'])
        print(f"  {v} vs POOL: Sharpe {c[0]:.2f} vs {cb[0]:.2f}, DD {c[2]:.1%} vs {cb[2]:.1%}, eras {ne}/3, P {pb:.0%} -> {'PASS' if ok else 'fail'}")
    pd.to_pickle(pd.DataFrame(R), SP + 'r740_hp.pkl')
