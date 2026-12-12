"""Report 716 (declared in IDEOLOGY.md 716): predict the SIZE of the payoff on the look-back, with ATRP + HAR realised vol + implied vol.
S&P daily high-prob flips (e705), point in time. Run from the repo root: python3 xs/report_716_payoff.py"""
import sys, glob, os, numpy as np, pandas as pd, warnings
from scipy.stats import spearmanr
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_713_dealer_learner import online, naive, yclose, prior
from report_713b_greeks_only import trailing_cut
from sklearn.linear_model import LogisticRegression, Ridge

VOLX = ['HRV1', 'HRV5', 'HRV22', 'IVS', 'IVRV', 'HASIV', 'LVIX', 'VIXRV']
ERA = (('2018', (2018, 2018)), ('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))

def std(Wn, X, feats):
    m_, s_ = Wn[feats].mean(), Wn[feats].std().replace(0, 1).fillna(1); return (Wn[feats] - m_) / s_, (X[feats] - m_) / s_

def f_reg(Wn, X, feats):
    a, b = std(Wn, X, feats); lo, hi = Wn.net.quantile([.01, .99]); return Ridge(alpha=10).fit(a, Wn.net.clip(lo, hi)).predict(b)

def f_ev(Wn, X, feats):
    a, b = std(Wn, X, feats); p = LogisticRegression(C=0.1, max_iter=500).fit(a, Wn.y).predict_proba(b)[:, 1]
    w, l = Wn.y.values == 1, Wn.y.values == 0
    g = np.expm1(Ridge(alpha=10).fit(a[w], np.log1p(Wn.net.values[w])).predict(b)).clip(0, None); lo = Ridge(alpha=10).fit(a[l], -Wn.net.values[l]).predict(b).clip(0, None)
    return p * g - (1 - p) * lo

def walk(T, feats, window, fn):
    sc = pd.Series(np.nan, index=T.index); ex = T.sort_values('exit'); xv = ex.exit.values; day = T.t.dt.normalize()
    for d in np.sort(day.unique()):
        n = np.searchsorted(xv, d); today = T.index[day == d]
        if n < window: continue
        Wn = ex.iloc[n - window:n]
        if Wn.y.nunique() == 2: sc[today] = fn(Wn, T.loc[today], feats)
    return sc

def mstats(r):
    e = (1 + r).cumprod(); y = len(r) / 252; return r.mean() / r.std() * np.sqrt(252), e[-1] ** (1 / y) - 1, (e / np.maximum.accumulate(e) - 1).min()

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
    L['POOL'] = online(L, 't', PF); print('scored POOL', flush=True)
    L['POOLV'] = online(L, 't', PV); print('scored POOLV', flush=True)
    L['REG300'] = walk(L, PV, 300, f_reg); print('scored REG300', flush=True)
    L['REG1000'] = walk(L, PV, 1000, f_reg); print('scored REG1000', flush=True)
    L['EV300'] = walk(L, PV, 300, f_ev); print('scored EV300', flush=True)
    M = ['POOL', 'POOLV', 'REG300', 'REG1000', 'EV300']; L['y_'] = L.t.dt.year; L['mon'] = L.t.dt.strftime('%Y-%m')
    for c in M: L[c + '_p80'] = trailing_cut(L.t.values, L[c].values, 365, .8); L[c + '_p90'] = trailing_cut(L.t.values, L[c].values, 365, .9)
    S = L[L[[c for m in M for c in (m, m + '_p80', m + '_p90')]].notna().all(axis=1)].copy(); st = S.t.min()
    print(f"\n716: {len(S)} candidate flips, common scored sample from {st:%Y-%m-%d}")
    for c in M:
        ic = S.groupby('mon').apply(lambda g: spearmanr(g[c], g.net)[0] if len(g) >= 10 else np.nan).dropna(); icy = pd.Series(ic.values, index=pd.to_datetime(ic.index).year)
        top = S[c] >= S[c + '_p90']
        print(f"  {c:7s} monthly IC {ic.mean():+.3f} (t {ic.mean() / ic.std() * np.sqrt(len(ic)):+.1f}) | eras " + ' '.join(f"{n} {icy[(icy.index >= a) & (icy.index <= b)].mean():+.3f}" for n, (a, b) in ERA)
              + ' | top decile minus all: ' + ' '.join(f"{n} {S[top & S.y_.between(a, b)].net.mean() - S[S.y_.between(a, b)].net.mean():+.1%}" for n, (a, b) in ERA) + f" | top-decile win {S[top].y.mean():.0%} vs all {S.y.mean():.0%}")
    C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    vrel = (vix <= vix.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
    idx = C_.index; eras = {'2018': (idx >= '2018-01-01') & (idx < '2019-01-01'), '19-21': (idx >= '2019-01-01') & (idx < '2022-01-01'), '22-23': (idx >= '2022-01-01') & (idx < '2024-01-01'), '24-26': idx >= '2024-01-01'}
    Bk, R = {}, {}; print(f'\nBook, 6 slots, VIX gate, top 20% of each score, from {st:%Y-%m-%d}')
    for c in M:
        eq, tk_, _ = book(S[(S[c] >= S[c + '_p80']) & S.GATE].assign(score=lambda d, c=c: d[c]), C_, 6, 'score'); full = metrics(eq, idx >= st); ev_ = {k: metrics(eq, m & (idx >= st)) for k, m in eras.items()}
        Bk[c] = (full, ev_); R[c] = eq.pct_change().fillna(0)[idx >= st]
        print(f"  {c:7s} trades {len(tk_):4d} win {np.mean(tk_ > 0):.0%} avg {np.mean(tk_):+.1%} | CAGR {full['CAGR']:+.1%} Sharpe {full['Sharpe']:.2f} maxDD {full['MDD']:.1%} | eras " + ' '.join(f"{k} {v['CAGR']:+.1%}" for k, v in ev_.items()))
    Rm = pd.DataFrame(R); mon = Rm.index.to_period('M'); blocks = [np.where(mon == m)[0] for m in mon.unique()]; rng = np.random.default_rng(7); A = Rm.values; out = []
    for _ in range(5000):
        ix = np.concatenate([blocks[k] for k in rng.integers(0, len(blocks), len(blocks))]); out.append([mstats(A[ix, j])[0] for j in range(A.shape[1])])
    O = pd.DataFrame(out, columns=Rm.columns); b = Bk['POOL']
    for c in M[1:]:
        g = Bk[c]; ne = sum(g[1][e]['CAGR'] >= b[1][e]['CAGR'] for e in ('19-21', '22-23', '24-26')); pb = np.mean(O[c] > O.POOL)
        ok = g[0]['Sharpe'] > b[0]['Sharpe'] and g[0]['MDD'] >= b[0]['MDD'] and ne >= 2 and pb >= .8
        print(f"  {c} vs POOL: Sharpe {g[0]['Sharpe']:.2f} vs {b[0]['Sharpe']:.2f}, maxDD {g[0]['MDD']:.1%} vs {b[0]['MDD']:.1%}, eras >= {ne}/3, bootstrap P(better) {pb:.0%} -> {'REPLACE' if ok else 'keep POOL'}")
