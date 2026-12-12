"""Report 713b (declared in IDEOLOGY.md 713b): Greeks-only online learner (DEALER + VOL + PRATE) on 300 / 1000 / 2000-flip look-backs.
A = large-cap screener (713 cache t713A.pkl), B = S&P daily high-prob (POOL). Run from the repo root: python3 xs/report_713b_greeks_only.py A|B"""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_713_dealer_learner import DEALER, VOL, online, attach, dealer_series, naive, yclose
from sklearn.metrics import roc_auc_score

GF = DEALER + VOL + ['PRATE']; WINS = (300, 1000, 2000)

def trailing_cut(t, v, days, q, minn=100):
    t = np.asarray(t); out = np.full(len(t), np.nan)
    for d in np.unique(t):
        a, b = np.searchsorted(t, d - np.timedelta64(days, 'D')), np.searchsorted(t, d); w = v[a:b]; w = w[~np.isnan(w)]
        if len(w) >= minn: out[t == d] = np.quantile(w, q)
    return out

def readout(S, ret, eras):
    for w in WINS:
        c = f'G{w}'; hi = S[c] >= S[c + '_med']; parts = []
        for n, m in eras:
            x = S[m]; h = hi[m]
            auc = roc_auc_score(x.y, x[c]) if x.y.nunique() == 2 else np.nan
            parts.append(f"{n} {x[h][ret].mean() - x[~h][ret].mean():+.2%} AUC {auc:.3f}")
        print(f"  {c:6s} top-minus-bottom half: " + ' | '.join(parts))

def run_A():
    from report_707_learner_largecap import N, COST
    D = pd.read_pickle(SP + 't713A.pkl'); T, OP, CL = D['T'], D['OP'], D['CL']
    for w in WINS: T[f'G{w}'] = online(T, 'entry', GF, window=w); print('scored', w, flush=True)
    T = T.sort_values('entry'); tt = T.entry.dt.normalize().values
    for w in WINS: T[f'G{w}_med'] = trailing_cut(T.entry.values, T[f'G{w}'].values, 90, .5)
    cols = [f'G{w}' for w in WINS] + [f'G{w}_med' for w in WINS]; S = T[T[cols].notna().all(axis=1)].copy(); st = S.entry.min(); yr = S.entry.dt.year
    ERA = (('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))
    print(f"\n713b A: large-cap, common scored sample from {st:%Y-%m-%d}: {len(S)} trades")
    readout(S, 'ret', [(n, yr.between(*yy)) for n, yy in ERA])
    def taken(Dd):
        Dd = Dd.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; out = []
        for e, x, r, tk in zip(Dd.entry.values, Dd.exit.values, Dd.ret.values, Dd.tk.values):
            op = [o for o in op if o > e]
            if len(op) >= N: continue
            op.append(x); out.append((tk, pd.Timestamp(e), pd.Timestamp(x), r))
        return out
    allc = pd.DataFrame(CL).sort_index(); Dx = allc.index[allc.index >= st]
    def book(TK):
        Rr = pd.Series(0.0, index=Dx)
        for tk, e, x, r in TK:
            p0, p1 = OP[tk].get(e), OP[tk].get(x)
            if p0 is None or p1 is None or not p0 > 0: p0, p1 = 1.0, 1.0 + r
            d0, d1 = e.normalize(), x.normalize(); c = CL[tk]; mid = c[(c.index >= d0) & (c.index < d1)]
            path = pd.concat([pd.Series([p0], index=[d0 - pd.Timedelta(seconds=1)]), mid, pd.Series([p1 * (1 - COST)], index=[d1])])
            rr = path.pct_change().dropna(); rr.index = rr.index.normalize(); rr = rr.groupby(level=0).apply(lambda z: (1 + z).prod() - 1)
            Rr = Rr.add(rr.reindex(Dx).fillna(0) / N, fill_value=0)
        return Rr
    def stats(s):
        e = (1 + s).cumprod(); y = (s.index[-1] - s.index[0]).days / 365.25; return e.iloc[-1] ** (1 / y) - 1, (e / e.cummax() - 1).min(), s.mean() / s.std() * 252 ** .5
    B = {'LIVE': S}; B.update({f'G{w}_HALF': S[S[f'G{w}'] >= S[f'G{w}_med']] for w in WINS}); R = {}
    print(f'\nBook: 6 slots, ratio order, 2bp, daily MTM, from {st:%Y-%m-%d}')
    for nm, Dd in B.items():
        TK = taken(Dd); s = book(TK); R[nm] = s; c_, dd, sh = stats(s)
        print(f"  {nm:9s} trades {len(TK):5d} win {np.mean([t[3] > 0 for t in TK]):.0%} | CAGR {c_:+.1%} Sharpe {sh:.2f} maxDD {dd:.1%} | " + ' '.join(f"{n} {stats(s[str(yy[0]):str(yy[1])])[0]:+.1%}" for n, yy in ERA))
    b = R['LIVE']; cb = stats(b)
    for w in WINS:
        s = R[f'G{w}_HALF']; cs = stats(s); ne = sum(stats(s[str(yy[0]):str(yy[1])])[0] >= stats(b[str(yy[0]):str(yy[1])])[0] for _, yy in ERA)
        print(f"  G{w}_HALF vs LIVE: Sharpe {cs[2]:.2f} vs {cb[2]:.2f}, maxDD {cs[1]:.1%} vs {cb[1]:.1%}, eras >= {ne}/3 -> {'REPLACE' if cs[2] > cb[2] and cs[1] >= cb[1] and ne >= 2 else 'keep LIVE'}")

def run_B():
    from report_697_highprob_book import book, metrics
    from report_705_online_learner import FW
    L = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
    ev = L.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0
    for d, g in L.groupby('t'):
        while p < len(ev) and ev[p][0] < d: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        base = gw / gn if gn else 0.3
        for ix, tk in zip(g.index, g.tk): pr[ix] = (sw.get(tk, 0.0) + 20 * base) / (sn.get(tk, 0.0) + 20)
    L['PRATE'] = pd.Series(pr); RAW = pd.read_pickle(SP + 'daily660.pkl'); spy = RAW['SPY'].copy(); spy.index = naive(spy.index)
    mk, own = dealer_series(spy.close.dropna()); L = attach(L, 't', mk, own)
    L['POOL'] = online(L, 't', FW + ['PRATE']); print('scored POOL', flush=True)
    for w in WINS: L[f'G{w}'] = online(L, 't', GF, window=w); print('scored', w, flush=True)
    L = L.sort_values('t'); L['POOL_cut'] = trailing_cut(L.t.values, L.POOL.values, 365, .8)
    for w in WINS: L[f'G{w}_med'] = trailing_cut(L.t.values, L[f'G{w}'].values, 365, .5)
    cols = ['POOL', 'POOL_cut'] + [f'G{w}' for w in WINS] + [f'G{w}_med' for w in WINS]; S = L[L[cols].notna().all(axis=1)].copy(); st = S.t.min(); yr = S.t.dt.year
    print(f"\n713b B: S&P daily flips, common scored sample from {st:%Y-%m-%d}: {len(S)}")
    readout(S, 'net', [('2018', yr == 2018), ('19-21', yr.between(2019, 2021)), ('22-23', yr.between(2022, 2023)), ('24-26', yr >= 2024)])
    C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    vx = yclose('^VIX'); vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
    idx = C_.index; eras = {'2018': (idx >= '2018-01-01') & (idx < '2019-01-01'), '19-21': (idx >= '2019-01-01') & (idx < '2022-01-01'), '22-23': (idx >= '2022-01-01') & (idx < '2024-01-01'), '24-26': idx >= '2024-01-01'}
    top = S[(S.POOL >= S.POOL_cut) & S.GATE].assign(score=lambda d: d.POOL); V = {'POOL': top}; V.update({f'G{w}_HALF': top[top[f'G{w}'] >= top[f'G{w}_med']] for w in WINS}); Bk = {}
    print(f'\nBook, 6 slots, VIX gate, POOL order, from {st:%Y-%m-%d}')
    for nm, D in V.items():
        eq, tk_, _ = book(D, C_, 6, 'score'); full = metrics(eq, idx >= st); ev_ = {k: metrics(eq, m & (idx >= st)) for k, m in eras.items()}; Bk[nm] = (full, ev_)
        print(f"  {nm:9s} trades {len(tk_):4d} win {np.mean(tk_ > 0):.0%} | CAGR {full['CAGR']:+.1%} Sharpe {full['Sharpe']:.2f} maxDD {full['MDD']:.1%} | eras " + ' '.join(f"{k} {v['CAGR']:+.1%}" for k, v in ev_.items()))
    b = Bk['POOL']
    for w in WINS:
        g = Bk[f'G{w}_HALF']; ne = sum(g[1][e]['CAGR'] >= b[1][e]['CAGR'] for e in ('19-21', '22-23', '24-26'))
        print(f"  G{w}_HALF vs POOL: Sharpe {g[0]['Sharpe']:.2f} vs {b[0]['Sharpe']:.2f}, maxDD {g[0]['MDD']:.1%} vs {b[0]['MDD']:.1%}, eras >= {ne}/3 -> {'REPLACE' if g[0]['Sharpe'] > b[0]['Sharpe'] and g[0]['MDD'] >= b[0]['MDD'] and ne >= 2 else 'keep POOL'}")

if __name__ == '__main__':
    run_A() if sys.argv[1] == 'A' else run_B()
