"""Report 714 (declared in IDEOLOGY.md 714): multi-window outcome look-backs as learner inputs (MW), exponential decay half-life 50 / 100 (EXP50 / EXP100),
and short-window pause gates (GATE25 / GATE50). B = S&P daily high-prob (vs POOL); A = large-cap LIVE screener gates. Run from the repo root: python3 xs/report_714_multiwindow.py A|B"""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_713_dealer_learner import online, naive, yclose
from report_713b_greeks_only import trailing_cut
from sklearn.linear_model import LogisticRegression

KS = (25, 50, 100, 200, 300)
MWF = [f'WR{k}' for k in KS] + [f'MN{k}' for k in KS] + ['DWR25', 'DWR50', 'DMN25']

def mw_feats(L, tcol, rcol):
    """pooled win rate / mean return of the last k flips that exited before the flip's day"""
    ex = L.sort_values('exit'); xv = pd.to_datetime(ex.exit).values.astype('datetime64[ns]'); cy = np.r_[0, np.cumsum(ex.y.values.astype(float))]; cr = np.r_[0, np.cumsum(ex[rcol].clip(-.5, .5).values)]
    day = pd.to_datetime(L[tcol]).dt.normalize().values.astype('datetime64[ns]'); rows = {}
    for d in np.unique(day):
        n = np.searchsorted(xv, d); r = {}
        for k in KS: r[f'WR{k}'], r[f'MN{k}'] = ((cy[n] - cy[n - k]) / k, (cr[n] - cr[n - k]) / k) if n >= k else (np.nan, np.nan)
        rows[d] = r
    F = pd.DataFrame([rows[d] for d in day], index=L.index)
    F['DWR25'], F['DWR50'], F['DMN25'] = F.WR25 - F.WR300, F.WR50 - F.WR300, F.MN25 - F.MN300
    return F

def online_exp(T, tcol, feats, half):
    sc = pd.Series(np.nan, index=T.index); ex = T.sort_values('exit'); xv = ex.exit.values; day = T[tcol].dt.normalize()
    for d in np.sort(day.unique()):
        n = np.searchsorted(xv, d); Wn = ex.iloc[max(0, n - 2000):n]; today = T.index[day == d]
        if n < 300 or Wn.y.nunique() < 2: continue
        age = np.arange(len(Wn))[::-1]; w = 0.5 ** (age / half); m_, s_ = Wn[feats].mean(), Wn[feats].std().replace(0, 1).fillna(1)
        lg = LogisticRegression(C=0.1, max_iter=500).fit((Wn[feats] - m_) / s_, Wn.y, sample_weight=w / w.mean()); sc[today] = lg.predict_proba((T.loc[today, feats] - m_) / s_)[:, 1]
    return sc

def run_B():
    from report_697_highprob_book import book, metrics
    from report_705_online_learner import FW
    L = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
    ev = L.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0
    for d, g in L.groupby('t'):
        while p < len(ev) and ev[p][0] < d: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        base = gw / gn if gn else 0.3
        for ix, tk in zip(g.index, g.tk): pr[ix] = (sw.get(tk, 0.0) + 20 * base) / (sn.get(tk, 0.0) + 20)
    L['PRATE'] = pd.Series(pr); L = L.join(mw_feats(L, 't', 'net')); print('MW coverage', f"{L.WR300.notna().mean():.0%}", flush=True)
    for c in MWF: L[c] = L[c].fillna(L[c].median())
    PF = FW + ['PRATE']
    L['POOL'] = online(L, 't', PF); print('scored POOL', flush=True)
    L['MW'] = online(L, 't', PF + MWF); print('scored MW', flush=True)
    for h in (50, 100): L[f'EXP{h}'] = online_exp(L, 't', PF, h); print('scored EXP', h, flush=True)
    raw = mw_feats(L.drop(columns=MWF), 't', 'net')                                                        # unfilled values for the gates
    L['G25'] = raw.WR25 >= raw.WR300; L['G50'] = raw.WR50 >= raw.WR300
    M = ['POOL', 'MW', 'EXP50', 'EXP100']; L = L.sort_values('t')
    for c in M: L[c + '_cut'] = trailing_cut(L.t.values, L[c].values, 365, .8)
    S = L[L[M + [c + '_cut' for c in M]].notna().all(axis=1) & raw.WR300.reindex(L.index).notna()].copy(); st = S.t.min(); yr = S.t.dt.year
    print(f"\n714B: S&P daily flips, common scored sample from {st:%Y-%m-%d}: {len(S)}; gate open share GATE25 {S.G25.mean():.0%}, GATE50 {S.G50.mean():.0%}")
    ERA = (('2018', yr == 2018), ('19-21', yr.between(2019, 2021)), ('22-23', yr.between(2022, 2023)), ('24-26', yr >= 2024))
    for c in M:
        tp = S[c] >= S[c + '_cut']; print(f"  top20 {c:6s} " + ' / '.join(f"{S[tp & m].net.mean():+.1%}" for _, m in ERA) + f" | all {S[tp].net.mean():+.2%} win {np.mean(S[tp].net > 0):.0%}")
    for g in ('G25', 'G50'):
        tp = S.POOL >= S.POOL_cut; print(f"  POOL top20 gate {g} open vs closed: " + ' | '.join(f"{n} {S[tp & m & S[g]].net.mean():+.1%} vs {S[tp & m & ~S[g]].net.mean():+.1%}" for n, m in ERA))
    RAW = pd.read_pickle(SP + 'daily660.pkl'); C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    vx = yclose('^VIX'); vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
    idx = C_.index; eras = {'2018': (idx >= '2018-01-01') & (idx < '2019-01-01'), '19-21': (idx >= '2019-01-01') & (idx < '2022-01-01'), '22-23': (idx >= '2022-01-01') & (idx < '2024-01-01'), '24-26': idx >= '2024-01-01'}
    V = {c: S[(S[c] >= S[c + '_cut']) & S.GATE].assign(score=lambda d, c=c: d[c]) for c in M}
    base = V['POOL']; V['GATE25'] = base[base.G25]; V['GATE50'] = base[base.G50]; Bk = {}
    print(f'\nBook, 6 slots, VIX gate, from {st:%Y-%m-%d}')
    for nm, D in V.items():
        eq, tk_, _ = book(D, C_, 6, 'score'); full = metrics(eq, idx >= st); ev_ = {k: metrics(eq, m & (idx >= st)) for k, m in eras.items()}; Bk[nm] = (full, ev_)
        print(f"  {nm:7s} trades {len(tk_):4d} win {np.mean(tk_ > 0):.0%} | CAGR {full['CAGR']:+.1%} Sharpe {full['Sharpe']:.2f} maxDD {full['MDD']:.1%} | eras " + ' '.join(f"{k} {v['CAGR']:+.1%}" for k, v in ev_.items()))
    b = Bk['POOL']
    for c in ('MW', 'EXP50', 'EXP100', 'GATE25', 'GATE50'):
        g = Bk[c]; ne = sum(g[1][e]['CAGR'] >= b[1][e]['CAGR'] for e in ('19-21', '22-23', '24-26'))
        print(f"  {c} vs POOL: Sharpe {g[0]['Sharpe']:.2f} vs {b[0]['Sharpe']:.2f}, maxDD {g[0]['MDD']:.1%} vs {b[0]['MDD']:.1%}, eras >= {ne}/3 -> {'REPLACE' if g[0]['Sharpe'] > b[0]['Sharpe'] and g[0]['MDD'] >= b[0]['MDD'] and ne >= 2 else 'keep POOL'}")

def run_A():
    from report_707_learner_largecap import N, COST
    D = pd.read_pickle(SP + 't713A.pkl'); T, OP, CL = D['T'], D['OP'], D['CL']
    F = mw_feats(T, 'entry', 'ret'); T['G25'] = F.WR25 >= F.WR300; T['G50'] = F.WR50 >= F.WR300
    S = T[F.WR300.notna() & (T.entry >= '2019-08-13')].copy(); st = S.entry.min(); yr = S.entry.dt.year
    ERA = (('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))
    print(f"714A: large-cap candidates from {st:%Y-%m-%d}: {len(S)}; gate open share GATE25 {S.G25.mean():.0%}, GATE50 {S.G50.mean():.0%}")
    for g in ('G25', 'G50'): print(f"  {g} open vs closed per trade: " + ' | '.join(f"{n} {S[S[g] & yr.between(*yy)].ret.mean():+.2%} vs {S[~S[g] & yr.between(*yy)].ret.mean():+.2%}" for n, yy in ERA))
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
    R = {}; print(f'\nBook: 6 slots, ratio order, 2bp, daily MTM, from {st:%Y-%m-%d}')
    for nm, Dd in {'LIVE': S, 'GATE25': S[S.G25], 'GATE50': S[S.G50]}.items():
        TK = taken(Dd); s = book(TK); R[nm] = s; c_, dd, sh = stats(s)
        print(f"  {nm:7s} trades {len(TK):5d} win {np.mean([t[3] > 0 for t in TK]):.0%} | CAGR {c_:+.1%} Sharpe {sh:.2f} maxDD {dd:.1%} | " + ' '.join(f"{n} {stats(s[str(yy[0]):str(yy[1])])[0]:+.1%}" for n, yy in ERA))
    b = R['LIVE']; cb = stats(b)
    for nm in ('GATE25', 'GATE50'):
        s = R[nm]; cs = stats(s); ne = sum(stats(s[str(yy[0]):str(yy[1])])[0] >= stats(b[str(yy[0]):str(yy[1])])[0] for _, yy in ERA)
        print(f"  {nm} vs LIVE: Sharpe {cs[2]:.2f} vs {cb[2]:.2f}, maxDD {cs[1]:.1%} vs {cb[1]:.1%}, eras >= {ne}/3 -> {'REPLACE' if cs[2] > cb[2] and cs[1] >= cb[1] and ne >= 2 else 'keep LIVE'}")

if __name__ == '__main__':
    run_A() if sys.argv[1] == 'A' else run_B()
