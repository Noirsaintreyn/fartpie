"""Report 735 (declared in IDEOLOGY.md 735): rank signals by implied vol, flip-bar volume (RVOL) or a news story (8-K proxy).
A = live large-cap screener book (721 sample), B = high-prob book (725b U1). Run from the repo root."""
import sys, os, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N, COST
from report_718_intraday_learner import day_cut
from report_713_dealer_learner import online, naive, yclose
from report_713b_greeks_only import trailing_cut

ERA = (('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))
GEX = '/home/claude/wt_main/live_data/gex/'

def stats(s):
    s = np.asarray(s); e = np.cumprod(1 + s); y = len(s) / 252; return e[-1] ** (1 / y) - 1, (e / np.maximum.accumulate(e) - 1).min(), s.mean() / s.std() * 252 ** .5

def boot(Rm, n=5000):
    mon = Rm.index.to_period('M'); blocks = [np.where(mon == m)[0] for m in mon.unique()]; g = np.random.default_rng(7); A = Rm.values
    return pd.DataFrame([[stats(A[ix, j])[2] for j in range(A.shape[1])] for ix in (np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))]) for _ in range(n))], columns=Rm.columns)

def verdict(R, base, names):
    O = boot(pd.DataFrame(R)); b = stats(R[base].values)
    for nm in names:
        s = R[nm]; cs = stats(s.values); ne = sum(stats(s[str(a):str(bb)].values)[0] >= stats(R[base][str(a):str(bb)].values)[0] for _, (a, bb) in ERA if len(s[str(a):str(bb)]) > 20)
        pb = np.mean(O[nm] > O[base]); ok = cs[2] > b[2] and cs[1] >= b[1] and ne >= 2 and pb >= .8
        print(f"  {nm} vs {base}: Sharpe {cs[2]:.2f} vs {b[2]:.2f}, maxDD {cs[1]:.1%} vs {b[1]:.1%}, eras >= {ne}/3, bootstrap P(better) {pb:.0%} -> {'REPLACE' if ok else 'keep ' + base}")

def eightk():
    A = pd.read_pickle(SP + 'all8k693.pkl'); A = A[A.form.str.startswith('8-K')].copy()
    A['ts'] = pd.to_datetime(A.acc, utc=True, errors='coerce').dt.tz_convert('America/New_York').dt.tz_localize(None)
    A['tk'] = A.tk.str.replace('-', '').str.replace('.', '')
    return {tk: np.sort(g.ts.dropna().values) for tk, g in A.groupby('tk')}

def news_flag(tks, ents, K, hours=72):
    out = np.zeros(len(tks))
    for i, (tk, e) in enumerate(zip(tks, ents)):
        a = K.get(str(tk).replace('-', '').replace('.', ''))
        if a is None: out[i] = np.nan; continue
        e = np.datetime64(pd.Timestamp(e)); lo = e - np.timedelta64(hours, 'h'); out[i] = float(np.searchsorted(a, e, side='right') > np.searchsorted(a, lo))
    return out

def desc(D, flag, ret, tcol, label):
    print(f"  {label} candidate mean net, 8-K in 72h vs none (n):", end='')
    for nm, (a, b) in ERA:
        m = D[tcol].dt.year.between(a, b); x, y = D[m & (D[flag] == 1)][ret], D[m & (D[flag] == 0)][ret]
        print(f" | {nm} {x.mean():+.2%} ({len(x)}) vs {y.mean():+.2%} ({len(y)})", end='')
    x, y = D[D[flag] == 1][ret], D[D[flag] == 0][ret]; print(f" | all {x.mean():+.2%} vs {y.mean():+.2%}; top-decile (runner) share {(x >= D[ret].quantile(.9)).mean():.0%} vs {(y >= D[ret].quantile(.9)).mean():.0%}")

if __name__ == '__main__':
    K = eightk()
    # ================= A: live large-cap screener
    D = pd.read_pickle(SP + 't713A.pkl'); T, OP, CL = D['T'].copy(), D['OP'], D['CL']; T['t'] = T.entry
    T['NEWS'] = news_flag(T.tk.values, T.entry.values, K)
    iv = {}
    for tk in T.tk.unique():
        f = GEX + tk + '.csv'
        if os.path.exists(f):
            g = pd.read_csv(f, usecols=['date', 'atm_iv'], parse_dates=['date']).dropna().sort_values('date'); g = g[g.atm_iv > 0]
            g['IVR'] = g.atm_iv.rolling(252, min_periods=120).apply(lambda w: (w[:-1] < w[-1]).mean(), raw=True); iv[tk] = g.reset_index(drop=True)
    IVv, IVR = np.full(len(T), np.nan), np.full(len(T), np.nan)
    for i, (tk, e) in enumerate(zip(T.tk, T.entry)):
        g = iv.get(tk)
        if g is None: continue
        j = g.date.searchsorted(e.normalize()) - 1
        if j >= 0 and (e.normalize() - g.date.iloc[j]).days <= 7: IVv[i], IVR[i] = g.atm_iv.iloc[j], g.IVR.iloc[j]
    T['IV'], T['IVR'] = IVv, IVR
    Ts = T.sort_values('t').reset_index(drop=True); Ts['RVOL_50'] = day_cut(Ts, 'RVOL15', q=.5)
    S = Ts[(Ts.entry >= '2019-08-13') & Ts.RVOL_50.notna()].copy(); st = S.entry.min()
    print(f"735 A: {len(S)} live-screener candidates ({S.tk.nunique()} names) from {st:%Y-%m-%d}; 8-K in 72h on {S.NEWS.mean():.0%} (8-K coverage {S.NEWS.notna().mean():.0%}); IV on {S.IV.notna().mean():.0%} ({S[S.IV.notna()].tk.nunique()} names)")
    print(f"  Spearman with RATIO: RVOL15 {S.RVOL15.corr(S.RATIO, method='spearman'):+.2f}, IV {S.IV.corr(S.RATIO, method='spearman'):+.2f}, IVR {S.IVR.corr(S.RATIO, method='spearman'):+.2f}")
    S['NEWS0'] = S.NEWS.fillna(0)
    desc(S, 'NEWS0', 'ret', 'entry', 'A')
    def taken(Dd, key):
        Dd = Dd.sort_values(['entry', key, 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; out = []
        for e, x, r, tk in zip(Dd.entry.values, Dd.exit.values, Dd.ret.values, Dd.tk.values):
            op = [o for o in op if o > e]
            if len(op) >= N: continue
            op.append(x); out.append((tk, pd.Timestamp(e), pd.Timestamp(x), r))
        return out
    allc = pd.DataFrame(CL).sort_index()
    def book(TK, Dx):
        Rr = pd.Series(0.0, index=Dx)
        for tk, e, x, r in TK:
            p0, p1 = OP[tk].get(e), OP[tk].get(x)
            if p0 is None or p1 is None or not p0 > 0: p0, p1 = 1.0, 1.0 + r
            d0, d1 = e.normalize(), x.normalize(); c = CL[tk]; mid = c[(c.index >= d0) & (c.index < d1)]
            path = pd.concat([pd.Series([p0], index=[d0 - pd.Timedelta(seconds=1)]), mid, pd.Series([p1 * (1 - COST)], index=[d1])])
            rr = path.pct_change().dropna(); rr.index = rr.index.normalize(); rr = rr.groupby(level=0).apply(lambda z: (1 + z).prod() - 1)
            Rr = Rr.add(rr.reindex(Dx).fillna(0) / N, fill_value=0)
        return Rr
    def run(V, Dx, title):
        print(f'\n{title}'); R = {}
        for nm, (Dd, key) in V.items():
            TK = taken(Dd, key); s = book(TK, Dx); R[nm] = s; c_, dd, sh = stats(s.values)
            print(f"  {nm:10s} cands {len(Dd):5d} trades {len(TK):5d} win {np.mean([t[3] > 0 for t in TK]):.0%} avg {np.mean([t[3] for t in TK]):+.2%} | CAGR {c_:+.1%} Sharpe {sh:.2f} maxDD {dd:.1%} | "
                  + ' '.join(f"{n} {stats(s[str(a):str(b)].values)[0]:+.1%}" for n, (a, b) in ERA if len(s[str(a):str(b)]) > 20))
        return R
    Dx = allc.index[allc.index >= st]
    S['K_NEWS'] = S.NEWS0 * 100 + S.RATIO
    V = {'LIVE': (S, 'RATIO'), 'ORD_RVOL': (S, 'RVOL15'), 'TOP50_RVOL': (S[S.RVOL15 >= S.RVOL_50], 'RATIO'), 'ORD_NEWS': (S, 'K_NEWS'), 'NO_NEWS': (S[S.NEWS0 == 0], 'RATIO')}
    R = run(V, Dx, 'A book: 6 slots, 2bp, daily MTM'); verdict(R, 'LIVE', list(V)[1:])
    G = S[S.IV.notna() & S.IVR.notna()].copy(); DxG = Dx[(Dx >= G.entry.min().normalize()) & (Dx <= pd.Timestamp('2026-01-09'))]
    VG = {'LIVE_G': (G, 'RATIO'), 'ORD_IV': (G, 'IV'), 'ORD_IVR': (G, 'IVR'), 'TOP50_IVR': (G[G.IVR >= .5], 'RATIO')}
    RG = run(VG, DxG, f'A IV block: {G.tk.nunique()} names with per-stock ATM IV, {len(G)} candidates, {G.entry.min():%Y-%m-%d} -> 2026-01-09'); verdict(RG, 'LIVE_G', list(VG)[1:])
    # ================= B: high-prob book
    from report_697_highprob_book import book as hbook, metrics
    from report_705_online_learner import FW
    L = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
    ev = L.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0
    for d, g in L.groupby('t'):
        while p < len(ev) and ev[p][0] < d: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        b = gw / gn if gn else 0.3
        for ix, tk in zip(g.index, g.tk): pr[ix] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20)
    L['PRATE'] = pd.Series(pr); L['POOL'] = online(L, 't', FW + ['PRATE']); L['p80'] = trailing_cut(L.t.values, L.POOL.values, 365, .8)
    L['NEWS0'] = np.nan_to_num(news_flag(L.tk.values, (L.t + pd.Timedelta(hours=16)).values, K))
    S = L[L.POOL.notna() & L.p80.notna()].copy(); st = S.t.min(); RAW = pd.read_pickle(SP + 'daily660.pkl')
    C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    vx = yclose('^VIX'); vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
    B0 = S[(S.POOL >= S.p80) & S.GATE]; idx = C_.index
    print(f"\n735 B high-prob book from {st:%Y-%m-%d}: {len(B0)} candidates; 8-K in 72h on {B0.NEWS0.mean():.0%}; Spearman RVOL vs POOL {B0.RVOL.corr(B0.POOL, method='spearman'):+.2f}")
    desc(B0[B0.t >= '2018-01-01'], 'NEWS0', 'net', 't', 'B')
    VB = {'POOL': B0.assign(score=B0.POOL), 'ORD_RVOL': B0.assign(score=B0.RVOL.fillna(-1)), 'ORD_NEWS': B0.assign(score=B0.NEWS0 * 10 + B0.POOL), 'NO_NEWS': B0[B0.NEWS0 == 0].assign(score=lambda d: d.POOL)}; RB = {}
    for nm, Dd in VB.items():
        eq, tk_, _ = hbook(Dd, C_, 6, 'score'); s = eq.pct_change().fillna(0)[idx >= st]; RB[nm] = s; c_, dd, sh = stats(s.values)
        print(f"  {nm:9s} cands {len(Dd):4d} trades {len(tk_):3d} win {np.mean(tk_ > 0):.0%} avg {np.mean(tk_):+.1%} | CAGR {c_:+.1%} Sharpe {sh:.2f} maxDD {dd:.1%} | " + ' '.join(f"{n} {stats(s[str(a):str(b)].values)[0]:+.1%}" for n, (a, b) in ERA))
    verdict(RB, 'POOL', list(VB)[1:])
