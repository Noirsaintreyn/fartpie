"""Report 734 (declared in IDEOLOGY.md 734): Halloween, turn of month, 2% dip, Connors RSI(2) - alone on SPY 1994-2026, and as entry gates on the live books.
Run from the repo root."""
import sys, numpy as np, pandas as pd, warnings, yfinance as yf
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_713_dealer_learner import online, naive, yclose
from report_713b_greeks_only import trailing_cut

ERA_A = (('94-07', '1994', '2007'), ('08-17', '2008', '2017'), ('18-26', '2018', '2026'))
ERA_B = (('19-21', '2019', '2021'), ('22-23', '2022', '2023'), ('24-26', '2024', '2026'))

def stats(r, per=252):
    r = np.asarray(r, float); e = np.cumprod(1 + r); y = len(r) / per; return r.mean() / r.std() * np.sqrt(per), e[-1] ** (1 / y) - 1, (e / np.maximum.accumulate(e) - 1).min()

def rsi2(c):
    d = c.diff(); up = d.clip(lower=0).ewm(alpha=.5, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=.5, adjust=False).mean(); return 100 - 100 / (1 + up / dn.replace(0, np.nan))

def ctest(x, flag, mon):
    D = pd.DataFrame({'x': x, 'g': flag.astype(float), 'mon': mon}).dropna(); f = smf.ols('x ~ g', D).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(D.mon)[0]})
    return f.params['g'], f.tvalues['g']

def tom_flags(idx):
    s = pd.Series(idx, index=idx); m = idx.to_period('M'); pos = s.groupby(m).cumcount(); last = s.groupby(m).transform('max') == s
    return ((pos < 3) | last).values

if __name__ == '__main__':
    spy = yf.download('SPY', start='1993-06-01', end='2026-12-12', progress=False, auto_adjust=True)['Close']; spy = spy.iloc[:, 0] if isinstance(spy, pd.DataFrame) else spy; spy.index = naive(spy.index)
    r = spy.pct_change().dropna(); idx = r.index; mon = idx.strftime('%Y-%m'); out = []
    print(f"734 A: SPY {idx.min():%Y-%m-%d} -> {idx.max():%Y-%m-%d}, {len(r)} sessions; buy-and-hold CAGR {stats(r)[1]:+.1%} Sharpe {stats(r)[0]:.2f} maxDD {stats(r)[2]:.1%}")
    # A1 Halloween
    win = pd.Series(idx.month.isin([11, 12, 1, 2, 3, 4]), index=idx); d, t = ctest(r.values, win.values, mon)
    er = [r[a:b][win[a:b]].mean() - r[a:b][~win[a:b]].mean() for _, a, b in ERA_A]; strat = r.where(win, 0.0)
    print(f"  A1 Halloween: Nov-Apr minus May-Oct {d * 252:+.1%}/yr (t {t:+.1f}); eras " + ' '.join(f"{n} {x * 252:+.1%}" for (n, _, _), x in zip(ERA_A, er))
          + f" | strategy CAGR {stats(strat)[1]:+.1%} Sharpe {stats(strat)[0]:.2f} maxDD {stats(strat)[2]:.1%} -> {'EXISTS' if d > 0 and t >= 2 and all(x > 0 for x in er) else 'no'}")
    # A2 turn of month
    tom = pd.Series(tom_flags(idx), index=idx); d, t = ctest(r.values, tom.values, mon); er = [r[a:b][tom[a:b]].mean() - r[a:b][~tom[a:b]].mean() for _, a, b in ERA_A]
    share = np.log1p(r[tom]).sum() / np.log1p(r).sum()
    print(f"  A2 turn of month: TOM day minus other day {d:+.3%} (t {t:+.1f}); eras " + ' '.join(f"{n} {x:+.3%}" for (n, _, _), x in zip(ERA_A, er))
          + f" | TOM = {tom.mean():.0%} of sessions, {share:.0%} of all log return -> {'EXISTS' if d > 0 and t >= 2 and all(x > 0 for x in er) else 'no'}")
    # A3 2% dip
    dip = r <= -0.02
    for h in (1, 5, 20):
        fwd = np.log(spy).shift(-h).reindex(idx) - np.log(spy).reindex(idx); d, t = ctest(fwd.values, dip.values, mon)
        er = [fwd[a:b][dip[a:b]].mean() - fwd[a:b][~dip[a:b]].mean() for _, a, b in ERA_A]
        print(f"  A3 after a <= -2% day ({int(dip.sum())} days): forward {h:2d}-session minus other days {d:+.2%} (t {t:+.1f}); eras " + ' '.join(f"{n} {x:+.2%}" for (n, _, _), x in zip(ERA_A, er))
              + f" -> {'EXISTS' if d > 0 and t >= 2 and all(x > 0 for x in er) else 'no'}")
    # A4 Connors RSI(2) on SPY
    rs, s200, s5 = rsi2(spy), spy.rolling(200).mean(), spy.rolling(5).mean(); pos = pd.Series(0.0, index=spy.index); inpos = False; trades = []
    for i in range(1, len(spy)):
        if inpos and spy.iat[i] > s5.iat[i]: inpos = False; trades.append(spy.iat[i] / e0 - 1 - .0008)
        elif not inpos and rs.iat[i] < 10 and spy.iat[i] > s200.iat[i]: inpos = True; e0 = spy.iat[i]
        pos.iat[i] = 1.0 if inpos else 0.0
    sr = (pos.shift(1) * spy.pct_change()).reindex(idx).fillna(0); tr = np.array(trades)
    print(f"  A4 Connors RSI(2) on SPY: {len(tr)} trades, mean {tr.mean():+.2%} win {np.mean(tr > 0):.0%}, in the market {pos.mean():.0%} | CAGR {stats(sr)[1]:+.1%} Sharpe {stats(sr)[0]:.2f} maxDD {stats(sr)[2]:.1%} | era CAGR "
          + ' '.join(f"{n} {stats(sr[a:b])[1]:+.1%} (SPY {stats(r[a:b])[1]:+.1%})" for n, a, b in ERA_A))
    # ---------------- B gates on the live books
    from report_697_highprob_book import book, metrics
    from report_705_online_learner import FW
    from report_707_learner_largecap import COST
    rsp = rsi2(spy).shift(1); dipwin = dip.astype(float).rolling(10).max().shift(1).fillna(0).astype(bool); tomA = pd.Series(tom_flags(spy.index), index=spy.index)
    def gates(days):
        d = pd.DatetimeIndex(days).normalize(); m = d.month
        return {'G_HALLOW': np.isin(m, [11, 12, 1, 2, 3, 4]), 'G_TOM': tomA.reindex(d).fillna(False).values.astype(bool),
                'G_DIP': dipwin.reindex(d).fillna(False).values.astype(bool), 'G_RSI': (rsp.reindex(d) < 30).fillna(False).values}
    def boot(a, b):
        mon_ = a.index.to_period('M'); blocks = [np.where(mon_ == m_)[0] for m_ in mon_.unique()]; g = np.random.default_rng(7)
        return np.mean([stats(a.values[ix])[0] > stats(b.values[ix])[0] for ix in (np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))]) for _ in range(3000))])
    def verdict(nm, R):
        b = R['BASE']; sb = stats(b)
        for g in ('G_HALLOW', 'G_TOM', 'G_DIP', 'G_RSI'):
            x = R[g]; s = stats(x); ne = sum(stats(x[a:c])[1] >= stats(b[a:c])[1] for _, a, c in ERA_B); pb = boot(x, b); ok = s[0] > sb[0] and s[2] >= sb[2] and ne >= 2 and pb >= .8
            print(f"  {nm} {g:9s} CAGR {s[1]:+.1%} Sharpe {s[0]:.2f} maxDD {s[2]:.1%} vs BASE {sb[1]:+.1%} / {sb[0]:.2f} / {sb[2]:.1%} | eras " + ' '.join(f"{n} {stats(x[a:c])[1]:+.1%}" for n, a, c in ERA_B) + f" ({ne}/3) P {pb:.0%} -> {'REPLACE' if ok else 'keep'}")
    L = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
    ev = L.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0
    for d_, g_ in L.groupby('t'):
        while p < len(ev) and ev[p][0] < d_: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        b_ = gw / gn if gn else 0.3
        for ix, tk in zip(g_.index, g_.tk): pr[ix] = (sw.get(tk, 0.0) + 20 * b_) / (sn.get(tk, 0.0) + 20)
    L['PRATE'] = pd.Series(pr); L['POOL'] = online(L, 't', FW + ['PRATE']); L['p80'] = trailing_cut(L.t.values, L.POOL.values, 365, .8)
    S = L[L.POOL.notna() & L.p80.notna()].copy(); st = S.t.min(); RAW = pd.read_pickle(SP + 'daily660.pkl')
    C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    vx = yclose('^VIX'); vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
    B0 = S[(S.POOL >= S.p80) & S.GATE].assign(score=lambda d: d.POOL); G = gates(B0.t); idx2 = C_.index; R = {}
    for nm, m in [('BASE', np.ones(len(B0), bool))] + list(G.items()):
        eq, tk_, _ = book(B0[m], C_, 6, 'score'); R[nm] = eq.pct_change().fillna(0)[idx2 >= st]
    print(f"\n734 B gates on new entries (HIGHPROB from {st:%Y-%m-%d}, {len(B0)} candidates; share passing: " + ', '.join(f"{k} {v.mean():.0%}" for k, v in G.items()) + ')'); verdict('HIGHPROB', R)
    D2 = pd.read_pickle(SP + 't713A.pkl'); T, OP, CL = D2['T'], D2['OP'], D2['CL']; SL = T[T.entry >= '2019-08-13'].copy(); G2 = gates(SL.entry)
    allc = pd.DataFrame(CL).sort_index(); Dx = allc.index[allc.index >= SL.entry.min()]
    def lbook(Dd, K=6):
        Dd = Dd.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; Rr = pd.Series(0.0, index=Dx)
        for e, x, rr_, tk in zip(Dd.entry.values, Dd.exit.values, Dd.ret.values, Dd.tk.values):
            op = [o for o in op if o > e]
            if len(op) >= K: continue
            op.append(x); e, x = pd.Timestamp(e), pd.Timestamp(x); p0, p1 = OP[tk].get(e), OP[tk].get(x)
            if p0 is None or p1 is None or not p0 > 0: p0, p1 = 1.0, 1.0 + rr_
            d0, d1 = e.normalize(), x.normalize(); c = CL[tk]; mid = c[(c.index >= d0) & (c.index < d1)]
            path = pd.concat([pd.Series([p0], index=[d0 - pd.Timedelta(seconds=1)]), mid, pd.Series([p1 * (1 - COST)], index=[d1])])
            q = path.pct_change().dropna(); q.index = q.index.normalize(); q = q.groupby(level=0).apply(lambda z: (1 + z).prod() - 1); Rr = Rr.add(q.reindex(Dx).fillna(0) / K, fill_value=0)
        return Rr
    R2 = {'BASE': lbook(SL)}; R2.update({k: lbook(SL[v]) for k, v in G2.items()})
    print(f"\nLARGE from {SL.entry.min():%Y-%m-%d}, {len(SL)} candidates; share passing: " + ', '.join(f"{k} {v.mean():.0%}" for k, v in G2.items())); verdict('LARGE', R2)
