"""Report 752 (IDEOLOGY 752): multi-market CTA-state model sizing the vector books (HIGHPROB, large-cap 1h / 4h)."""
import sys, numpy as np, pandas as pd, yfinance as yf, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from report_689_reversal_regime import SP
from report_713_dealer_learner import online, naive, yclose
from report_713b_greeks_only import trailing_cut
from report_705_online_learner import FW
from report_740_afml_lc import wbook, verdict, mstats, ec, E3
from report_740b_afml_hp import sbook
MK = {'ES': 'ES=F', 'NQ': 'NQ=F', 'ZN': 'ZN=F', 'CL': 'CL=F', 'GC': 'GC=F', 'HG': 'HG=F', 'DX': 'DX-Y.NYB'}

def cta_feats():
    out = {}; pnl = {}
    for k, t in MK.items():
        d = yf.Ticker(t).history(period='max', interval='1d', auto_adjust=False); d.index = d.index.tz_localize(None).normalize(); d = d[['High', 'Low', 'Close']].dropna(); d = d[d.Close > 0]
        c, atr = d.Close, (d.High - d.Low).rolling(14).mean(); P = []
        for w in (21, 63, 126):
            tr = np.sign(c - c.shift(w)); pk, tg = c.rolling(w).max(), c.rolling(w).min()
            for s in (3, 4, 5, 6): P.append(((tr > 0) & (c > pk - s * atr)).astype(float) - ((tr < 0) & (c < tg + s * atr)).astype(float))
        P = pd.concat(P, axis=1); pos = P.mean(axis=1); r = c.pct_change(); bk = pos.shift(1) * r
        out.update({f'{k}_POS': pos, f'{k}_DPOS1': pos.diff(), f'{k}_DPOS5': pos.diff(5), f'{k}_DIST': (c - (c.rolling(63).max() - 4 * atr)) / atr, f'{k}_NSTOP': (P == 0).sum(axis=1),
                    f'{k}_PNL20': bk.rolling(20).sum(), f'{k}_PNL60': bk.rolling(60).sum()}); pnl[k] = bk
    F = pd.DataFrame(out); idx = pd.DataFrame(pnl).mean(axis=1); F['IDX_PNL20'] = idx.rolling(20).sum(); F['IDX_PNL60'] = idx.rolling(60).sum()
    return F.shift(1).ffill()                                                 # known at the prior close

def at(F, dates):
    ix = F.index.searchsorted(pd.DatetimeIndex(dates).normalize(), side='right') - 1; return pd.DataFrame(F.values[np.clip(ix, 0, None)], columns=F.columns).where(np.repeat((ix >= 0)[:, None], F.shape[1], axis=1))

def online_lr(T, feats, window=300):
    sc = pd.Series(np.nan, index=T.index); ex = T.sort_values('exit'); xv = ex.exit.values; day = T.t.dt.normalize()
    for d in np.sort(day.unique()):
        Wn = ex.iloc[:np.searchsorted(xv, d)].tail(window); today = T.index[day == d]
        if len(Wn) < window or Wn.y.nunique() < 2: continue
        mu, sd = Wn[feats].mean(), Wn[feats].std().replace(0, 1).fillna(1); m = LogisticRegression(C=0.1, max_iter=500).fit((Wn[feats] - mu) / sd, Wn.y)
        sc[today] = m.predict_proba((T.loc[today, feats] - mu) / sd)[:, 1]
    return sc

def report(name, R, base, bd):
    for k, r in R.items():
        c = mstats(r); s = f"  {name:9s} {k:9s} CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
        if k != base: ok, ne, p = verdict(r, R[base], bd, vol_match=True); s += f" | eras (vol-matched) {ne}/3, P {p:.0%} -> {'PASS' if ok else 'fail'}"
        print(s, flush=True)

if __name__ == '__main__':
    F = cta_feats(); CF = list(F.columns); idx = F.IDX_PNL60
    print(f"752: CTA features {len(CF)}, {F.dropna().index.min():%Y-%m-%d} -> {F.index.max():%Y-%m-%d}; CTA index 60d P&L < 0 on {(idx[idx.index >= '2018'] < 0).mean():.0%} of days since 2018 (" + ', '.join(f"{y} {(idx[idx.index.year == y] < 0).mean():.0%}" for y in range(2018, 2027)) + ')', flush=True)
    # ---- HIGHPROB
    RAW = pd.read_pickle(SP + 'daily660.pkl'); L = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
    ev = L.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0
    for d, g in L.groupby('t'):
        while p < len(ev) and ev[p][0] < d: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        b = gw / gn if gn else 0.3
        for ix, tk in zip(g.index, g.tk): pr[ix] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20)
    L['PRATE'] = pd.Series(pr); L['POOL'] = online(L, 't', FW + ['PRATE']); L['p80'] = trailing_cut(L.t.values, L.POOL.values, 365, .8)
    L = pd.concat([L, at(F, L.t.values).set_index(L.index)], axis=1); X = L[CF].astype(float).clip(-50, 50); L[CF] = X.fillna(X.median())
    S = L[L.POOL.notna() & L.p80.notna()].copy(); st = S.t.min()
    C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    vx = yclose('^VIX'); vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
    B0 = S[(S.POOL >= S.p80) & S.GATE].copy(); B0['score'] = B0.POOL
    Lall = L[L.POOL.notna()].copy(); Lall['CTA'] = online_lr(Lall, CF); B0['CTA'] = Lall.CTA.reindex(B0.index); B0['CTA_c'] = trailing_cut(Lall.t.values, Lall.CTA.values, 365, .5).__array__()[Lall.index.get_indexer(B0.index)]
    B0 = B0[B0.CTA.notna() & ~np.isnan(B0.CTA_c)]; idxd = C_.index; R = {}
    for k, m in (('FULL', np.ones(len(B0))), ('CTA_PAIN', np.where(B0.IDX_PNL60.values < 0, .5, 1.0)), ('CTA_LR', np.where(B0.CTA.values < B0.CTA_c.values, .5, 1.0))):
        eq, n = sbook(B0.assign(m=m), C_, 6); R[k] = eq.pct_change().fillna(0)[idxd >= B0.t.min()]
    print(f"\n752 HIGHPROB (from {B0.t.min():%Y-%m-%d}, {len(B0)} candidates; half size on {np.mean(B0.IDX_PNL60 < 0):.0%} (PAIN) / {np.mean(B0.CTA < B0.CTA_c):.0%} (LR) of them)")
    report('HIGHPROB', R, 'FULL', R['FULL'].index)
    # ---- large caps 1h / 4h
    A = pd.read_pickle(SP + 'a720.pkl'); A['t'] = pd.to_datetime(A.t); A['exit'] = pd.to_datetime(A.exit); A['y'] = (A.net > 0).astype(int)
    for tf in ('1h', '4h'):
        T = A[A.tf == tf].sort_values('t').reset_index(drop=True); T = pd.concat([T, at(F, T.t.values)], axis=1); X = T[CF].astype(float).clip(-50, 50); T[CF] = X.fillna(X.median())
        T['CTA'] = online_lr(T, CF); T['CTA_c'] = trailing_cut(T.t.values, T.CTA.values, 365, .5); Q = T[T.CTA.notna() & T.CTA_c.notna()].copy()
        bd = pd.bdate_range(Q.t.min().normalize(), Q.exit.max().normalize()); R = {}
        for k, m in (('FULL', 1.0), ('CTA_PAIN', np.where(Q.IDX_PNL60 < 0, .5, 1.0)), ('CTA_LR', np.where(Q.CTA < Q.CTA_c, .5, 1.0))):
            R[k], _ = wbook(Q.assign(sz=m), 'net', bd, rng=np.random.default_rng(1), wcol='sz')
        lo, hi = Q[Q.IDX_PNL60 < 0].net, Q[Q.IDX_PNL60 >= 0].net
        print(f"\n752 LC_{tf} (from {Q.t.min():%Y-%m-%d}, {len(Q)} flips): mean net when CTAs losing {lo.mean():+.2%} (n {len(lo)}) vs winning {hi.mean():+.2%} (n {len(hi)})")
        report(f'LC_{tf}', R, 'FULL', bd)
