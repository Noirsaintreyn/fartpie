"""Report 763 (IDEOLOGY 763): censoring-aware 300 learner (ENTRY300) and a net-return ranker (NET300) vs the live W300. Declared before results."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_713_dealer_learner import online, naive, yclose
from report_713b_greeks_only import trailing_cut
from report_705_online_learner import FW
from report_697_highprob_book import book as hbook
from report_740_afml_lc import verdict, mstats, ec, E3
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score


def custom(L, feats, CL, mode, w=300):
    sc = pd.Series(np.nan, index=L.index); day = L.t.dt.normalize(); ex = L.sort_values('exit'); xv = ex.exit.values; en = L.sort_values('t'); tv = en.t.values
    for d in np.sort(day.unique()):
        today = L.index[day == d]
        if mode == 'NET':
            Wn = ex.iloc[:np.searchsorted(xv, d)].tail(w)
            if len(Wn) < w: continue
            m_, s_ = Wn[feats].mean(), Wn[feats].std().replace(0, 1).fillna(1)
            rg = Ridge(alpha=10.0).fit((Wn[feats] - m_) / s_, Wn.net.clip(-.3, 1.0)); sc[today] = rg.predict((L.loc[today, feats] - m_) / s_)
        else:
            Wn = en.iloc[:np.searchsorted(tv, d)].tail(w).copy()
            if len(Wn) < w: continue
            open_ = Wn.exit.values >= d
            if open_.any():
                lab = []
                for tk, px0 in zip(Wn.tk.values[open_], Wn.px.values[open_]):
                    c = CL.get(tk); v = c.asof(pd.Timestamp(d) - pd.Timedelta(days=1)) if c is not None else np.nan
                    lab.append(int(v > px0) if v == v else 0)
                yy = Wn.y.values.copy(); yy[open_] = lab; Wn['yy'] = yy
            else: Wn['yy'] = Wn.y
            if Wn.yy.nunique() < 2: continue
            m_, s_ = Wn[feats].mean(), Wn[feats].std().replace(0, 1).fillna(1)
            lg = LogisticRegression(C=0.1, max_iter=500).fit((Wn[feats] - m_) / s_, Wn.yy); sc[today] = lg.predict_proba((L.loc[today, feats] - m_) / s_)[:, 1]
    return sc


if __name__ == '__main__':
    RAW = pd.read_pickle(SP + 'daily660.pkl')
    L = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
    ev = L.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0
    for d, g in L.groupby('t'):
        while p < len(ev) and ev[p][0] < d: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        b = gw / gn if gn else 0.3
        for ix, tk in zip(g.index, g.tk): pr[ix] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20)
    L['PRATE'] = pd.Series(pr); feats = FW + ['PRATE']
    CL = {}
    for tk in set(L.tk):
        if tk in RAW:
            c = RAW[tk].close.copy(); c.index = naive(c.index).normalize(); CL[tk] = c[~c.index.duplicated()]
    L['W300'] = online(L, 't', feats, window=300); print('  W300 scored', flush=True)
    L['ENTRY300'] = custom(L, feats, CL, 'ENTRY'); print('  ENTRY300 scored', flush=True)
    L['NET300'] = custom(L, feats, CL, 'NET'); print('  NET300 scored', flush=True)
    for k in ('W300', 'ENTRY300', 'NET300'): L[f'c_{k}'] = trailing_cut(L.t.values, L[k].values, 365, .8)
    M = L.dropna(subset=['W300', 'ENTRY300', 'NET300']).copy(); yr = M.t.dt.year
    print(f"\n763 proper scores on {len(M)} flips (label = finished green / red):")
    for k in ('W300', 'ENTRY300'):
        p_ = M[k].clip(1e-6, 1 - 1e-6); print(f"  {k:8s} mean forecast {p_.mean():.1%} vs observed {M.y.mean():.1%} | Brier {((p_ - M.y) ** 2).mean():.4f} | AUC {roc_auc_score(M.y, p_):.3f} | by era AUC "
                                          + ' '.join(f"{en} {roc_auc_score(M.y[(yr >= a) & (yr <= b)], p_[(yr >= a) & (yr <= b)]):.3f}" for en, a, b in (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))))
    print(f"  NET300   rank corr with net {M.NET300.corr(M.net, method='spearman'):+.3f} (W300 {M.W300.corr(M.net, method='spearman'):+.3f}, ENTRY300 {M.ENTRY300.corr(M.net, method='spearman'):+.3f})")
    for k in ('W300', 'ENTRY300', 'NET300'):
        z = M[M[k] >= M[f'c_{k}']]; print(f"  {k:8s} top-20% picks: n {len(z)}, mean net {z.net.mean():+.2%}, win {z.y.mean():.0%} | by era " + ' '.join(f"{en} {z[(z.t.dt.year >= a) & (z.t.dt.year <= b)].net.mean():+.2%}" for en, a, b in (('2018', 2018, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))))
    S = L.dropna(subset=['W300', 'c_W300']).copy()
    C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk)) if t in RAW}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    vx = yclose('^VIX'); vrel = (vx <= vx.rolling(20).mean()).shift(1); vrel.index = naive(vrel.index); vrel = vrel.reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
    st = S.t.min(); idx = C_.index; bd = idx[idx >= st]; R = {}
    for k in ('W300', 'ENTRY300', 'NET300'):
        B = S[(S[k] >= S[f'c_{k}']) & S.GATE].copy(); B['score'] = B[k]
        eq, tk_, _ = hbook(B, C_, 6, 'score'); r = eq.pct_change().fillna(0)[idx >= st]; R[k] = r; c = mstats(r)
        s_ = f"  {k:8s} book trades {len(tk_):4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
        if k != 'W300': ok, ne, pb = verdict(r, R['W300'], bd); s_ += f" | eras {ne}/3, P {pb:.0%} -> {'PASS' if ok else 'fail'}"
        print(s_, flush=True)
    M.to_pickle(SP + 's763.pkl')
