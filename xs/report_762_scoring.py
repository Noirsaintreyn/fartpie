"""Report 762 (IDEOLOGY 762): proper scoring rules for the online learner across lookback windows. Declared before results."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_713_dealer_learner import online, naive
from report_713b_greeks_only import trailing_cut
from report_705_online_learner import FW
from sklearn.metrics import roc_auc_score
WS = (300, 600, 900, 1500)
ERAS = [('2018', 2018, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)]
if __name__ == '__main__':
    L = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
    ev = L.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0
    for d, g in L.groupby('t'):
        while p < len(ev) and ev[p][0] < d: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        b = gw / gn if gn else 0.3
        for ix, tk in zip(g.index, g.tk): pr[ix] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20)
    L['PRATE'] = pd.Series(pr)
    ex = L.sort_values('exit'); xv = ex.exit.values; yv = ex.y.values; cs = np.r_[0, np.cumsum(yv)]
    for w in WS:
        L[f'P{w}'] = online(L, 't', FW + ['PRATE'], window=w); k = np.searchsorted(xv, L.t.dt.normalize().values); n = np.minimum(k, w)
        L[f'B{w}'] = np.where(n >= w, (cs[k] - cs[k - n]) / np.maximum(n, 1), np.nan)               # base rate of the same window = the no-skill forecast
        L[f'C{w}'] = trailing_cut(L.t.values, L[f'P{w}'].values, 365, .8); print(f'  window {w} scored', flush=True)
    M = L.dropna(subset=[f'P{w}' for w in WS] + [f'B{w}' for w in WS] + [f'C{w}' for w in WS]).copy(); M['yr'] = M.t.dt.year
    eps = 1e-6
    def scores(d, w):
        p, b, y = d[f'P{w}'].clip(eps, 1 - eps), d[f'B{w}'].clip(eps, 1 - eps), d.y
        bs, bb = ((p - y) ** 2).mean(), ((b - y) ** 2).mean(); ll = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
        lo = np.log(p / (1 - p)); A = np.c_[np.ones(len(d)), lo]
        try:
            from sklearn.linear_model import LogisticRegression; slope = LogisticRegression(C=1e6, max_iter=1000).fit(lo.values.reshape(-1, 1), y).coef_[0][0]
        except Exception: slope = np.nan
        auc = roc_auc_score(y, p) if y.nunique() == 2 else np.nan; top = d[d[f'P{w}'] >= d[f'C{w}']].net.mean()
        return dict(brier=bs, bss=1 - bs / bb, logs=ll, auc=auc, slope=slope, pred=p.mean(), obs=y.mean(), top=top)
    print(f"\n762: {len(M)} flips scored by all windows ({M.t.min():%Y-%m} -> {M.t.max():%Y-%m}); observed win rate {M.y.mean():.1%}")
    for en, a, b_ in [('all', 2000, 2100)] + ERAS:
        d = M[(M.yr >= a) & (M.yr <= b_)]
        print(f"\n  {en} (n {len(d)}, observed {d.y.mean():.1%}):")
        for w in WS:
            s = scores(d, w)
            print(f"    W{w:5d}: Brier {s['brier']:.4f} skill {s['bss']:+.3f} | log {s['logs']:.4f} | AUC {s['auc']:.3f} | calib slope {s['slope']:.2f} | mean pred {s['pred']:.1%} | top-20% net {s['top']:+.2%}")
    print('\n  calibration by decile of the W300 forecast (all): predicted -> observed')
    M['dec'] = pd.qcut(M.P300, 10, labels=False, duplicates='drop')
    print('    ' + ' | '.join(f"{g.P300.mean():.0%}->{g.y.mean():.0%}" for _, g in M.groupby('dec')))
    print('\n  paired Brier difference vs W300 (negative = better than 300), daily-clustered t:')
    for w in WS[1:]:
        for hn, m in (('train 19-21', (M.yr >= 2019) & (M.yr <= 2021)), ('test 18+22+', (M.yr == 2018) | (M.yr >= 2022))):
            d = M[m]; diff = ((d[f'P{w}'] - d.y) ** 2 - (d.P300 - d.y) ** 2).groupby(d.t.dt.normalize()).mean()
            print(f"    W{w} {hn}: mean {diff.mean():+.5f}, t {diff.mean() / (diff.std() / np.sqrt(len(diff))):+.2f} (days {len(diff)})")
    M.to_pickle(SP + 's762.pkl')
