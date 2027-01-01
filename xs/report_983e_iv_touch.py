"""983e (declared): does the index's own implied vol (VXN / VIX / VXD) improve weekly-bear touch odds? python -I."""
import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_983d_vol_touch as V
from report_983d_vol_touch import load, weekly, watr, touch_odds, M, LEV, LAST
IVF = {'IDX_NDX': 'IDX_VXN', 'IDX_GSPC': 'IDX_VIX', 'IDX_DJI': 'IDX_VXD'}
def load_iv(f):
    r = json.load(open(f'/home/claude/data983e/raw/{f}_1d.json'))['chart']['result'][0]
    s = pd.Series(r['indicators']['quote'][0]['close'], index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()).dropna()
    return s[~s.index.duplicated(keep='last')]
if sys.argv[1:2] == ['sim']:
    H = pd.read_pickle('/home/claude/fartpie/xs/s983d.pkl'); rows = []
    for sym, ivf in IVF.items():
        d = load(sym); iv = load_iv(ivf); W = weekly(d); W = W[W.index <= LAST]; rg, lv, at, fl = M.vec(W); a = watr(W)
        for r in H[H.sym == sym].itertuples():
            jw = W.index.get_loc(r.t); ti = np.searchsorted(d.index, r.t + pd.Timedelta(days=7)) - 1; dt = d.index[ti]
            if dt not in iv.index: continue
            S0 = W.close.values[jw]; U = lv[jw] + .35 * at[jw]; lvl = S0 - LEV * a[jw]; ivd = iv[dt] / 100 / np.sqrt(252)
            p, mw, cc1, b = touch_odds(d, ti, S0, U, lvl, iv_daily=ivd)
            rows.append(dict(sym=sym, t=r.t, iv=iv[dt], ivd=ivd, hcc=cc1, vrp=np.log(ivd / cc1), **{f'q{x:g}': p[i] for i, x in enumerate(LEV)}))
        print(sym, len(rows), flush=True)
    I = pd.DataFrame(rows).merge(H, on=['sym', 't']); pd.to_pickle(I, '/home/claude/fartpie/xs/s983e.pkl'); sys.exit()
# ---------------- evaluation ----------------
from sklearn.linear_model import LogisticRegression
I = pd.read_pickle('/home/claude/fartpie/xs/s983e.pkl'); LV = ['0.5', '1', '1.5', '2', '3']
L = pd.concat([pd.DataFrame(dict(leg=I.leg, t=I.t, sym=I.sym, wk=I.wk, dbear=I.dbear, vrp=I.vrp, lev=x, pH=I[f'p{x}'], pI=I[f'q{x}'], y=I[f'y{x}'].astype(int))) for x in LV], ignore_index=True)
L['era'] = pd.cut(L.t.dt.year, [1989, 1999, 2009, 2019, 2030], labels=['1990-99', '2000-09', '2010-19', '2020+'])
lg = lambda p: np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))
D = pd.get_dummies(L.lev, prefix='l').astype(float)
FE = {'M1 HAR-sim recal': lambda X: np.c_[D.loc[X.index], lg(X.pH)], 'M2 IV-sim recal': lambda X: np.c_[D.loc[X.index], lg(X.pI)],
      'M3 HAR-sim + VRP': lambda X: np.c_[D.loc[X.index], lg(X.pH), X.vrp]}
def fitpred(tr, te, f):
    m = LogisticRegression(C=1e4, fit_intercept=False, max_iter=2000).fit(f(tr), tr.y); return m.predict_proba(f(te))[:, 1]
eras = list(L.era.cat.categories)
for scheme in ('leave-one-era-out', 'walk-forward'):
    P = pd.DataFrame(index=L.index, columns=['M0 base rate'] + list(FE), dtype=float)
    for i, e in enumerate(eras):
        te = L[L.era == e]; tr = L[L.era != e] if scheme == 'leave-one-era-out' else L[L.era.isin(eras[:i])]
        if not len(tr) or not len(te): continue
        P.loc[te.index, 'M0 base rate'] = te.lev.map(tr.groupby('lev').y.mean()).values
        for k, f in FE.items(): P.loc[te.index, k] = fitpred(tr, te, f)
    ok = P.notna().all(1); Q = L[ok]; B = {k: (P.loc[ok, k] - Q.y) ** 2 for k in P}
    B['raw HAR-sim'] = (Q.pH - Q.y) ** 2; B['raw IV-sim'] = (Q.pI - Q.y) ** 2
    print(f"\n983e [{scheme}]: {Q.leg.nunique()} legs, {len(Q) // 5} states ({', '.join(f'{s} {n // 5}' for s, n in Q.sym.value_counts().items())})")
    print("  Brier overall: " + ' | '.join(f"{k} {v.mean():.4f}" for k, v in B.items()))
    print("  by era: " + ' ; '.join(f"{e}: " + ', '.join(f"{k.split()[0]} {B[k][Q.era == e].mean():.4f}" for k in ['M0 base rate', 'M1 HAR-sim recal', 'M2 IV-sim recal', 'M3 HAR-sim + VRP']) for e in Q.era.cat.categories if (Q.era == e).any()))
    legs = Q.leg.unique(); rng = np.random.default_rng(2)
    G = pd.DataFrame({k: v.groupby(Q.leg).sum() for k, v in B.items()}); Nn = Q.groupby('leg').size()
    for cand in ('M2 IV-sim recal', 'M3 HAR-sim + VRP'):
        for ref in ('M1 HAR-sim recal', 'M0 base rate'):
            bs = []
            for _ in range(2000):
                s = rng.choice(legs, len(legs)); bs.append((G.loc[s, ref].sum() - G.loc[s, cand].sum()) / Nn.loc[s].sum())
            bs = np.array(bs); ew = sum(B[cand][Q.era == e].mean() < B[ref][Q.era == e].mean() for e in Q.era.cat.categories if (Q.era == e).any())
            print(f"  {cand} vs {ref}: better in {(bs > 0).mean():.0%} of leg resamples; eras won {ew} of {Q.era.nunique()}")
    print("  calibration by level (realized / M1 / M3 / raw IV-sim mean): " + ' ; '.join(f"{lv} {q.y.mean():.0%}/{P.loc[q.index, 'M1 HAR-sim recal'].mean():.0%}/{P.loc[q.index, 'M3 HAR-sim + VRP'].mean():.0%}/{q.pI.mean():.0%}" for lv, q in Q.groupby('lev')))
    if scheme == 'leave-one-era-out':
        m3 = LogisticRegression(C=1e4, fit_intercept=False, max_iter=2000).fit(FE['M3 HAR-sim + VRP'](L), L.y); print(f"  M3 full-sample VRP coefficient {m3.coef_[0][-1]:+.2f} (HAR logit coef {m3.coef_[0][-2]:+.2f})")
        vq = pd.qcut(Q.vrp, 3, labels=['low VRP', 'mid', 'high VRP'])
        print("  realized minus raw HAR-sim, by VRP tercile: " + ' ; '.join(f"{b}: {(g.y - g.pH).mean():+.0%} (IV/HAR {np.exp(g.vrp).median():.2f}x)" for b, g in Q.groupby(vq, observed=True)))
