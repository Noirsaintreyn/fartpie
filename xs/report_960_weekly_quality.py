"""960 (declared in IDEOLOGY before results): weekly bull-flip quality vs chop, on noise-twin excess. Run: python -I xs/report_960_weekly_quality.py"""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
exec(open('/home/claude/fartpie/xs/scan958_weekly_monthly.py').read().split('rows = []; hist = []')[0])      # bars() / vec() / NAMES / ETF
import report_943d_mc_null as MC
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
CUR = ['AFRM', 'TSLA', 'CHWY', 'RBLX', 'UPS', 'WYNN', 'U', 'LOW', 'TSN']
def flips(W, Mreg, tk, src, seed):
    rg, lv, at, fl = vec(W); c, h, l, v = W.close.values, W.high.values, W.low.values, W.volume.values; n = len(W); out = []; fi = [i for i, _ in fl]
    for k, (i, s) in enumerate(fl):
        if s != 1 or i < 60 or not np.isfinite(at[i]) or at[i] <= 0: continue
        j = fl[k + 1][0] if k + 1 < len(fl) else n - 1; stop = lv[i] - .35 * at[i]; d = c[i] - stop
        if d <= 0: continue
        r = np.diff(np.log(c[i - 20:i + 1])); er = abs(r.sum()) / np.abs(r).sum() if np.abs(r).sum() > 0 else np.nan
        ma = np.nan
        if Mreg is not None:
            mk = Mreg.index.searchsorted(W.index[i].replace(day=1)) - 1; ma = Mreg.iat[mk] if mk >= 0 else np.nan
        vm = v[i - 20:i].mean()
        out.append(dict(tk=tk, src=src, seed=seed, t=W.index[i], open=k + 1 >= len(fl), R=np.clip((c[j] - c[i]) / d, -10, 10), ret=c[j] / c[i] - 1, WIN=float(c[j] > c[i]),
                        stop_atr=d / at[i], atrp=at[i] / c[i], FLIPBAR=(h[i] - l[i]) / at[i], DIST=(c[i] - lv[i]) / at[i], WHIP26=sum(1 for x in fi if i - 26 <= x < i),
                        ER20=er, MOM=c[i - 4] / c[i - 52] - 1, M_AGREE=ma, RVOL=v[i] / vm if vm > 0 else np.nan))
    return out
rows = []
for tk in NAMES:
    if tk in ETF: continue
    try: W = bars(tk, '1wk'); Mo = bars(tk, '1mo')
    except Exception: continue
    if len(W) < 120: continue
    Mreg = pd.Series(vec(Mo)[0], index=Mo.index) if len(Mo) >= 40 else None
    rows += flips(W, Mreg, tk, 'real', 0); rng = np.random.default_rng(sum(ord(ch) * 67 ** k for k, ch in enumerate(tk)) % 2**32)
    for sd in range(1, 5): rows += flips(MC.mirror(W, rng), None, tk, 'null', sd)
E = pd.DataFrame(rows); E['yr'] = E.t.dt.year; E = E[E.yr >= 2018]; E['half'] = np.where(E.yr.between(2019, 2021), 'train', 'test')
N = E[E.src == 'null']; R_ = E[E.src == 'real'].copy(); GEO = ['stop_atr', 'FLIPBAR', 'atrp']
m = HGBR(max_depth=3, learning_rate=.05, max_iter=200, min_samples_leaf=100, random_state=0).fit(N[GEO], N.R); R_['XR'] = R_.R - m.predict(R_[GEO])
print(f"960 WEEKLY BULL FLIPS (stocks, 2018-2026): {len(R_)} real flips on {R_.tk.nunique()} names; noise flips {len(N)}. R vs the stop at the flip, clipped +-10; open trades at the Dec 31 close.")
print(f"All flips: win {R_.WIN.mean():.0%}, mean R {R_.R.mean():+.2f} vs noise {N.R.mean():+.2f}, mean XR {R_.XR.mean():+.2f}, median return {R_.ret.median():+.1%}, n train {(R_.half == 'train').sum()} / test {(R_.half == 'test').sum()}")
print('\nREADS (fifths cut on all real flips; M_AGREE as bear / bull). cells: n / win / R / XR / median return. COUNTS = favoured end beats all on XR and R in both halves, same sign.')
keep = {}
for rd in ('WHIP26', 'ER20', 'FLIPBAR', 'DIST', 'MOM', 'M_AGREE', 'RVOL'):
    g = R_[R_[rd].notna()].copy()
    if rd == 'M_AGREE': g['q'] = (g[rd] > 0).astype(int); qs = None
    elif rd == 'WHIP26': g['q'] = np.clip(g[rd], 0, 3).astype(int); qs = [0, 1, 2, '3+']
    else: qs = g[rd].quantile([.2, .4, .6, .8]).values; g['q'] = np.digitize(g[rd], qs)
    t = g.groupby('q').agg(n=('R', 'size'), w=('WIN', 'mean'), r=('R', 'mean'), xr=('XR', 'mean'), md=('ret', 'median'))
    hs = []
    for hf in ('train', 'test'):
        q = g[g.half == hf].groupby('q').agg(xr=('XR', 'mean'), r=('R', 'mean')); hs.append(q)
    sgn = [np.sign(q.xr.iloc[-1] - q.xr.iloc[0]) for q in hs]; end = t.index[-1] if sgn[0] > 0 else t.index[0]
    ok = sgn[0] == sgn[1] != 0 and all((g[(g.half == hf) & (g.q == end)].XR.mean() > g[g.half == hf].XR.mean()) and (g[(g.half == hf) & (g.q == end)].R.mean() > g[g.half == hf].R.mean()) for hf in ('train', 'test'))
    keep[rd] = (ok, end, qs)
    lab = ' | '.join(f"{int(r.n)}/{r.w:.0%}/{r.r:+.2f}/{r.xr:+.2f}/{r.md:+.0%}" for _, r in t.iterrows())
    print(f"  {rd:8s} {lab}  cuts {np.round(qs, 2).tolist() if qs is not None and rd != 'WHIP26' else qs} | XR top-bottom train {hs[0].xr.iloc[-1] - hs[0].xr.iloc[0]:+.2f} test {hs[1].xr.iloc[-1] - hs[1].xr.iloc[0]:+.2f} -> {'COUNTS (favoured: ' + str(end) + ')' if ok else '-'}")
# the current flips
print('\nCURRENT WEEKLY BULL FLIPS on the same reads:')
C = []
for tk in CUR:
    W = bars(tk, '1wk'); Mo = bars(tk, '1mo'); Mreg = pd.Series(vec(Mo)[0], index=Mo.index)
    f = flips(W, Mreg, tk, 'real', 0); f = [x for x in f if x['t'] >= pd.Timestamp('2026-10-25')]
    if f: C.append(f[-1])
C = pd.DataFrame(C)
print(C[['tk', 't', 'WHIP26', 'ER20', 'FLIPBAR', 'DIST', 'MOM', 'M_AGREE', 'RVOL', 'stop_atr']].to_string(index=False, float_format=lambda x: f'{x:.2f}'))
R_.to_pickle('/home/claude/data958/weekly960.pkl'); C.to_pickle('/home/claude/data958/weekly960_current.pkl')
