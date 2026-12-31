"""947 (declared in IDEOLOGY before results): persistence measures (DFA Hurst, variance-ratio ladder, efficiency ratio, HTF persistence) as reads on XR.
Reads events943e.pkl (943 regular-hours table with XR). Run from the repo root:  python xs/report_947_persistence.py build|report"""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from multiprocessing import Pool
import report_943_remodel as R9
OUT = '/home/claude/data938/persist947.pkl'; AGG = R9.AGG; WIN_ = 120
def dfa(x, scales=(8, 11, 15, 21, 30)):
    x = x[np.isfinite(x)]
    if len(x) < 60: return np.nan
    y = np.cumsum(x - x.mean()); F = []
    for s in scales:
        n = len(y) // s
        if n < 2: return np.nan
        seg = y[:n * s].reshape(n, s); t = np.arange(s); A = np.vstack([t, np.ones(s)]).T
        coef = np.linalg.lstsq(A, seg.T, rcond=None)[0]; res = seg.T - A @ coef; F.append(np.sqrt((res ** 2).mean()))
    F = np.array(F); return np.polyfit(np.log(scales), np.log(F), 1)[0] if (F > 0).all() else np.nan
def vr(x, q):
    x = x[np.isfinite(x)]
    if len(x) < 4 * q: return np.nan
    v1 = x.var(); sq = np.convolve(x, np.ones(q), 'valid'); return sq.var() / (q * v1) if v1 > 0 else np.nan
def er(x, n=20):
    x = x[np.isfinite(x)][-n:]
    if len(x) < n: return np.nan
    d = np.abs(x).sum(); return abs(x.sum()) / d if d > 0 else np.nan
def run(args):
    tk, f, ev = args
    b = pd.read_parquet(f); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = b.drop_duplicates('t').set_index('t').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b['volume'] = b.volume.fillna(0)
    F, _ = R9.frames(b); out = []
    Wk = F['D'].resample('W-FRI').agg(AGG).dropna(subset=['close']); rD = np.log(F['D'].close).diff(); rW = np.log(Wk.close).diff()
    for tf in ('15m', '1h', '4h', 'D'):
        X = F[tf]; ra = R9.adj_returns(X, tf).values; pos = pd.Series(np.arange(len(X)), index=X.index); g = ev[ev.tf == tf]
        for idx, t, s in zip(g.index, g.t, g.side):
            if t not in pos.index: continue
            i = int(pos[t]); w = ra[max(0, i - WIN_):i]
            if tf == 'D': hs = rW[rW.index < t - pd.Timedelta(days=t.weekday())].values[-WIN_:]          # weekly bars completed before this week
            else: hs = rD[rD.index < t.normalize()].values[-WIN_:]
            hsf = hs[np.isfinite(hs)]; herd = (hsf[-20:].sum() / np.abs(hsf[-20:]).sum()) * s if len(hsf) >= 20 and np.abs(hsf[-20:]).sum() > 0 else np.nan
            out.append(dict(idx=idx, HURST=dfa(w), VR2=vr(w, 2), VR8=vr(w, 8), VR16=vr(w, 16), ER20=er(w), HTF_HURST=dfa(hs), HTF_ER20=er(hs), HTF_DIR_ER=herd))
    return out
def build():
    E = pd.read_pickle('/home/claude/data938/events943e.pkl'); jobs = []
    for f in sorted(glob.glob(R9.LSE + '*_15m_*.parquet')):
        tk = f.split('/')[-1].split('_')[0]
        if tk == 'SPY': continue
        jobs.append((tk, f, E[E.tk == tk][['tf', 't', 'side']]))
    with Pool(2) as p: res = p.map(run, jobs)
    P = pd.DataFrame([r for x in res for r in x]).set_index('idx'); E = E.join(P); E.to_pickle(OUT); print(len(E), 'flips;', P.notna().mean().round(2).to_dict())
def report():
    from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
    E = pd.read_pickle(OUT); TFS = ['15m', '1h', '4h', 'D']; MEAS = ['HURST', 'VR2', 'VR8', 'VR16', 'ER20', 'HTF_HURST', 'HTF_ER20', 'HTF_DIR_ER']
    print(f"947 PERSISTENCE on {len(E):,} flips (54 names, regular hours). XR = R minus the noise twin (943e). Fifths cut from 2019-21. cells: XR / R / WIN")
    counts = {m: [] for m in MEAS}
    for tf in TFS:
        G = E[E.tf == tf]; tr = G[G.half == 'train']; print(f'  -- {tf} (all flips XR {G.XR.mean():+.3f})')
        for m in MEAS:
            qs = tr[m].dropna().quantile([.2, .4, .6, .8]).values
            if len(np.unique(qs)) < 4: continue
            g = G[G[m].notna()].assign(q=lambda d: np.digitize(d[m], qs)); t = g.groupby('q').agg(xr=('XR', 'mean'), r=('R', 'mean'), w=('WIN', 'mean'))
            hs = [x.iloc[-1] - x.iloc[0] for x in (g[g.half == h].groupby('q').XR.mean() for h in ('train', 'test'))]; same = np.sign(hs[0]) == np.sign(hs[1]) != 0
            end = 4 if hs[0] > 0 else 0; ne = sum(gg[gg.q == end].XR.mean() > gg.XR.mean() for _, gg in g.groupby('era') if (gg.q == end).sum() >= 15)
            ok = same and ne >= 4; counts[m] += [tf] if ok else []
            print(f"     {m:10s} " + ' | '.join(f"{t.xr.iat[i]:+.2f}/{t.r.iat[i]:+.2f}/{t.w.iat[i]:.0%}" for i in range(len(t))) + f"   cuts {np.round(qs, 2).tolist()} | top-bottom XR train {hs[0]:+.2f} test {hs[1]:+.2f} | favoured fifth eras {ne}/5 -> {'COUNTS' if ok else '-'}")
    keep = [m for m, v in counts.items() if len(v) >= 2]; print('  measures that count on >= 2 timeframes: ' + (', '.join(f"{m} ({'/'.join(counts[m])})" for m in keep) or 'none'))
    base = ['ENT40', 'HARR', 'DIST', 'FLIPBAR', 'PUSH12', 'EXT_EMA20', 'RANGE_POS', 'VR4', 'AC1', 'PERM', 'JSHARE', 'SEMI', 'JZ', 'HAWK', 'CP10', 'DRIFT', 'FPP', 'BRE', 'BRE_OPP', 'RVOL', 'HTF_AGREE', 'MKT_AGREE', 'side', 'stop_atr', 'atrp', 'TODm']
    hp = dict(max_depth=3, learning_rate=.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=80, random_state=0)
    print('\n  MODEL: 943e M1 features vs + counting measures (fit 2019-21). test-years top fifth: WIN / R / XR / peak (n)')
    wins = 0
    for tf in TFS:
        G = E[E.tf == tf].copy(); tr = G[G.half == 'train']; te = G[G.half == 'test']; res = {}
        for nm, fs in (('943e', base), ('+persist', base + keep)):
            fs = [f for f in fs if not (tf == 'D' and f == 'TODm')]; m = HGBR(**hp).fit(tr[fs], tr.XR); cut = np.quantile(m.predict(tr[fs]), .8); tp = te[m.predict(te[fs]) >= cut]; res[nm] = tp
            eras = ' ; '.join(f"{e} {q.R.mean():+.2f}" for e, q in tp.groupby('era') if len(q) >= 15)
            print(f"   {tf:3s} {nm:9s} {tp.WIN.mean():.1%} / {tp.R.mean():+.2f} / {tp.XR.mean():+.2f} / {tp.mfe.median():.2f} (n {len(tp)}) | eras R: {eras}")
        b_ = res['+persist'].R.mean() > res['943e'].R.mean() and res['+persist'].XR.mean() > res['943e'].XR.mean(); wins += b_
    print(f"  PASS(model): better on {wins}/4 -> {'PASS' if wins >= 3 and keep else 'FAIL'}")
if __name__ == '__main__':
    {'build': build, 'report': report}[sys.argv[1]]()
