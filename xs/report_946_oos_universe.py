"""946 (declared in IDEOLOGY before results): the 943 findings on names never used (Yahoo daily 2022-26, 60m 2024-26). Run from the repo root:  python xs/report_946_oos_universe.py build|report"""
import sys, json, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
from multiprocessing import Pool
import report_943_remodel as R9, report_943d_mc_null as MC, report_944_book_excess as B
RAW = '/home/claude/data938/raw/'; OUT = '/home/claude/data938/oos946.pkl'; SEEDS = 4; AGG = R9.AGG
LSE_NAMES = {f.split('/')[-1].split('_')[0] for f in glob.glob(R9.LSE + '*.parquet')}
ETF = {'GLD', 'IWM', 'QQQ', 'SLV', 'SMH', 'SOXX', 'TLT', 'XLK', 'SPY'}
NAMES = [t for t in open('/home/claude/data931/universe2.txt').read().split() if t not in LSE_NAMES and t not in ETF]
def yj(path, daily):
    r = json.load(open(path))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t.normalize() if daily else t).dropna(subset=['open', 'high', 'low', 'close']); d['volume'] = d.volume.fillna(0)
    d = d[~d.index.duplicated(keep='last')].sort_index()
    if not daily: d = d[(d.index.minute == 30) & (d.index.hour >= 9) & (d.index.hour <= 15)]
    return d[(d[['open', 'high', 'low', 'close']] > 0).all(axis=1)]
def run(tk):
    try:
        D = yj(f'{RAW}{tk}_1d.json', True); H = yj(f'{RAW}{tk}_60m.json', False)
        if len(D) < 300 or len(H) < 600: return [], [], None
        harr = pd.Series(np.nan, index=D.index)          # not used by the transfer model
        rows = []; nul = []; rng = np.random.default_rng(sum(ord(ch) * 41 ** k for k, ch in enumerate(tk)) % 2**32)
        for tf, X in (('1h', H), ('D', D)):
            ev = B.feats(X, '1h' if tf == '1h' else '15m', harr, tk)
            for e in ev: e['tf'] = tf
            rows += ev
            for sd in range(1, SEEDS + 1):
                o, _ = MC.outcomes(MC.mirror(X, rng), tf, tk, 'null', sd); nul += o
        dreg = pd.Series(np.asarray(run_state_machine(D)[0]), index=D.index); Wk = D.resample('W-FRI').agg(AGG).dropna(subset=['close'])
        wreg = pd.Series(np.asarray(run_state_machine(Wk)[0]), index=Wk.index)
        return rows, nul, (tk, dreg, wreg)
    except Exception as e:
        print(tk, repr(e)[:200], flush=True); return [], [], None
def build():
    with Pool(2) as p: res = p.map(run, NAMES)
    E = pd.DataFrame([r for x in res for r in x[0]]); NUL = pd.DataFrame([r for x in res for r in x[1]], columns=['tk', 'tf', 'src', 'seed', 'side', 't', 'ret', 'mfe', 'stop_atr', 'atrp', 'FLIPBAR', 'bars'])
    REG = {x[2][0]: (x[2][1], x[2][2]) for x in res if x[2] is not None}; pd.to_pickle((E, NUL, REG), OUT)
    print(len(NAMES), 'names tried,', len(REG), 'used;', len(E), 'real flips', E.groupby('tf').size().to_dict(), '|', len(NUL), 'null flips')
def report():
    from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
    E, NUL, REG = pd.read_pickle(OUT); E['yr'] = E.t.dt.year
    for X in (E, NUL):
        X['R'] = (X.ret / (X.stop_atr * X.atrp)).clip(-10, 10); X['WIN'] = (X.ret > 0).astype(float); X['FALLOUT'] = ((X.ret <= 0) & (X.mfe < .5)).astype(float); X['TODm'] = (X.t.dt.hour * 60 + X.t.dt.minute).astype(float)
    def wt(a, b): a, b = a.dropna(), b.dropna(); return (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b))
    print(f"946 OUT-OF-SAMPLE NAMES: {len(REG)} names not in the 54 (no ETFs); {len(E):,} real flips (" + ', '.join(f"{tf} {len(g):,}" for tf, g in E.groupby('tf')) + "); daily 2022-26, 1h 2024-02 to 2026-12")
    print('\n(1) REAL vs NOISE: WIN | R (t)')
    p1 = []
    for tf in ('1h', 'D'):
        for sd in (1, -1):
            r_, n_ = E[(E.tf == tf) & (E.side == sd)], NUL[(NUL.tf == tf) & (NUL.side == sd)]; t = wt(r_.R, n_.R)
            if sd == 1: p1.append(r_.R.mean() > n_.R.mean() and t >= 2)
            yrs = ' ; '.join(f"{y} {r_[r_.yr == y].R.mean() - n_[n_.t.dt.year == y].R.mean():+.2f}" for y in sorted(r_.yr.unique()))
            print(f"  {tf:2s} {'long ' if sd == 1 else 'short'}: WIN {r_.WIN.mean():.1%} vs {n_.WIN.mean():.1%} | R {r_.R.mean():+.3f} vs {n_.R.mean():+.3f} (t {t:+.1f}) | n {len(r_):,} | real-minus-noise R by year: {yrs}")
    print(f"  PASS(1) longs beat noise on both timeframes: {all(p1)}")
    GEO = {'1h': ['stop_atr', 'FLIPBAR', 'atrp', 'side', 'TODm'], 'D': ['stop_atr', 'FLIPBAR', 'atrp', 'side']}
    for tf in ('1h', 'D'):
        n = NUL[NUL.tf == tf]; m = E.tf == tf; cr = HGBR(max_depth=3, learning_rate=.05, max_iter=300, min_samples_leaf=200, random_state=0).fit(n[GEO[tf]], n.R); E.loc[m, 'ER0'] = cr.predict(E.loc[m, GEO[tf]])
    E['XR'] = E.R - E.ER0
    # HTF and market agreement
    g = json.load(open(RAW + 'IDX_GSPC_1d.json'))['chart']['result'][0]; q = g['indicators']['quote'][0]
    S = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=pd.to_datetime(g['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()).dropna(subset=['close'])
    S = S[~S.index.duplicated(keep='last')]; S['volume'] = S.volume.fillna(0); sreg = pd.Series(np.asarray(run_state_machine(S)[0]), index=S.index)
    def prior(s, day): k = s.index.searchsorted(day) - 1; return s.iat[k] if k >= 0 else np.nan
    htf = []
    for tk, tf, s, t in zip(E.tk, E.tf, E.side, E.t):
        d, w = REG[tk]; day = t.normalize()
        h = prior(w, day - pd.Timedelta(days=day.weekday())) if tf == 'D' else prior(d, day); htf.append(s * h)
    E['HTF_AGREE'] = htf; E['MKT_AGREE'] = [s * prior(sreg, t.normalize()) for s, t in zip(E.side, E.t)]
    print('\n(2) HTF AGREEMENT: n / WIN / R / XR, agree vs against')
    p2 = []
    for tf in ('1h', 'D'):
        G = E[E.tf == tf]; a, d = G[G.HTF_AGREE > 0], G[G.HTF_AGREE < 0]; p2.append(a.XR.mean() > d.XR.mean())
        print(f"  {tf:2s}: agree {len(a):,}/{a.WIN.mean():.0%}/{a.R.mean():+.2f}/{a.XR.mean():+.2f} vs against {len(d):,}/{d.WIN.mean():.0%}/{d.R.mean():+.2f}/{d.XR.mean():+.2f} | by year XR agree-against: " +
              ' ; '.join(f"{y} {a[a.yr == y].XR.mean() - d[d.yr == y].XR.mean():+.2f}" for y in sorted(G.yr.unique())))
        for sd in (1, -1):
            aa, dd = a[a.side == sd], d[d.side == sd]; print(f"       {'long ' if sd == 1 else 'short'}: agree {len(aa):,}/{aa.WIN.mean():.0%}/{aa.R.mean():+.2f}R vs against {len(dd):,}/{dd.WIN.mean():.0%}/{dd.R.mean():+.2f}R")
    print(f"  PASS(2): D {p2[1]}, 1h {p2[0]}")
    # transfer model from the 54 LSE names (943e table, regular hours)
    L = pd.read_pickle('/home/claude/data938/events943e.pkl'); L['TODm'] = (L.t.dt.hour * 60 + L.t.dt.minute).astype(float)
    FS = ['ENT40', 'DIST', 'FLIPBAR', 'PUSH12', 'EXT_EMA20', 'RANGE_POS', 'VR4', 'AC1', 'PERM', 'JSHARE', 'SEMI', 'JZ', 'HAWK', 'CP10', 'DRIFT', 'FPP', 'RVOL', 'HTF_AGREE', 'MKT_AGREE', 'side', 'stop_atr', 'atrp']
    hp = dict(max_depth=3, learning_rate=.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=80, random_state=0)
    print('\n(3) TRANSFER: XR model fit on the 54 LSE names (2019-21), scoring the new names. Top fifth = above the 80th percentile of its LSE training predictions.')
    p3 = []
    for tf in ('1h', 'D'):
        fs = FS + (['TODm'] if tf == '1h' else []); tr = L[(L.tf == tf) & L.yr.between(2019, 2021)]; m = HGBR(**hp).fit(tr[fs], tr.XR); cut = np.quantile(m.predict(tr[fs]), .8)
        G = E[E.tf == tf].copy(); G['p'] = m.predict(G[fs]); G['top'] = G.p >= cut; tp = G[G.top]
        yrs = []; ny = 0
        for y, g in G.groupby('yr'):
            t_ = g[g.top]
            if len(t_) < 20: continue
            ok = t_.R.mean() > g.R.mean() and t_.XR.mean() > g.XR.mean(); ny += ok; yrs.append(f"{y} {t_.WIN.mean():.0%}/{t_.R.mean():+.2f}R vs {g.WIN.mean():.0%}/{g.R.mean():+.2f}R")
        need = 3 if tf == '1h' else 4; ok = tp.R.mean() > G.R.mean() and tp.XR.mean() > G.XR.mean() and ny >= need; p3.append(ok)
        print(f"  {tf:2s}: top fifth n {len(tp):,} ({len(tp) / len(G):.0%} of flips) win {tp.WIN.mean():.1%} R {tp.R.mean():+.2f} XR {tp.XR.mean():+.2f} peak {tp.mfe.median():.2f} vs all {G.WIN.mean():.1%} / {G.R.mean():+.2f} / {G.XR.mean():+.2f} / {G.mfe.median():.2f} | corr(p, XR) {np.corrcoef(G.p, G.XR)[0, 1]:+.3f}")
        print(f"       years ({ny} good): " + ' ; '.join(yrs) + f" -> {'OK' if ok else 'no'}")
        for sd in (1, -1):
            g = G[G.side == sd]; t_ = g[g.top]; print(f"       {'long ' if sd == 1 else 'short'}: top {len(t_):,} {t_.WIN.mean():.0%}/{t_.R.mean():+.2f}R vs all {len(g):,} {g.WIN.mean():.0%}/{g.R.mean():+.2f}R")
    print(f"  PASS(3): 1h {p3[0]}, D {p3[1]}")
    print('\n(4) TIGHT-STOP FALLOUT real vs noise (stop-distance fifths, cuts from real): fallout real/noise | WIN real/noise')
    for tf in ('1h', 'D'):
        r_, n_ = E[E.tf == tf], NUL[NUL.tf == tf]; qs = r_.stop_atr.quantile([.2, .4, .6, .8]).values
        a = r_.assign(q=np.digitize(r_.stop_atr, qs)).groupby('q').agg(fo=('FALLOUT', 'mean'), w=('WIN', 'mean')); b = n_.assign(q=np.digitize(n_.stop_atr, qs)).groupby('q').agg(fo=('FALLOUT', 'mean'), w=('WIN', 'mean'))
        print(f"  {tf:2s}: " + ' | '.join(f"{a.fo.iat[i]:.0%}/{b.fo.iat[i]:.0%} {a.w.iat[i]:.0%}/{b.w.iat[i]:.0%}" for i in range(5)))
    E.to_pickle('/home/claude/data938/oos946_scored.pkl')
if __name__ == '__main__':
    {'build': build, 'report': report}[sys.argv[1]]()
