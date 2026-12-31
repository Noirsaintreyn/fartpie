"""944 (declared in IDEOLOGY before results): edge-over-noise (XR) score inside the LIVE large-cap book (t713A candidates, 6 slots).
Flips, 943 reads, breadth, HTF / SPY agreement and the 943d mirror noise twin are rebuilt on the live book's bars (premarket + regular, 04:00-16:00, 15m and 1h).
Run from the repo root:  python xs/report_944_book_excess.py build|book"""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
from multiprocessing import Pool
import report_943_remodel as R9
import report_943d_mc_null as MC
LSE = R9.LSE; AGG = R9.AGG; W = R9.W; OUT = '/home/claude/data938/live944.pkl'; SEEDS = 4

def bars_live(f):
    x = pd.read_parquet(f); x['t'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    x = x.drop_duplicates('t').set_index('t').sort_index()[['open', 'high', 'low', 'close', 'volume']]; x['volume'] = x.volume.fillna(0)
    m = x.index.hour * 60 + x.index.minute; return x[(m >= 240) & (m < 960)]
def to1h(x):     # identical to report 935
    mm = x.index.hour * 60 + x.index.minute; k = x.index.normalize() + pd.to_timedelta((mm - 30) // 60 * 60 + 30, unit='m'); return x.groupby(k).agg(AGG)
def bar_ends(X, track):
    step = pd.Timedelta('15min') if track == '15m' else pd.Timedelta('1h'); ends = X.index + step
    return ends.where(~((X.index.hour == 15) & (X.index.minute == 30) & (track == '1h')), X.index + pd.Timedelta('30min'))

def adj_returns(X):
    r = np.log(X.close).diff(); slot = X.index.hour * 60 + X.index.minute; a = r.abs(); nslot = max(len(np.unique(slot)), 1)
    per = a.groupby(slot).transform(lambda s: s.rolling(60, min_periods=20).mean().shift(1)); allm = a.rolling(60 * nslot, min_periods=20 * nslot).mean().shift(1)
    return r / (per / allm).clip(.25, 6)

def feats(X, track, harr, tk):
    o, h, l, c = (X[k].values for k in ('open', 'high', 'low', 'close'))
    rg, lv, at, fl = run_state_machine(X[['open', 'high', 'low', 'close', 'volume']]); lv = np.asarray(lv, float); at = np.asarray(at, float)
    ema = pd.Series(c).ewm(span=20, adjust=False).mean().values; rraw = np.log(X.close).diff().values; ra = adj_returns(X); rav = ra.values
    vol = X.volume.astype(float); vmean = vol.groupby(X.index.hour * 60 + X.index.minute).transform(lambda q: q.rolling(20, min_periods=10).mean().shift(1)); rvol = (vol / vmean.replace(0, np.nan)).values
    bvbar = (np.pi / 2) * (ra.abs() * ra.abs().shift(1)).rolling(W, min_periods=W // 2).mean(); sig_prev = np.sqrt(bvbar.shift(1)).values; sig_now = np.sqrt(bvbar).values
    z = rav / sig_prev; xs = np.clip(z, -4, 4); cp10, drift = R9.bocpd(np.where(np.isfinite(xs), xs, np.nan), R9.HAZ, R9.TAU, R9.RMAX); hu, hd = R9.hawkes(z, R9.JZ_CUT, R9.HAWK_DECAY)
    hr = harr.shift(1).reindex(X.index.normalize()).values; ends = bar_ends(X, track); fl = [(i, s) for i, s in fl]; out = []
    for k, (i, s) in enumerate(fl):
        if k + 1 >= len(fl) or i < W + 5: continue
        j = fl[k + 1][0]; A = at[i]
        if not np.isfinite(A) or A <= 0 or not np.isfinite(lv[i]): continue
        ent = c[i]; ret = s * (c[j] / ent - 1); mfe = ((h[i + 1:j + 1].max() - ent) if s == 1 else (ent - l[i + 1:j + 1].min())) / A
        wr = rav[i - W:i]; wr = wr[np.isfinite(wr)]
        if len(wr) < W // 2: continue
        v1 = wr.var(); s4 = np.convolve(wr, np.ones(4), 'valid'); vr4 = s4.var() / (4 * v1) if v1 > 0 else np.nan; ac1 = np.corrcoef(wr[1:], wr[:-1])[0, 1] if v1 > 0 else np.nan
        pe = R9.perm_entropy(np.cumsum(wr)); rv = (wr ** 2).sum(); bv = (np.pi / 2) * (np.abs(wr[1:]) * np.abs(wr[:-1])).sum() * len(wr) / (len(wr) - 1)
        jsh = max(rv - bv, 0) / rv if rv > 0 else np.nan; semi = s * ((wr[wr > 0] ** 2).sum() - (wr[wr < 0] ** 2).sum()) / rv if rv > 0 else np.nan
        sigw = np.sqrt(bv / len(wr)); jz = s * rav[i] / sigw if sigw > 0 and np.isfinite(rav[i]) else np.nan
        stopd = s * (c[i] - lv[i]) + 0.35 * A; sp = sig_now[i] * c[i]; d_sd = s * drift[i]; th = 2 * d_sd / sp if sp > 0 and np.isfinite(d_sd) else np.nan
        hi40, lo40 = h[i - 40:i + 1].max(), l[i - 40:i + 1].min(); rp = (c[i] - lo40) / (hi40 - lo40) if hi40 > lo40 else .5; rp = rp if s == 1 else 1 - rp
        out.append(dict(tk=tk, tf=track, i=i, side=s, t=X.index[i], tend=ends[i], texit=ends[j], yr=X.index[i].year, ret=ret, mfe=mfe, WIN=float(ret > 0), HIT2=float(mfe >= 2),
                        FALLOUT=float(ret <= 0 and mfe < .5), bars=j - i, stop_atr=stopd / A, atrp=A / ent, ENT40=R9.shan(rraw[i - 40:i + 1]), HARR=hr[i], DIST=abs(c[i] - lv[i]) / A,
                        FLIPBAR=(h[i] - l[i]) / A, PUSH12=s * (c[i] - c[i - 12]) / A, EXT_EMA20=s * (c[i] - ema[i]) / A, RANGE_POS=rp, VR4=vr4, AC1=ac1, PERM=pe, JSHARE=jsh, SEMI=semi, JZ=jz,
                        HAWK=hu[i] if s == 1 else hd[i], CP10=cp10[i], DRIFT=d_sd, FPP=R9.fpp(th, 2 * A, stopd) if stopd > 0 else np.nan, RVOL=rvol[i]))
    return out

def run(f):
    tk = f.split('/')[-1].split('_')[0]; x = bars_live(f)
    try:
        rth = x[(x.index.hour * 60 + x.index.minute) >= 570]; day_rv = (np.log(x.close).diff() ** 2).groupby(x.index.normalize()).sum(); harr = day_rv.rolling(5).mean() / day_rv.rolling(22).mean()
        rows = []; nul = []; rng = np.random.default_rng(sum(ord(ch) * 37 ** k for k, ch in enumerate(tk)) % 2**32)
        for track, X in (('15m', x), ('1h', to1h(x))):
            X = X[(X[['open', 'high', 'low', 'close']] > 0).all(axis=1)]; rows += feats(X, track, harr, tk)
            for sd in range(1, SEEDS + 1):
                o, _ = MC.outcomes(MC.mirror(X, rng), track, tk, 'null', sd); nul += o
        D = rth.groupby(rth.index.normalize()).agg(AGG); dreg = pd.Series(np.asarray(run_state_machine(D)[0]), index=D.index)
        return rows, nul, (tk, dreg)
    except Exception as e:
        import traceback; print(tk, traceback.format_exc()[-500:], flush=True); return [], [], (tk, None)

def build():
    files = [f for f in sorted(glob.glob(LSE + '*_15m_*.parquet')) if not f.split('/')[-1].startswith('SPY')]
    with Pool(2) as p: res = p.map(run, files)
    E = pd.DataFrame([r for x in res for r in x[0]])
    NUL = pd.DataFrame([r for x in res for r in x[1]], columns=['tk', 'tf', 'src', 'seed', 'side', 't', 'ret', 'mfe', 'stop_atr', 'atrp', 'FLIPBAR', 'bars'])
    REG = {tk: d for _, _, (tk, d) in res if d is not None}
    pd.to_pickle((E, NUL, REG), OUT); print(len(E), 'real flips', E.groupby('tf').size().to_dict(), '|', len(NUL), 'null flips')

def book_stage():
    from sklearn.ensemble import HistGradientBoostingRegressor as HGBR, HistGradientBoostingClassifier as HGBC
    from report_689_reversal_regime import SP
    from report_707_learner_largecap import N
    from report_740_afml_lc import verdict, ec, E3
    from report_718_intraday_learner import mstats
    E, NUL, REG = pd.read_pickle(OUT); E['half'] = np.where(E.yr.between(2019, 2021), 'train', 'test')
    NUL['R'] = (NUL.ret / (NUL.stop_atr * NUL.atrp)).clip(-10, 10); NUL['TODm'] = (NUL.t.dt.hour * 60 + NUL.t.dt.minute).astype(float)
    E['R'] = (E.ret / (E.stop_atr * E.atrp)).clip(-10, 10); E['TODm'] = (E.t.dt.hour * 60 + E.t.dt.minute).astype(float)
    GEO = ['stop_atr', 'FLIPBAR', 'atrp', 'side', 'TODm']
    for tf in ('15m', '1h'):
        n = NUL[NUL.tf == tf]; m = E.tf == tf
        cr = HGBR(max_depth=3, learning_rate=.05, max_iter=300, min_samples_leaf=200, random_state=0).fit(n[GEO], n.R); E.loc[m, 'ER0'] = cr.predict(E.loc[m, GEO])
    E['XR'] = E.R - E.ER0
    # breadth (same-side flips by other names at this bar start or the previous flip timestamp of the track)
    for tf in ('15m', '1h'):
        G = E[E.tf == tf]; ts = np.sort(G.t.unique()); idx = {t: k for k, t in enumerate(ts)}; kk = G.t.map(idx).values
        cnt = pd.DataFrame({'k': kk, 's': G.side.values}).groupby(['k', 's']).size().unstack(fill_value=0).reindex(range(len(ts)), fill_value=0)
        for s in (1, -1):
            if s not in cnt: cnt[s] = 0
        cs = {s: cnt[s].values for s in (1, -1)}
        same = [cs[s][k] - 1 + (cs[s][k - 1] if k > 0 else 0) for k, s in zip(kk, G.side.values)]; opp = [cs[-s][k] + (cs[-s][k - 1] if k > 0 else 0) for k, s in zip(kk, G.side.values)]
        E.loc[G.index, 'BRE'] = same; E.loc[G.index, 'BRE_OPP'] = opp
    spy = R9  # SPY daily regime, regular hours
    b = pd.read_parquet(LSE + 'SPY_15m_2018-01-01_2026-08-15.parquet'); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = b.drop_duplicates('t').set_index('t').sort_index(); mm = b.index.hour * 60 + b.index.minute; b = b[(mm >= 570) & (mm < 960)]
    D = b.groupby(b.index.normalize()).agg(AGG); spy_d = pd.Series(np.asarray(run_state_machine(D[['open', 'high', 'low', 'close', 'volume']])[0]), index=D.index)
    def prior(s, day):
        k = s.index.searchsorted(day) - 1; return s.iat[k] if k >= 0 else np.nan
    days = E.t.dt.normalize(); E['HTF_AGREE'] = [s * prior(REG[tk], d) for tk, s, d in zip(E.tk, E.side, days)]
    E['MKT_AGREE'] = [s * prior(spy_d, d) if d <= spy_d.index[-1] + pd.Timedelta(days=1) else np.nan for s, d in zip(E.side, days)]
    FS = ['ENT40', 'HARR', 'DIST', 'FLIPBAR', 'PUSH12', 'EXT_EMA20', 'RANGE_POS', 'VR4', 'AC1', 'PERM', 'JSHARE', 'SEMI', 'JZ', 'HAWK', 'CP10', 'DRIFT', 'FPP', 'BRE', 'BRE_OPP', 'RVOL',
          'HTF_AGREE', 'MKT_AGREE', 'side', 'stop_atr', 'atrp', 'TODm']
    hp = dict(max_depth=3, learning_rate=.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=80, random_state=0)
    print(f"944: {len(E):,} flips on the live book's bars (premarket + regular), " + ', '.join(f"{tf} {len(g):,}" for tf, g in E.groupby('tf')))
    print('Real minus noise twin, mean XR by track and side: ' + ' | '.join(f"{tf} {'L' if s == 1 else 'S'} {g.XR.mean():+.3f}" for (tf, s), g in E.groupby(['tf', 'side'])))
    # ---- scores: M1 and EXP
    E['sM1'] = np.nan; E['cM1'] = np.nan; E['sEXP'] = np.nan; E['cEXP'] = np.nan
    for tf in ('15m', '1h'):
        G = E[E.tf == tf]; tr = G[G.half == 'train']; m = HGBR(**hp).fit(tr[FS], tr.XR); E.loc[G.index, 'sM1'] = m.predict(G[FS])
        ptr = m.predict(tr[FS]); E.loc[G.index, 'cM1'] = np.quantile(ptr[tr.side.values == 1], .2); E.loc[G.index, 'tM1'] = np.quantile(ptr[tr.side.values == 1], .8)
        for ms in pd.date_range('2019-07-01', G.t.max(), freq='MS'):
            known = G[G.texit < ms]; idx = G.index[(G.tend >= ms) & (G.tend < ms + pd.offsets.MonthBegin(1))]
            if len(known) < 3000 or not len(idx): continue
            mm_ = HGBR(**hp).fit(known[FS], known.XR); pk = mm_.predict(known[FS])
            E.loc[idx, 'sEXP'] = mm_.predict(E.loc[idx, FS]); E.loc[idx, 'cEXP'] = np.quantile(pk[known.side.values == 1], .2); E.loc[idx, 'tEXP'] = np.quantile(pk[known.side.values == 1], .8)
    # ---- candidates and matching (same rule as 935: the flip bar is the last bar of the track whose end is at or before the entry)
    T = pd.read_pickle(SP + 't713A.pkl')['T']; C = T[T.entry >= '2019-08-13'].reset_index(drop=True); C['track'] = np.where(C.h1, '1h', '15m')
    L = E[E.side == 1].copy(); hits = []
    for (tk, tr_), g in C.groupby(['tk', 'track']):
        l = L[(L.tk == tk) & (L.tf == tr_)].sort_values('tend')
        if not len(l): continue
        te = l.tend.values
        for ridx, r in g.iterrows():
            k = np.searchsorted(te, np.datetime64(r.entry), side='right') - 1
            if k >= 0 and (np.datetime64(r.entry) - te[k]) <= np.timedelta64(6 if tr_ == '1h' else 18, 'h'): hits.append((ridx, l.index[k]))
    H = pd.DataFrame(hits, columns=['cid', 'eid']).drop_duplicates('cid').set_index('cid')
    for col in ('sM1', 'cM1', 'tM1', 'sEXP', 'cEXP', 'tEXP', 'XR', 'tend'): C.loc[H.index, col] = E.loc[H.eid.values, col].values
    lag = (C.entry - pd.to_datetime(C.tend)).dt.total_seconds() / 60
    print(f"Candidates {len(C):,}; matched to a long flip {C.sM1.notna().mean():.0%} (entry minus flip-bar end: median {lag.median():.0f} min, 90th pct {lag.quantile(.9):.0f} min); EXP-scored {C.sEXP.notna().mean():.0%}")
    print(f"Matched candidates: corr(XR at the matched flip, candidate R proxy ret) {np.corrcoef(C.dropna(subset=['XR']).XR, C.dropna(subset=['XR']).ret)[0, 1]:+.2f}")
    bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
    def book(D, key='RATIO'):
        Y = D.sort_values(['entry', key, 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; pnl = {}; n = 0; w = 0
        for e, x, r in zip(Y.entry.values, Y.exit.values, Y.ret.values):
            op = [o for o in op if o > e]
            if len(op) >= N: continue
            op.append(x); n += 1; w += r > 0; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + r / N
        return pd.Series(pnl).reindex(bd).fillna(0.0), n, w / max(n, 1)
    def fmt(nm, r, n, w):
        c = mstats(r); return f"  {nm:24s} trades {n:5d} win {w:5.1%} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
    base, nb, wb = book(C); print('\nBOOKS (6 slots, live candidates from 2019-08-13):'); print(fmt('LIVE (RATIO order)', base, nb, wb))
    for sch in ('EXP', 'M1'):
        s, cut, top = C['s' + sch], C['c' + sch], C['t' + sch]; sc = s.fillna(s.median())
        V = {'GATE': C[~(s < cut)], 'ORDER': C.assign(SC=sc), 'GATE+ORDER': C[~(s < cut)].assign(SC=sc[~(s < cut)]), 'TOP': C[s >= top]}
        for nm, D in V.items():
            r, n, w = book(D, 'SC' if 'ORDER' in nm else 'RATIO'); ok, ne, p = verdict(r, base, bd)
            print(fmt(f'{sch} {nm}', r, n, w) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
    # who gets skipped: realized outcome of the candidates the gate drops
    for sch in ('EXP', 'M1'):
        s, cut = C['s' + sch], C['c' + sch]; d = C[s < cut]; k = C[~(s < cut) & s.notna()]
        print(f"  {sch} gate drops {len(d):,} candidates: mean ret {d.ret.mean():+.3%} win {(d.ret > 0).mean():.1%} vs kept {k.ret.mean():+.3%} / {(k.ret > 0).mean():.1%} | by era: " +
              ' ; '.join(f"{e} {d[d.entry.dt.year.between(a, b)].ret.mean():+.3%} vs {k[k.entry.dt.year.between(a, b)].ret.mean():+.3%}" for e, (a, b) in E3))
    E.to_pickle('/home/claude/data938/live944_scored.pkl'); C.to_pickle('/home/claude/data938/cand944.pkl')

if __name__ == '__main__':
    {'build': build, 'book': book_stage}[sys.argv[1]]()
