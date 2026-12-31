"""943 (declared in IDEOLOGY before results): remodel the flip as a change-point decision.
Chop = serial dependence (variance ratio, lag-1 autocorrelation, permutation entropy) instead of Shannon entropy.
Jump = bipower jump share, signed semivariance, flip-bar jump z, Hawkes self-excitation instead of total vol.
Change point = Bayesian online change-point detection (Adams-MacKay 2007); decision = first-passage probability of +2 ATR before the vector stop.
Run from the repo root:  python xs/report_943_remodel.py build|model"""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
from multiprocessing import Pool
from numba import njit
LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
OUT = '/home/claude/data938/events943.pkl'; W = 60; HAZ = 1 / 100; TAU = 0.3; RMAX = 400; JZ_CUT = 3.0; HAWK_DECAY = 10.0
OLD = ['ENT40', 'HARR', 'DIST', 'FLIPBAR', 'PUSH12', 'EXT_EMA20', 'RANGE_POS']
NEW = ['VR4', 'AC1', 'PERM', 'JSHARE', 'SEMI', 'JZ', 'HAWK', 'CP10', 'DRIFT', 'FPP']

# ---------------- math ----------------
@njit(cache=True)
def bocpd(x, haz, tau, rmax):
    """Adams-MacKay online change-point detection, Normal data with unit variance and an unknown mean ~ N(0, tau^2).
    Returns P(run length < 10) and the posterior mean of the current segment's drift after each observation."""
    n = len(x); k0 = 1.0 / (tau * tau); lh, l1h = np.log(haz), np.log(1 - haz)
    logR = np.full(rmax, -np.inf); S = np.zeros(rmax); N = np.zeros(rmax); logR[0] = 0.0; m = 1
    cp10 = np.full(n, np.nan); drift = np.full(n, np.nan)
    for t in range(n):
        xt = x[t]
        if not np.isfinite(xt):
            continue
        newR = np.full(rmax, -np.inf); newS = np.zeros(rmax); newN = np.zeros(rmax)
        cpacc = -np.inf
        for r in range(m):
            mu = S[r] / (N[r] + k0); v = 1.0 + 1.0 / (N[r] + k0)
            lp = -0.5 * np.log(2 * np.pi * v) - 0.5 * (xt - mu) ** 2 / v + logR[r]
            g = lp + l1h; c = lp + lh
            cpacc = c if cpacc == -np.inf else max(cpacc, c) + np.log1p(np.exp(-abs(cpacc - c)))
            rr = r + 1 if r + 1 < rmax else rmax - 1
            if newR[rr] == -np.inf:
                newR[rr] = g; newS[rr] = S[r] + xt; newN[rr] = N[r] + 1
            else:      # truncation bucket: merge (keep the longer run's stats)
                a = newR[rr]; newR[rr] = max(a, g) + np.log1p(np.exp(-abs(a - g)))
        newR[0] = cpacc; newS[0] = 0.0; newN[0] = 0.0
        m = min(m + 1, rmax); mx = -np.inf
        for r in range(m):
            if newR[r] > mx: mx = newR[r]
        tot = 0.0
        for r in range(m): tot += np.exp(newR[r] - mx)
        lz = mx + np.log(tot); p10 = 0.0; d = 0.0
        for r in range(m):
            logR[r] = newR[r] - lz; S[r] = newS[r]; N[r] = newN[r]; p = np.exp(logR[r])
            if r < 10: p10 += p
            d += p * S[r] / (N[r] + k0)
        cp10[t] = p10; drift[t] = d
    return cp10, drift

@njit(cache=True)
def hawkes(z, cut, decay):
    """Self-exciting jump intensity before each bar: sum of exp(-age/decay) over past bars with z>cut (up) and z<-cut (down)."""
    n = len(z); up = np.zeros(n); dn = np.zeros(n); a = np.exp(-1.0 / decay); u = 0.0; d = 0.0
    for t in range(n):
        up[t] = u; dn[t] = d      # intensity from bars strictly before t
        u *= a; d *= a
        if np.isfinite(z[t]):
            if z[t] > cut: u += 1.0
            elif z[t] < -cut: d += 1.0
    return up, dn

def perm_entropy(y, order=3):
    """Bandt-Pompe permutation entropy, normalised to [0, 1]."""
    if len(y) < order + 5: return np.nan
    pats = np.argsort(np.lib.stride_tricks.sliding_window_view(y, order), axis=1, kind='stable')
    code = pats[:, 0] * 9 + pats[:, 1] * 3 + pats[:, 2]; _, cnt = np.unique(code, return_counts=True); p = cnt / cnt.sum()
    return -(p * np.log(p)).sum() / np.log(6)

def fpp(theta, a, b):
    """P(drifted Brownian motion starting at 0 hits +a before -b); theta = 2 mu / sigma^2."""
    if not (np.isfinite(theta) and a > 0 and b > 0): return np.nan
    if abs(theta) < 1e-9: return b / (a + b)
    if theta > 0: return -np.expm1(-min(theta * b, 700)) / -np.expm1(-min(theta * (a + b), 700))
    t = -theta; return float(np.exp(np.log(np.expm1(min(t * b, 700))) - np.log(np.expm1(min(t * (a + b), 700)))))

def shan(x, nb=10):
    x = x[np.isfinite(x)]
    if len(x) < 5: return np.nan
    lo, hi = x.min(), x.max()
    if hi <= lo: return np.nan
    c = np.bincount(np.minimum(((x - lo) / (hi - lo) * nb).astype(int), nb - 1), minlength=nb) / len(x); c = c[c > 0]; return -(c * np.log(c)).sum() / np.log(nb)

# ---------------- data ----------------
def frames(b):
    m = b.index.hour * 60 + b.index.minute; b = b[(m >= 570) & (m < 960)]; mm = b.index.hour * 60 + b.index.minute; day = b.index.normalize()
    return {'15m': b.groupby(day + pd.to_timedelta(mm // 15 * 15, unit='m')).agg(AGG), '1h': b.groupby(day + pd.to_timedelta((mm - 30) // 60 * 60 + 30, unit='m')).agg(AGG),
            '4h': b.groupby(day + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')).agg(AGG), 'D': b.groupby(day).agg(AGG)}, b

def adj_returns(X, tf):
    """Log returns with the intraday periodicity removed (Andersen-Bollerslev style): divide by the trailing 60-day mean |r| of the same time-of-day slot
    relative to the trailing mean |r| of all slots. Daily bars are left as they are."""
    r = np.log(X.close).diff()
    if tf == 'D': return r
    slot = X.index.hour * 60 + X.index.minute; a = r.abs()
    per = a.groupby(slot).transform(lambda s: s.rolling(60, min_periods=20).mean().shift(1))
    nslot = {'15m': 26, '1h': 7, '4h': 2}[tf]; allm = a.rolling(60 * nslot, min_periods=20 * nslot).mean().shift(1)
    f = (per / allm).clip(.25, 6); return r / f

def analyse(F, b15, tk):
    day_rv = (np.log(b15.close).diff() ** 2).groupby(b15.index.normalize()).sum()        # daily realized variance from 15m bars
    harr = (day_rv.rolling(5).mean() / day_rv.rolling(22).mean())
    out = []
    for tf in ('15m', '1h', '4h', 'D'):
        X = F[tf]; o, h, l, c = (X[k].values for k in ('open', 'high', 'low', 'close')); n = len(X)
        rg, lv, at, fl = run_state_machine(X[['open', 'high', 'low', 'close', 'volume']]); lv = np.asarray(lv, float); at = np.asarray(at, float)
        ema = pd.Series(c).ewm(span=20, adjust=False).mean().values; rraw = np.log(X.close).diff().values
        ra = adj_returns(X, tf); rav = ra.values
        vol = X.volume.astype(float)
        vmean = (vol.rolling(20, min_periods=10).mean().shift(1) if tf == 'D' else vol.groupby(X.index.hour * 60 + X.index.minute).transform(lambda q: q.rolling(20, min_periods=10).mean().shift(1)))
        rvol = (vol / vmean.replace(0, np.nan)).values
        bvbar = (np.pi / 2) * (ra.abs() * ra.abs().shift(1)).rolling(W, min_periods=W // 2).mean()      # bipower variance per bar
        sig_prev = np.sqrt(bvbar.shift(1)).values; sig_now = np.sqrt(bvbar).values
        z = rav / sig_prev; xs = np.clip(z, -4, 4)
        cp10, drift = bocpd(np.where(np.isfinite(xs), xs, np.nan), HAZ, TAU, RMAX)
        hu, hd = hawkes(z, JZ_CUT, HAWK_DECAY)
        if tf == 'D': hr = harr.reindex(X.index).values           # daily flip at the close: today's RV is known
        else: hr = harr.shift(1).reindex(X.index.normalize()).values
        fl = [(i, s) for i, s in fl]
        for k, (i, s) in enumerate(fl):
            if k + 1 >= len(fl) or i < W + 5: continue
            j = fl[k + 1][0]; A = at[i]
            if not np.isfinite(A) or A <= 0 or not np.isfinite(lv[i]): continue
            ent = c[i]; ret = s * (c[j] / ent - 1); mfe = ((h[i + 1:j + 1].max() - ent) if s == 1 else (ent - l[i + 1:j + 1].min())) / A
            wr = rav[i - W:i]; wr = wr[np.isfinite(wr)]
            if len(wr) < W // 2: continue
            v1 = wr.var(); s4 = np.convolve(wr, np.ones(4), 'valid'); vr4 = s4.var() / (4 * v1) if v1 > 0 else np.nan
            ac1 = np.corrcoef(wr[1:], wr[:-1])[0, 1] if v1 > 0 else np.nan
            pe = perm_entropy(np.cumsum(wr)); rv = (wr ** 2).sum(); bv = (np.pi / 2) * (np.abs(wr[1:]) * np.abs(wr[:-1])).sum() * len(wr) / (len(wr) - 1)
            jsh = max(rv - bv, 0) / rv if rv > 0 else np.nan; semi = s * ((wr[wr > 0] ** 2).sum() - (wr[wr < 0] ** 2).sum()) / rv if rv > 0 else np.nan
            sigw = np.sqrt(bv / len(wr)); jz = s * rav[i] / sigw if sigw > 0 and np.isfinite(rav[i]) else np.nan
            hawk = (hu[i] if s == 1 else hd[i]); hawk_opp = (hd[i] if s == 1 else hu[i])
            stopd = s * (c[i] - lv[i]) + 0.35 * A                                      # distance to the close that flips the vector back
            sp = sig_now[i] * c[i]; d_sd = s * drift[i]                                # drift in sigma units, trade direction
            th = 2 * d_sd / sp if sp > 0 and np.isfinite(d_sd) else np.nan             # theta = 2 mu / sigma^2 with mu = d * sigma
            hi40, lo40 = h[i - 40:i + 1].max(), l[i - 40:i + 1].min(); rp = (c[i] - lo40) / (hi40 - lo40) if hi40 > lo40 else .5; rp = rp if s == 1 else 1 - rp
            out.append(dict(tk=tk, tf=tf, side=s, t=X.index[i], yr=X.index[i].year, ret=ret, mfe=mfe, WIN=float(ret > 0), HIT2=float(mfe >= 2), FALLOUT=float(ret <= 0 and mfe < .5),
                            bars=j - i, stop_atr=stopd / A, atrp=A / ent,
                            ENT40=shan(rraw[i - 40:i + 1]), HARR=hr[i], DIST=abs(c[i] - lv[i]) / A, FLIPBAR=(h[i] - l[i]) / A, PUSH12=s * (c[i] - c[i - 12]) / A,
                            EXT_EMA20=s * (c[i] - ema[i]) / A, RANGE_POS=rp,
                            VR4=vr4, AC1=ac1, PERM=pe, JSHARE=jsh, SEMI=semi, JZ=jz, HAWK=hawk, HAWK_OPP=hawk_opp, CP10=cp10[i], DRIFT=d_sd,
                            FPP=fpp(th, 2 * A, stopd) if stopd > 0 else np.nan, RVOL=rvol[i]))
    return out

def run(f):
    tk = f.split('/')[-1].split('_')[0]
    b = pd.read_parquet(f); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = b.drop_duplicates('t').set_index('t').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b['volume'] = b.volume.fillna(0)
    F, b15 = frames(b)
    try: return analyse(F, b15, tk)
    except Exception as e:
        import traceback; print(tk, e, traceback.format_exc()[-400:], flush=True); return []

def build():
    files = [f for f in sorted(glob.glob(LSE + '*_15m_*.parquet')) if not f.split('/')[-1].startswith('SPY')]
    with Pool(2) as p: R = p.map(run, files)
    E = pd.DataFrame([r for x in R for r in x]); E.to_pickle(OUT); print(len(E), 'flips', E.groupby('tf').size().to_dict())

# ---------------- model ----------------
def model():
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    from sklearn.metrics import roc_auc_score as AUC
    from scipy.stats import spearmanr
    E = pd.read_pickle(OUT); E['half'] = np.where(E.yr.between(2019, 2021), 'train', 'test')
    E['era'] = pd.cut(E.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26'])
    TFS = ['15m', '1h', '4h', 'D']
    print(f"943 REMODEL: {len(E):,} flips on 54 names, regular hours, 2018 to ~2026-09 | " + ', '.join(f"{tf} {len(g):,}" for tf, g in E.groupby('tf')))
    print('Rates by timeframe: ' + ' | '.join(f"{tf}: win {g.WIN.mean():.0%}, hit 2 ATR {g.HIT2.mean():.0%}, fallout {g.FALLOUT.mean():.0%}" for tf, g in E.groupby('tf')))

    print('\n(A) FIFTHS OF EACH NEW MEASURE (cuts from 2019-21, both sides pooled, side-signed where it has a direction). Cells: win / hit2 / fallout / mean ret, lowest -> highest fifth;')
    print('    "same way" = the top-minus-bottom difference in HIT2 has the same sign in 2019-21 and in the test years.')
    for tf in TFS:
        G = E[E.tf == tf]; tr = G[G.half == 'train']; print(f'  -- {tf} (n {len(G):,})')
        for rd in NEW + ['HAWK_OPP', 'ENT40', 'HARR']:
            qs = tr[rd].dropna().quantile([.2, .4, .6, .8]).values
            if len(np.unique(qs)) < 4:
                # many zeros (Hawkes): split zero vs >0
                g = G[G[rd].notna()]; z0 = g[g[rd] <= 0]; z1 = g[g[rd] > 0]
                print(f"     {rd:9s} =0: {z0.WIN.mean():.0%}/{z0.HIT2.mean():.0%}/{z0.FALLOUT.mean():.0%}/{z0.ret.mean():+.2%} (n {len(z0):,}) | >0: {z1.WIN.mean():.0%}/{z1.HIT2.mean():.0%}/{z1.FALLOUT.mean():.0%}/{z1.ret.mean():+.2%} (n {len(z1):,})")
                continue
            g = G[G[rd].notna()].assign(q=lambda d: np.digitize(d[rd], qs)); t = g.groupby('q').agg(w=('WIN', 'mean'), h2=('HIT2', 'mean'), fo=('FALLOUT', 'mean'), r=('ret', 'mean'))
            sg = []
            for hf in ('train', 'test'):
                gg = g[g.half == hf].groupby('q').HIT2.mean(); sg.append(np.sign(gg.iloc[-1] - gg.iloc[0]) if len(gg) == 5 else 0)
            print(f'     {rd:9s} ' + ' | '.join(f"{t.w.iat[i]:.0%}/{t.h2.iat[i]:.0%}/{t.fo.iat[i]:.0%}/{t.r.iat[i]:+.2%}" for i in range(len(t))) + f"   cuts {np.round(qs, 3).tolist()}   {'same way' if sg[0] == sg[1] != 0 else 'FLIPS'}")

    print('\n(B) OLD vs OLD+NEW (gradient boosting, depth 3, fit 2019-21, side as a feature). Test = 2018 + 2022+. Top fifth = predictions above the 2019-21 80th percentile.')
    hp = dict(max_depth=3, learning_rate=.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=80, random_state=0)
    res = {}
    for y in ('WIN', 'HIT2'):
        for tf in TFS:
            G = E[E.tf == tf].copy(); tr = G[G.half == 'train']; te = G[G.half == 'test']; row = {}
            for nm, fs in (('old', OLD + ['side']), ('new', OLD + NEW + ['side'])):
                m = HGB(**hp).fit(tr[fs], tr[y]); G['p_' + nm] = m.predict_proba(G[fs])[:, 1]
                cut = np.quantile(G.loc[G.half == 'train', 'p_' + nm], .8); G['top_' + nm] = G['p_' + nm] >= cut
                row[nm + '_auc'] = AUC(G.loc[G.half == 'test', y], G.loc[G.half == 'test', 'p_' + nm])
            better = True; txt = []
            for hf in ('train', 'test'):
                g = G[G.half == hf]; o_, n_ = g[g.top_old], g[g.top_new]
                better &= (n_.WIN.mean() > o_.WIN.mean()) and (n_.ret.mean() > o_.ret.mean())
                txt.append(f"{hf}: top new win {n_.WIN.mean():.1%} hit2 {n_.HIT2.mean():.1%} ret {n_.ret.mean():+.2%} vs old {o_.WIN.mean():.1%} / {o_.HIT2.mean():.1%} / {o_.ret.mean():+.2%} (all {g.WIN.mean():.1%} / {g.HIT2.mean():.1%} / {g.ret.mean():+.2%})")
            eras = []
            for e_, g in G.groupby('era'):
                if len(g) < 100: continue
                o_, n_ = g[g.top_old], g[g.top_new]; eras.append(f"{e_} {n_.WIN.mean():.0%}/{n_.ret.mean():+.2%} vs {o_.WIN.mean():.0%}/{o_.ret.mean():+.2%}")
            gain = row['new_auc'] - row['old_auc']; res[(y, tf)] = (gain >= .01, better)
            print(f"  {y:4s} {tf:3s}: test AUC old {row['old_auc']:.3f} -> new {row['new_auc']:.3f} ({gain:+.3f}) | " + ' | '.join(txt) + f" | top fifth better both halves: {better}")
            print(f"            eras (new top win/ret vs old top): " + ' ; '.join(eras))
            E.loc[G.index, 'p_new_' + y] = G['p_new']; E.loc[G.index, 'p_old_' + y] = G['p_old']; E.loc[G.index, 'top_new_' + y] = G['top_new']; E.loc[G.index, 'top_old_' + y] = G['top_old']
    for y in ('WIN', 'HIT2'):
        ok = [tf for tf in TFS if res[(y, tf)][0] and res[(y, tf)][1]]; print(f"  PASS(1) for {y}: AUC +0.01 and top fifth better on {len(ok)}/4 ({', '.join(ok) or 'none'}) -> {'PASS' if len(ok) >= 3 else 'FAIL'}")
    E.to_pickle(OUT.replace('.pkl', '_scored.pkl'))

    print('\n(C) FPP CALIBRATION on the test years: deciles of FPP -> mean FPP vs realized share reaching +2 ATR before the vector exit (HIT2); Spearman over decile means.')
    for tf in TFS:
        g = E[(E.tf == tf) & (E.half == 'test') & E.FPP.notna()].copy(); g['d'] = pd.qcut(g.FPP.rank(method='first'), 10, labels=False); t = g.groupby('d').agg(f=('FPP', 'mean'), h=('HIT2', 'mean'), w=('WIN', 'mean'), r=('ret', 'mean'))
        rho = spearmanr(t.f, t.h).correlation
        print(f"  {tf:3s} rho {rho:+.2f} | " + ' '.join(f"{t.f.iat[i]:.2f}->{t.h.iat[i]:.0%}" for i in range(10)) + f" | win bottom/top decile {t.w.iat[0]:.0%}/{t.w.iat[-1]:.0%}, ret {t.r.iat[0]:+.2%}/{t.r.iat[-1]:+.2%}")
    print('    (FPP uses a fixed stop and the BOCPD drift; the real exit trails, so the level is not expected to match, only the order.)')

    print('\n(D) WHICH NEW MEASURES CARRY IT: test AUC of the HIT2 model with one block removed (drop-block), per timeframe.')
    blocks = {'chop (VR4, AC1, PERM)': ['VR4', 'AC1', 'PERM'], 'jump (JSHARE, SEMI, JZ, HAWK)': ['JSHARE', 'SEMI', 'JZ', 'HAWK'], 'change point (CP10, DRIFT, FPP)': ['CP10', 'DRIFT', 'FPP']}
    for tf in TFS:
        G = E[E.tf == tf]; tr = G[G.half == 'train']; te = G[G.half == 'test']; full = OLD + NEW + ['side']
        base = AUC(te.HIT2, HGB(**hp).fit(tr[full], tr.HIT2).predict_proba(te[full])[:, 1]); s_ = []
        for bn, bl in blocks.items():
            fs = [f for f in full if f not in bl]; s_.append(f"without {bn} {AUC(te.HIT2, HGB(**hp).fit(tr[fs], tr.HIT2).predict_proba(te[fs])[:, 1]) - base:+.3f}")
        print(f"  {tf:3s} full {base:.3f} | " + ' | '.join(s_))

if __name__ == '__main__':
    {'build': build, 'model': model}[sys.argv[1]]()
