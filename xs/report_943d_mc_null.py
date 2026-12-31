"""943d (declared in IDEOLOGY before results): Monte Carlo null of the exact vector rules. Each bar is mirrored with probability 1/2 (gap and body change sign, wicks swap),
which keeps ranges, volatility clustering, intraday seasonality, gaps and jumps but removes drift and directional serial dependence.
Run from the repo root:  python xs/report_943d_mc_null.py build|report"""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
from multiprocessing import Pool
import report_943_remodel as R
OUT = '/home/claude/data938/mc943d.pkl'; SEEDS = 4; TFS = ['15m', '1h', '4h', 'D']

def mirror(X, rng):
    o, h, l, c = (X[k].values.astype(float) for k in ('open', 'high', 'low', 'close'))
    cp = np.r_[o[0], c[:-1]]; gap = np.log(o / cp); body = np.log(c / o); up = np.log(h / np.maximum(o, c)); dn = np.log(np.minimum(o, c) / l)
    e = rng.choice([-1.0, 1.0], size=len(c)); lc = np.log(o[0]) + np.cumsum(e * (gap + body))      # gap[0] is 0 (previous close taken as the first open)
    lo_ = np.r_[np.log(o[0]), lc[:-1] + e[1:] * gap[1:]]
    O, C = np.exp(lo_), np.exp(lc); hi = np.maximum(O, C); lw = np.minimum(O, C)
    H = np.where(e > 0, hi * np.exp(up), hi * np.exp(dn)); L = np.where(e > 0, lw * np.exp(-dn), lw * np.exp(-up))
    return pd.DataFrame({'open': O, 'high': H, 'low': L, 'close': C, 'volume': X.volume.values}, index=X.index)

def outcomes(X, tf, tk, src, seed):
    o, h, l, c = (X[k].values for k in ('open', 'high', 'low', 'close'))
    rg, lv, at, fl = run_state_machine(X[['open', 'high', 'low', 'close', 'volume']]); lv = np.asarray(lv, float); at = np.asarray(at, float); fl = [(i, s) for i, s in fl]; out = []
    for k, (i, s) in enumerate(fl):
        if k + 1 >= len(fl) or i < R.W + 5: continue
        j = fl[k + 1][0]; A = at[i]
        if not np.isfinite(A) or A <= 0 or not np.isfinite(lv[i]): continue
        ent = c[i]; ret = s * (c[j] / ent - 1); mfe = ((h[i + 1:j + 1].max() - ent) if s == 1 else (ent - l[i + 1:j + 1].min())) / A; stopd = s * (c[i] - lv[i]) + 0.35 * A
        out.append((tk, tf, src, seed, s, X.index[i], ret, mfe, stopd / A, A / ent, (h[i] - l[i]) / A, j - i))
    return out, len(X)

def run(f):
    tk = f.split('/')[-1].split('_')[0]
    b = pd.read_parquet(f); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = b.drop_duplicates('t').set_index('t').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b['volume'] = b.volume.fillna(0)
    F, _ = R.frames(b); rows = []; nbars = []
    rng = np.random.default_rng(sum(ord(ch) * 31 ** k for k, ch in enumerate(tk)) % 2**32)
    for tf in TFS:
        X = F[tf].dropna(subset=['open', 'high', 'low', 'close']); X = X[(X[['open', 'high', 'low', 'close']] > 0).all(axis=1)]
        o, n = outcomes(X, tf, tk, 'real', 0); rows += o; nbars.append((tk, tf, 'real', 0, n))
        for sd in range(1, SEEDS + 1):
            o, n = outcomes(mirror(X, rng), tf, tk, 'null', sd); rows += o; nbars.append((tk, tf, 'null', sd, n))
    return rows, nbars

def build():
    files = [f for f in sorted(glob.glob(R.LSE + '*_15m_*.parquet')) if not f.split('/')[-1].startswith('SPY')]
    with Pool(2) as p: res = p.map(run, files)
    E = pd.DataFrame([r for x in res for r in x[0]], columns=['tk', 'tf', 'src', 'seed', 'side', 't', 'ret', 'mfe', 'stop_atr', 'atrp', 'FLIPBAR', 'bars'])
    N = pd.DataFrame([r for x in res for r in x[1]], columns=['tk', 'tf', 'src', 'seed', 'nbars'])
    pd.to_pickle((E, N), OUT); print(len(E), E.groupby(['tf', 'src']).size().to_dict())

def report():
    E, N = pd.read_pickle(OUT); E['yr'] = E.t.dt.year; E['half'] = np.where(E.yr.between(2019, 2021), 'train', 'test')
    E['era'] = pd.cut(E.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26'])
    E['WIN'] = (E.ret > 0).astype(float); E['HIT2'] = (E.mfe >= 2).astype(float); E['FALLOUT'] = ((E.ret <= 0) & (E.mfe < .5)).astype(float); E['R'] = (E.ret / (E.stop_atr * E.atrp)).clip(-10, 10)
    mins = E.t.dt.hour * 60 + E.t.dt.minute; E['TOD'] = np.digitize(mins, [630, 720, 840])
    def wt(a, b):
        a, b = a.dropna(), b.dropna(); return (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b))
    print(f"943d MONTE CARLO NULL: the exact vector rules on real bars vs the same bars randomly mirrored ({SEEDS} seeds). 54 names, regular hours, 2018 to ~2026-09.")
    print("Null keeps every bar's range, vol clustering, intraday seasonality, gaps and jumps; it removes drift and directional serial dependence.")
    print('R = return at the vector exit / stop distance, clipped +-10.\n')
    print('(1) REAL vs NULL by timeframe and side. cells: flips per 1,000 bars | WIN | HIT2 | FALLOUT | mean R  (real vs null; t for R and WIN)')
    verdict = {}
    for tf in TFS:
        nb = N[N.tf == tf].groupby('src').nbars.sum() / N[N.tf == tf].groupby('src').seed.nunique()
        for sd in (1, -1):
            g = E[(E.tf == tf) & (E.side == sd)]; r_, n_ = g[g.src == 'real'], g[g.src == 'null']
            fr = len(r_) / nb['real'] * 1000; fn = len(n_) / SEEDS / nb['null'] * 1000
            tR, tW = wt(r_.R, n_.R), wt(r_.WIN, n_.WIN)
            halves = all(r_[r_.half == h].WIN.mean() > n_[n_.half == h].WIN.mean() for h in ('train', 'test'))
            ok = (r_.R.mean() > n_.R.mean()) and tR >= 3 and halves; verdict[(tf, sd)] = ok
            print(f"  {tf:3s} {'long ' if sd == 1 else 'short'}: flips/1k {fr:.1f} vs {fn:.1f} | WIN {r_.WIN.mean():.1%} vs {n_.WIN.mean():.1%} (t {tW:+.1f}) | HIT2 {r_.HIT2.mean():.1%} vs {n_.HIT2.mean():.1%} | "
                  f"FALLOUT {r_.FALLOUT.mean():.1%} vs {n_.FALLOUT.mean():.1%} | R {r_.R.mean():+.3f} vs {n_.R.mean():+.3f} (t {tR:+.1f}) | stop {r_.stop_atr.median():.2f} vs {n_.stop_atr.median():.2f} ATR -> {'REAL EDGE' if ok else 'no'}")
        dl = E[(E.tf == tf) & (E.side == 1)]; ds = E[(E.tf == tf) & (E.side == -1)]
        dn = [(dl[dl.src == 'real'].R.mean() - dl[dl.src == 'null'].R.mean() + ds[ds.src == 'real'].R.mean() - ds[ds.src == 'null'].R.mean()) / 2]
        se = 0.5 * np.sqrt(sum(q[q.src == s_].R.var() / len(q[q.src == s_]) for q in (dl, ds) for s_ in ('real', 'null')))
        hv = []
        for h in ('train', 'test'):
            a, b = dl[dl.half == h], ds[ds.half == h]; hv.append((a[a.src == 'real'].R.mean() - a[a.src == 'null'].R.mean() + b[b.src == 'real'].R.mean() - b[b.src == 'null'].R.mean()) / 2)
        print(f"        DRIFT-NEUTRAL edge (exploratory: mean of long and short real-minus-null R, since market drift helps one side and hurts the other): {dn[0]:+.3f}R (t {dn[0] / se:+.1f}); train {hv[0]:+.3f}R, test {hv[1]:+.3f}R")
        g = E[E.tf == tf]; es = []
        for e, q in g.groupby('era'):
            r_, n_ = q[q.src == 'real'], q[q.src == 'null']; es.append(f"{e} WIN {r_.WIN.mean() - n_.WIN.mean():+.1%} R {r_.R.mean() - n_.R.mean():+.2f}")
        print(f"        real minus null by era (both sides): " + ' ; '.join(es))

    def pattern(name, col, cuts_from_real=True, bins=None, tfs=TFS):
        print(f'\n(2) {name}: real vs null by bucket (cuts from real 2019-21). cells: WIN real/null | FALLOUT real/null | R real/null. Gap = top bucket minus bottom.')
        for tf in tfs:
            G = E[E.tf == tf]; qs = bins if bins is not None else G[(G.src == 'real') & (G.half == 'train')][col].quantile([.2, .4, .6, .8]).values
            G = G.assign(q=np.digitize(G[col], qs) if bins is None or col != 'TOD' else G[col])
            t = G.groupby(['q', 'src']).agg(w=('WIN', 'mean'), fo=('FALLOUT', 'mean'), r=('R', 'mean')).unstack('src')
            real_more = []
            for h in ('train', 'test'):
                q = G[G.half == h].groupby(['q', 'src']).agg(w=('WIN', 'mean'), r=('R', 'mean')).unstack('src')
                gw = (q.w.real.iloc[-1] - q.w.real.iloc[0]) - (q.w.null.iloc[-1] - q.w.null.iloc[0]); gr = (q.r.real.iloc[-1] - q.r.real.iloc[0]) - (q.r.null.iloc[-1] - q.r.null.iloc[0])
                real_more.append((gw, gr))
            # the declared rule: REAL only if the real top-minus-bottom gap EXCEEDS the null gap (real minus null > 0) for WIN and R in both halves, in the direction the real pattern runs
            dirn = np.sign(t.w.real.iat[-1] - t.w.real.iat[0])
            same = all(dirn * x[0] > 0 and dirn * x[1] > 0 for x in real_more)
            print(f"  {tf:3s} " + ' | '.join(f"{t.w.real.iat[i]:.0%}/{t.w.null.iat[i]:.0%} {t.fo.real.iat[i]:.0%}/{t.fo.null.iat[i]:.0%} {t.r.real.iat[i]:+.2f}/{t.r.null.iat[i]:+.2f}" for i in range(len(t)))
                  + f"\n       real gap minus null gap (WIN, R): train {real_more[0][0]:+.1%}, {real_more[0][1]:+.2f} | test {real_more[1][0]:+.1%}, {real_more[1][1]:+.2f} -> {'REAL pattern beyond the rules' if same else 'mechanical (or not stable)'}")
    pattern('STOP DISTANCE', 'stop_atr'); pattern('FLIP-BAR SIZE', 'FLIPBAR'); pattern('TIME OF DAY (9:30 / 10:30 / 12 / 14)', 'TOD', bins=[0, 1, 2, 3], tfs=['15m', '1h'])

if __name__ == '__main__':
    {'build': build, 'report': report}[sys.argv[1]]()
