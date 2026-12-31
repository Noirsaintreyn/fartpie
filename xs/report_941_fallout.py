"""941 (declared in IDEOLOGY before results): (1) setups a day from 940's M1 top fifth; (2) which 15m / 1h / 4h flips "fall out" (lose without ever working) and edge reads. Run from the repo root."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
from multiprocessing import Pool
LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
READS = ['PUSH12', 'DIST', 'EXT_EMA20', 'EXT_DVEC', 'RANGE_POS', 'WAVE_LEFT', 'FLIPBAR', 'EXT_VWAP']

def part1():
    import report_940_stock_vol_model as V
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    E = pd.read_pickle('/home/claude/data938/events940.pkl'); E['yr'] = E.day.dt.year; C = E[~E.open & E.BIG.notna()]
    tr = C[C.yr.between(2019, 2021)]; m = HGB(max_depth=3, learning_rate=.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=80, random_state=0).fit(tr[V.FEATS], tr.BIG)
    cut = np.quantile(m.predict_proba(tr[V.FEATS])[:, 1], .8); Z = E[E.yr.between(2023, 2026) & ~E.name.isin(['NDX', 'SPX'])].copy(); Z['top'] = m.predict_proba(Z[V.FEATS])[:, 1] >= cut
    days = pd.bdate_range('2023-01-03', Z.day.max()); nd = len(days)
    print(f'(1) SETUPS A DAY, 2023-26 ({nd} trading days; the universe is ~165 names, daily bars all years, 4h bars only 2025-26 for the 110 Yahoo names)')
    for (tf, d), g in Z.groupby(['tf', 'D']):
        span = pd.bdate_range(g.day.min(), g.day.max()); print(f"   {tf:2s} {'long ' if d == 1 else 'short'}: all events {len(g) / len(span):.1f}/day, top fifth {g.top.sum() / len(span):.2f}/day")
    span = pd.bdate_range('2025-01-02', Z.day.max()); g = Z[Z.day >= '2025-01-02']
    print(f"   2025-26 everything: all {len(g) / len(span):.1f}/day, top fifth {g.top.sum() / len(span):.1f}/day (long {g[(g.D == 1)].top.sum() / len(span):.1f}, short {g[(g.D == -1)].top.sum() / len(span):.1f})")

def frames(b):
    m = b.index.hour * 60 + b.index.minute; b = b[(m >= 570) & (m < 960)]; mm = b.index.hour * 60 + b.index.minute; day = b.index.normalize()
    out = {'15m': b.groupby(day + pd.to_timedelta(mm // 15 * 15, unit='m')).agg(AGG), '1h': b.groupby(day + pd.to_timedelta((mm - 30) // 60 * 60 + 30, unit='m')).agg(AGG),
           '4h': b.groupby(day + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')).agg(AGG), 'D': b.groupby(day).agg(AGG)}
    return out, b

def analyse(F, b15, tk):
    D = F['D']; rgD, lvD, atD, flD = (np.asarray(x) if i < 3 else x for i, x in enumerate(run_state_machine(D[['open', 'high', 'low', 'close', 'volume']])))
    dlv = pd.Series(np.asarray(lvD, float), index=D.index); dat = pd.Series(np.asarray(atD, float), index=D.index)
    tp = (b15.high + b15.low + b15.close) / 3; pv = (tp * b15.volume).groupby(b15.index.normalize()).cumsum(); vv = b15.volume.groupby(b15.index.normalize()).cumsum(); vwap15 = pv / vv.replace(0, np.nan)
    out = []
    for tf in ('15m', '1h', '4h'):
        X = F[tf]; o, h, l, c = (X[k].values for k in ('open', 'high', 'low', 'close')); n = len(X)
        rg, lv, at, fl = run_state_machine(X[['open', 'high', 'low', 'close', 'volume']]); rg = np.asarray(rg); lv = np.asarray(lv, float); at = np.asarray(at, float)
        ema = pd.Series(c).ewm(span=20, adjust=False).mean().values; step = {'15m': 15, '1h': 60, '4h': 240}[tf]
        endt = X.index + pd.Timedelta(minutes=step); endt = endt.where(endt.hour * 60 + endt.minute <= 960, X.index.normalize() + pd.Timedelta('16h'))
        vw = vwap15.reindex(endt - pd.Timedelta('15min'), method='ffill').values
        fl = [(i, s) for i, s in fl]; peaks = {1: [], -1: []}
        for k, (i, s) in enumerate(fl):
            if k + 1 >= len(fl) or i < 40:
                continue
            j = fl[k + 1][0]; A = at[i]
            if not np.isfinite(A) or A <= 0: continue
            ent = c[i]; ret = s * (c[j] / ent - 1); mfe = ((h[i + 1:j + 1].max() - ent) if s == 1 else (ent - l[i + 1:j + 1].min())) / A
            ext_now = s * (c[i] - lv[i - 1]) / A if np.isfinite(lv[i - 1]) else np.nan          # how far past the old vector the flip bar closed
            hist = peaks[s][-10:]; wave = (np.median(hist) - ext_now) if len(hist) >= 5 else np.nan
            dkey = X.index[i].normalize(); kd = dlv.index.searchsorted(dkey) - 1          # daily vector at the PRIOR close
            ext_d = s * (c[i] - dlv.iat[kd]) / dat.iat[kd] if kd >= 0 and np.isfinite(dlv.iat[kd]) and dat.iat[kd] > 0 else np.nan
            hi40, lo40 = h[i - 40:i + 1].max(), l[i - 40:i + 1].min(); rp = (c[i] - lo40) / (hi40 - lo40) if hi40 > lo40 else .5; rp = rp if s == 1 else 1 - rp
            out.append(dict(tk=tk, tf=tf, side='long' if s == 1 else 'short', t=X.index[i], yr=X.index[i].year, ret=ret, mfe=mfe, FALLOUT=float(ret <= 0 and mfe < .5),
                            PUSH12=s * (c[i] - c[i - 12]) / A, DIST=abs(c[i] - lv[i]) / A, EXT_EMA20=s * (c[i] - ema[i]) / A, EXT_DVEC=ext_d, RANGE_POS=rp, WAVE_LEFT=wave,
                            FLIPBAR=(h[i] - l[i]) / A, EXT_VWAP=s * (c[i] - vw[i]) / A if np.isfinite(vw[i]) else np.nan))
            peaks[s].append(mfe + (ext_now if np.isfinite(ext_now) else 0))        # this phase's best extension past the vector, kept for later flips
    return out

def run(f):
    tk = f.split('/')[-1].split('_')[0]
    b = pd.read_parquet(f); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = b.drop_duplicates('t').set_index('t').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b['volume'] = b.volume.fillna(0)
    F, b15 = frames(b)
    try: return analyse(F, b15, tk)
    except Exception as e: print(tk, e, flush=True); return []

def part2():
    files = [f for f in sorted(glob.glob(LSE + '*_15m_*.parquet')) if not f.split('/')[-1].startswith('SPY')]
    with Pool(2) as p: R = p.map(run, files)
    E = pd.DataFrame([r for x in R for r in x]); E.to_pickle('/home/claude/data938/fallout941.pkl'); E['half'] = np.where(E.yr.between(2019, 2021), 'train', 'test')
    E['era'] = pd.cut(E.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26'])
    print(f'\n(2) FALLOUT: {len(E):,} flips; fallout rate ' + ', '.join(f"{tf} {g.FALLOUT.mean():.0%}" for tf, g in E.groupby('tf')) + f"; fallouts are {E[E.ret <= 0].FALLOUT.mean():.0%} of losers")
    print('   fifths (cuts from 2019-21): fallout% / win% / peak(med ATR) / ret, lowest -> highest fifth')
    for tf in ('15m', '1h', '4h'):
        for side in ('long', 'short'):
            G = E[(E.tf == tf) & (E.side == side)]; tr = G[G.half == 'train']; print(f'  -- {tf} {side} (n {len(G):,}, fallout {G.FALLOUT.mean():.0%}, win {G.ret.gt(0).mean():.0%})')
            for rd in READS:
                qs = tr[rd].dropna().quantile([.2, .4, .6, .8]).values
                if len(np.unique(qs)) < 4: continue
                g = G[G[rd].notna()].assign(q=lambda d: np.digitize(d[rd], qs)); t = g.groupby('q').agg(fo=('FALLOUT', 'mean'), w=('ret', lambda x: (x > 0).mean()), pk=('mfe', 'median'), r=('ret', 'mean'))
                # same direction in both halves?
                sgn = []
                for hf in ('train', 'test'):
                    gg = g[g.half == hf].groupby('q').FALLOUT.mean(); sgn.append(np.sign(gg.iloc[-1] - gg.iloc[0]) if len(gg) == 5 else 0)
                print(f'     {rd:9s} ' + ' | '.join(f"{t.fo.iat[i]:.0%}/{t.w.iat[i]:.0%}/{t.pk.iat[i]:.2f}/{t.r.iat[i]:+.2%}" for i in range(len(t))) + f"   {'consistent' if sgn[0] == sgn[1] != 0 else 'flips sign'}")
    # skip model
    from sklearn.linear_model import LogisticRegression
    print('\n   SKIP MODEL (logistic on the eight reads, fit 2019-21; skip the worst fifth by predicted fallout, cut from 2019-21):')
    for tf in ('15m', '1h', '4h'):
        for side in ('long', 'short'):
            G = E[(E.tf == tf) & (E.side == side)].copy(); X = G[READS].clip(-20, 20); med = X[G.half == 'train'].median(); X = X.fillna(med)
            mu, sd = X[G.half == 'train'].mean(), X[G.half == 'train'].std().replace(0, 1); Xs = (X - mu) / sd
            lg = LogisticRegression(C=.5, max_iter=2000).fit(Xs[G.half == 'train'], G[G.half == 'train'].FALLOUT); G['pf'] = lg.predict_proba(Xs)[:, 1]
            cut = G[G.half == 'train'].pf.quantile(.8); G['skip'] = G.pf >= cut; res = []; ok = True
            for hf in ('train', 'test'):
                g = G[G.half == hf]; k, s_ = g[~g.skip], g[g.skip]
                ok &= (k.FALLOUT.mean() < g.FALLOUT.mean()) and (k.ret.gt(0).mean() > g.ret.gt(0).mean()) and (k.ret.mean() > g.ret.mean())
                res.append(f"{hf}: kept fallout {k.FALLOUT.mean():.0%} vs all {g.FALLOUT.mean():.0%}, win {k.ret.gt(0).mean():.1%} vs {g.ret.gt(0).mean():.1%}, ret {k.ret.mean():+.2%} vs {g.ret.mean():+.2%}; skipped win {s_.ret.gt(0).mean():.0%} ret {s_.ret.mean():+.2%}")
            ne = sum((g[~g.skip].ret.gt(0).mean() > g.ret.gt(0).mean()) and (g[~g.skip].ret.mean() > g.ret.mean()) for _, g in G.groupby('era') if len(g) > 50)
            co = ', '.join(f"{r} {c_:+.2f}" for r, c_ in sorted(zip(READS, lg.coef_[0]), key=lambda z: -abs(z[1]))[:4])
            print(f"   {tf} {side}: " + ' | '.join(res) + f" | eras {ne}/5 -> {'COUNTS' if ok and ne >= 4 else 'no'} | biggest weights: {co}")

if __name__ == '__main__':
    part1(); part2()
