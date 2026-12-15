"""Report 736 (declared in IDEOLOGY.md 736): each vector lens (RTH / premarket+RTH / extended 04-20, 15m / 1h / 4h / daily) as its own story
(state, age, distance to its line) inside the 300-flip online learner, linear and tree, on the 720 / 718 LONG flips. Run from the repo root.
Env TFS=15m,1h,4h (default all)."""
import os, sys, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from report_689_reversal_regime import SP
from report_707_learner_largecap import UP, clean
from report_713_dealer_learner import online
from report_718_intraday_learner import FEATS, ERA, K, day_cut, mstats, book
from vector_pine import run_state_machine

LENS = ['RTH15', 'RTH1H', 'RTH4H', 'PRE15', 'PRE1H', 'EXT15', 'EXT1H', 'D']
STORY = [f'{l}_{k}' for l in LENS for k in ('S', 'AGE', 'DIST')]
BRK = 0.35
def ecagr(r, a, b):
    x = r[(r.index.year >= a) & (r.index.year <= b)]; return mstats(x)[1] if len(x) > 20 else np.nan

def load15(path):
    H = pd.read_parquet(path); H['dt'] = pd.to_datetime(H.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    H = H[(H.volume > 0) & (H.dt.dt.dayofweek < 5)].drop_duplicates('dt').sort_values('dt').set_index('dt')[['open', 'high', 'low', 'close', 'volume']]
    return H

def agg(H, rule):
    x = H.assign(tend=H.index + pd.Timedelta('15min'))
    if rule == '15m': return x
    B = x.groupby([x.index.normalize(), pd.Grouper(freq=rule, origin='start_day', offset='9h30min')]).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'),
                                                                                                            close=('close', 'last'), volume=('volume', 'sum'), tend=('tend', 'max')).dropna(subset=['close'])
    B.index = B.index.get_level_values(1); return B.sort_index()

def lens_arrays(B):
    reg, lv, atr, _ = run_state_machine(B[['open', 'high', 'low', 'close']].assign(datetime=B.index)); reg, lv, atr = np.asarray(reg), np.asarray(lv, float), np.asarray(atr, float)
    end = B.tend.values.astype('datetime64[ns]'); n = len(B); start = np.empty(n, dtype='datetime64[ns]')
    for i in range(n): start[i] = end[i] if i == 0 or reg[i] != reg[i - 1] else start[i - 1]
    line = np.where(reg == 1, lv - BRK * atr, lv + BRK * atr)
    dist = np.where(atr > 0, (B.close.values - line) / atr, np.nan)
    return end, reg, start, dist

def lookup(L, ts):
    end, reg, start, dist = L; k = np.searchsorted(end, ts, side='right') - 1; ok = k >= 0; k = np.clip(k, 0, None)
    S = np.where(ok, reg[k], np.nan).astype(float); S[S == 0] = np.nan
    age = np.where(ok, np.log1p((ts - start[k]) / np.timedelta64(1, 'h')), np.nan); d = np.where(ok, dist[k], np.nan)
    return S, age, d

def online_gbm(T, feats, runner=False, window=300, imp_log=None):
    sc = pd.Series(np.nan, index=T.index); ex = T.sort_values('exit'); xv = ex.exit.values; day = T.t.dt.normalize()
    for d in np.sort(day.unique()):
        Wn = ex.iloc[:np.searchsorted(xv, d)].tail(window); today = T.index[day == d]
        if len(Wn) < window: continue
        y = (Wn.net >= Wn.net.quantile(.9)).astype(int) if runner else Wn.y
        if y.nunique() < 2: continue
        m = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0).fit(Wn[feats].values, y.values)
        sc[today] = m.predict_proba(T.loc[today, feats].values)[:, 1]
        if imp_log is not None: imp_log.append(pd.Series(m.feature_importances_, index=feats))
    return sc

if __name__ == '__main__':
    files = {os.path.basename(f).split('_15m_')[0]: f for f in sorted(glob.glob(UP + 'lse_ohlcv_cache/*_15m_*.parquet'))}
    A = pd.read_pickle(SP + 'a720.pkl'); A = A[A.tk.isin(files)].copy(); A['t'] = pd.to_datetime(A.t); A['exit'] = pd.to_datetime(A.exit); A['y'] = (A.net > 0).astype(int)
    RAW = pd.read_pickle(SP + 'daily660.pkl'); cache = SP + 's736.pkl'
    if os.path.exists(cache): ST = pd.read_pickle(cache)
    else:
        parts = []
        for tk in (os.getenv('NAMES').split(',') if os.getenv('NAMES') else sorted(A.tk.unique())):
            H = load15(files[tk]); m = H.index.hour * 60 + H.index.minute
            Ls = {'RTH15': agg(H[(m >= 570) & (m < 960)], '15m'), 'RTH1H': agg(H[(m >= 570) & (m < 960)], '1h'), 'RTH4H': agg(H[(m >= 570) & (m < 960)], '4h'),
                  'PRE15': agg(H[(m >= 240) & (m < 960)], '15m'), 'PRE1H': agg(H[(m >= 240) & (m < 960)], '1h'),
                  'EXT15': agg(H[(m >= 240) & (m < 1200)], '15m'), 'EXT1H': agg(H[(m >= 240) & (m < 1200)], '1h')}
            if tk in RAW:
                q = clean(RAW[tk]); Dd = q[['open', 'high', 'low', 'close', 'volume']].copy(); ix = pd.DatetimeIndex(pd.to_datetime(Dd.index)); Dd.index = ix.tz_localize(None) if ix.tz is not None else ix
                Dd['tend'] = Dd.index.normalize() + pd.Timedelta(hours=16); Ls['D'] = Dd
            g = A[A.tk == tk]; ts = g.t.values.astype('datetime64[ns]'); row = {'tk': g.tk.values, 't': g.t.values}
            for nm in LENS:
                if nm not in Ls or len(Ls[nm]) < 60: row[f'{nm}_S'] = row[f'{nm}_AGE'] = row[f'{nm}_DIST'] = np.full(len(g), np.nan); continue
                S, age, d = lookup(lens_arrays(Ls[nm]), ts); row[f'{nm}_S'], row[f'{nm}_AGE'], row[f'{nm}_DIST'] = S, age, d
            parts.append(pd.DataFrame(row)); print(f'  {tk}: {len(g)} flips, lenses done', flush=True)
        ST = pd.concat(parts, ignore_index=True)
        if not os.getenv('NAMES'): ST.to_pickle(cache)
        else: print(ST.describe().T.round(2).to_string()); sys.exit()
    A = A.merge(ST.drop_duplicates(['tk', 't']), on=['tk', 't'], how='left')
    print(f"\n736: {len(A)} LONG flips, {A.tk.nunique()} names, {A.t.min():%Y-%m-%d} -> {A.t.max():%Y-%m-%d}")
    print('  lens agreement at the flip (share bull):', ', '.join(f"{l} {np.nanmean(A[l + '_S'] == 1):.0%}" for l in LENS))
    print('  mean net by lens state at the flip (bull vs bear), all TFs:', ' | '.join(f"{l} {A[A[l + '_S'] == 1].net.mean():+.2%} vs {A[A[l + '_S'] == -1].net.mean():+.2%}" for l in LENS if l != 'RTH15'))
    SUM = []
    for tf in [x for x in ('15m', '1h', '4h') if x in os.getenv('TFS', '15m,1h,4h').split(',')]:
        T = A[A.tf == tf].sort_values('t').reset_index(drop=True)
        hw, hn = np.full(len(T), np.nan), np.zeros(len(T))
        for tk, g in T.groupby('tk'):
            ex = g.sort_values('exit'); xv, yv = ex.exit.values, ex.y.values
            for ix, e in zip(g.index, g.t.values): k = np.searchsorted(xv, e); mm = yv[max(0, k - 10):k]; hw[ix] = mm.mean() if len(mm) else np.nan; hn[ix] = len(mm)
        T['HWIN'], T['HN'] = hw, hn
        ev = T.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, np.zeros(len(T)); gw = gn = 0.0; p = 0
        for ix, (tk, e) in enumerate(zip(T.tk.values, T.t.values)):
            while p < len(ev) and ev[p][0] < e: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
            b = gw / gn if gn else 0.3; pr[ix] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20)
        T['PRATE'] = pr; AL = FEATS + STORY
        X = T[AL].astype(float).replace([np.inf, -np.inf], np.nan).clip(-50, 50); T[AL] = X.fillna(X.median()).fillna(0)
        F0 = FEATS + ['PRATE']; F1 = F0 + STORY; clog, ilog, rlog = [], [], []
        print(f'\n{tf}: {len(T)} flips; fitting BASE / STORY_LR / STORY_GBM / STORY_RUN ...', flush=True)
        T['BASE'] = online(T, 't', F0); T['STORY_LR'] = online(T, 't', F1, coef_log=clog)
        T['STORY_GBM'] = online_gbm(T, F1, imp_log=ilog); T['STORY_RUN'] = online_gbm(T, F1, runner=True, imp_log=rlog)
        V = ['BASE', 'STORY_LR', 'STORY_GBM', 'STORY_RUN']; cd = 365 if tf == '4h' else 90
        for v in V: T[v + '_c'] = day_cut(T, v, days=cd)
        S = T[T[V + [v + '_c' for v in V]].notna().all(axis=1)].copy(); S['y_'] = S.t.dt.year; st = S.t.min().normalize()
        bdays = pd.bdate_range(st, S.exit.max().normalize())
        rall, nall = book(S, 'BASE', bdays, np.random.default_rng(1)); ca = mstats(rall)
        ea = [ecagr(rall, a, b) for _, (a, b) in ERA]
        print(f"  scored from {st:%Y-%m-%d}: {len(S)} flips | ALL flips random order: trades {nall} CAGR {ca[1]:+.1%} Sharpe {ca[0]:.2f} maxDD {ca[2]:.1%} | eras " + ' '.join(f"{n} {x:+.1%}" for (n, _), x in zip(ERA, ea)))
        rnd = []
        for i in range(50):
            g = np.random.default_rng(200 + i); keep = g.random(len(S)) < .2; rnd.append(mstats(book(S[keep], 'BASE', bdays, g)[0])[0])
        rnd = np.array(rnd); mon = bdays.to_period('M'); blocks = [np.where(mon == m)[0] for m in mon.unique()]
        for v in V:
            top = S[v] >= S[v + '_c']
            cand = ' | '.join(f"{n} {S[top & S.y_.between(a, b)].net.mean():+.2%} vs {S[S.y_.between(a, b)].net.mean():+.2%}" for n, (a, b) in ERA)
            r, nt_ = book(S[top], v, bdays); cs = mstats(r); ev_ = [ecagr(r, a, b) for _, (a, b) in ERA]
            g = np.random.default_rng(7); bs = []
            for _ in range(2000):
                ix = np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))]); bs.append((mstats(r.values[ix])[0], mstats(rall.values[ix])[0]))
            bs = np.array(bs); pb = np.mean(bs[:, 0] > bs[:, 1]); ne = sum(x >= y for x, y in zip(ev_[1:], ea[1:]))
            ok = cs[0] > np.quantile(rnd, .9) and cs[0] > ca[0] and cs[2] >= ca[2] and ne >= 2 and pb >= .8
            line = (f"  {v:9s} top-20% candidates vs all: {cand}\n            book trades {nt_} | CAGR {cs[1]:+.1%} Sharpe {cs[0]:.2f} maxDD {cs[2]:.1%} | eras " + ' '.join(f"{n} {x:+.1%}" for (n, _), x in zip(ERA, ev_))
                    + f" | rand-20% 90th {np.quantile(rnd, .9):.2f} | eras >= ALL {ne}/3 | P(beats ALL) {pb:.0%} -> {'PASS' if ok and v != 'BASE' else ('fail' if v != 'BASE' else 'reference')}")
            print(line, flush=True); SUM.append(f"{tf} {v}: Sharpe {cs[0]:.2f} vs ALL {ca[0]:.2f}, DD {cs[2]:.1%} vs {ca[2]:.1%}, P {pb:.0%}, eras {ne}/3 -> {'PASS' if ok and v != 'BASE' else 'fail/ref'}")
        C = pd.DataFrame(clog); I = pd.DataFrame(ilog); R = pd.DataFrame(rlog)
        lens_lr = {l: C[[f'{l}_{k}' for k in ('S', 'AGE', 'DIST')]].abs().mean().sum() for l in LENS}
        lens_gb = {l: I[[f'{l}_{k}' for k in ('S', 'AGE', 'DIST')]].mean().sum() for l in LENS}; lens_rn = {l: R[[f'{l}_{k}' for k in ('S', 'AGE', 'DIST')]].mean().sum() for l in LENS}
        print(f"  what the learners lean on ({tf}): story share of GBM importance {I[STORY].mean().sum():.0%} (runner GBM {R[STORY].mean().sum():.0%})")
        print('   LR mean |coef| per lens: ' + ', '.join(f"{l} {v:.2f}" for l, v in sorted(lens_lr.items(), key=lambda z: -z[1])))
        print('   GBM importance per lens: ' + ', '.join(f"{l} {v:.1%}" for l, v in sorted(lens_gb.items(), key=lambda z: -z[1])))
        print('   runner GBM per lens:     ' + ', '.join(f"{l} {v:.1%}" for l, v in sorted(lens_rn.items(), key=lambda z: -z[1])))
        top5 = I.mean().sort_values(ascending=False).head(8); print('   GBM top inputs: ' + ', '.join(f"{k} {v:.1%}" for k, v in top5.items()))
        lrs = C[STORY].mean(); print('   LR story coefs (mean, + = more likely green): ' + ', '.join(f"{k} {lrs[k]:+.2f}" for k in lrs.abs().sort_values(ascending=False).head(8).index))
    print('\nSUMMARY'); print('\n'.join(SUM))
