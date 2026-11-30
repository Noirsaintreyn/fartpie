"""Nov 30 2026 (Rey: 'the vector is essentially a floor/ceiling; the flip IS the breakout - analyze that'). PRE-REGISTERED before running.
A bull flip = close above the bear regime's ceiling (the vector 'level') for the confirm bars. Rate the QUALITY OF THAT BREAK from the vector's own geometry at the flip bar (known at its close; entry next open):
 G1 ceil_age  bars since the ceiling last ratcheted (how long this ceiling stood)          G2 bear_len  bars since the bear regime began
 G3 n_ratch   number of ratchets down in the bear regime                                    G4 ceil_drop (ceiling at bear start - ceiling at break)/ATR = steepness of the downtrend broken
 G5 touches   bars in the bear regime whose high came within 0.5 ATR of the ceiling (tests of the ceiling)
 G6 break_sz  (close - ceiling)/ATR at the flip bar                                          G7 rvol  flip-bar volume / 20d median      G8 close_loc (close-low)/range      G9 body (close-open)/range
 G10 compress mean range of the last 10 bars before the flip / ATR (low = tight base)        G11 room (close - new floor)/ATR           G12 off_low (close - bear-regime low)/ATR    G13 atr_ratio ATR / ATR 50 bars ago
Declared direction (higher = better flip): G1 G2 G3 G4 G5 G6 G7 G8 G9 G11 up; G10 down (tight base); G12 G13 two-sided descriptive. 10 directional tests per book.
Books (daily vector, enter next open, exit next open after the first close with the vector no longer bull = signal exit, no time holds): S = sub-$5 (close<5, 20d median $vol>=$500k, 1,656-name wide_daily_ohlcv), cost 40bp; L = the 54 large caps (data/yahoo/daily_v), cost 4bp.
Split: train 2019-21 | test 2018 + 2022-26, reported by era 2018 | 2022-23 | 2024-26. Statistic: top-third minus bottom-third (cuts frozen on train) of the 5/95-winsorized net return, date-clustered t; also median, share reaching +50% (S, path peak before exit), share <= -20%. Bonferroni .005 (|t|>=2.8), admit only if same sign in train and in 2022-23 and 2024-26.
Models (descriptive): LR and GBM on GEO vs on ATR% alone vs GEO + ATR%; shuffled-label control."""
import sys, os, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm, lightgbm as lgb
from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score; from scipy.stats import spearmanr
sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
GEO = ['ceil_age', 'bear_len', 'n_ratch', 'ceil_drop', 'touches', 'break_sz', 'rvol', 'close_loc', 'body', 'compress', 'room', 'off_low', 'atr_ratio']
DIR = {'ceil_age': 1, 'bear_len': 1, 'n_ratch': 1, 'ceil_drop': 1, 'touches': 1, 'break_sz': 1, 'rvol': 1, 'close_loc': 1, 'body': 1, 'compress': -1, 'room': 1}
def book(bars_iter, cost, small):
    rows = []
    for tk, q in bars_iter:
        q = q[['open', 'high', 'low', 'close', 'volume']].dropna(); q = q[q.volume > 0]
        if len(q) < 200: continue
        reg, lev, atr, _ = run_state_machine(q.assign(datetime=q.index)); n = len(q); o, h, l, c, v = (q[x].values.astype(float) for x in ('open', 'high', 'low', 'close', 'volume'))
        v20 = pd.Series(v).rolling(20).median().values; dv20 = pd.Series(c * v).rolling(20).median().values; sv = np.flatnonzero(reg != 1); chg = np.flatnonzero((reg[1:] == 1) & (reg[:-1] != 1)) + 1
        for i in chg:
            if i < 120 or i + 2 >= n or np.isnan(atr[i]) or atr[i] <= 0: continue
            if small and not (c[i] < 5 and dv20[i] >= 5e5): continue
            b0 = i - 1
            while b0 > 0 and reg[b0 - 1] == -1: b0 -= 1
            if reg[i - 1] != -1: continue                                      # only flips out of a bear regime with a ceiling
            seg = np.arange(b0, i); L = lev[seg]; ch = np.flatnonzero(np.diff(L) != 0)
            last = seg[ch[-1] + 1] if len(ch) else b0; a = atr[i]; ceil = lev[i - 1]; rg = h[i] - l[i]
            j = np.searchsorted(sv, i + 1);
            if j >= len(sv) or sv[j] + 1 >= n: continue
            ex = sv[j] + 1; e0 = o[i + 1]; pk = h[i + 1:sv[j] + 1].max() / e0 - 1 if sv[j] + 1 > i + 1 else np.nan
            rows.append(dict(tk=tk, d=q.index[i], ret=o[ex] / e0 - 1 - cost, peak=pk, ceil_age=i - last, bear_len=i - b0, n_ratch=len(ch), ceil_drop=(L[0] - ceil) / a, touches=int((h[seg] >= lev[seg] - .5 * atr[seg]).sum()),
                             break_sz=(c[i] - ceil) / a, rvol=v[i] / v20[i] if v20[i] > 0 else np.nan, close_loc=(c[i] - l[i]) / rg if rg > 0 else np.nan, body=(c[i] - o[i]) / rg if rg > 0 else np.nan,
                             compress=np.mean(h[i - 10:i] - l[i - 10:i]) / a, room=(c[i] - lev[i]) / a, off_low=(c[i] - l[seg].min()) / a, atr_ratio=a / atr[i - 50] if atr[i - 50] > 0 else np.nan, ATRP=a / c[i]))
    D = pd.DataFrame(rows); yr = D.d.dt.year; D['era'] = np.select([yr <= 2018, yr <= 2021, yr <= 2023], ['2018', '2019-21', '2022-23'], '2024-26'); D['train'] = D.era == '2019-21'; D['out'] = D.ret.clip(D.ret.quantile(.05), D.ret.quantile(.95)); D['r50'] = (D.peak >= .5).astype(float); D['lose'] = (D.ret <= -.2).astype(float); return D
def tdiff(D, f, cuts, direction):
    g = np.where(D[f] >= cuts[1], 1, np.where(D[f] <= cuts[0], -1, 0)) * direction; t = D.assign(g=g); t = t[t.g != 0]
    if (t.g == 1).sum() < 25 or (t.g == -1).sum() < 25: return None
    r = sm.OLS(t.out, sm.add_constant((t.g == 1).astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(t.d)[0]}); a, b = t[t.g == 1], t[t.g == -1]
    return int((t.g == 1).sum()), r.params.iloc[1], r.tvalues.iloc[1], a.ret.median() - b.ret.median(), a.r50.mean() - b.r50.mean(), a.lose.mean() - b.lose.mean()
def report(name, D, scale):
    print(f'\n===== {name}: {len(D)} flips from a bear regime; by era {D.era.value_counts().sort_index().to_dict()}; test mean win ret {D[~D.train].out.mean() * 100:+.2f}%')
    for f in GEO:
        cuts = D[D.train][f].quantile([1 / 3, 2 / 3]).values; d_ = DIR.get(f, 1); s = f'  {f:<10}{"(down)" if d_ < 0 else "      "}'
        for per, sel in (('train 2019-21', D.era == '2019-21'), ('test', D.era != '2019-21'), ('2018', D.era == '2018'), ('2022-23', D.era == '2022-23'), ('2024-26', D.era == '2024-26')):
            r = tdiff(D[sel], f, cuts, d_)
            s += f'| {per}: ' + ('n/a                  ' if r is None else f'd {r[1] * 100:+5.2f}pp t{r[2]:+4.1f} med {r[3] * 100:+4.1f} r50 {r[4] * 100:+4.1f} lose {r[5] * 100:+4.1f} ')
        print(s)
    # models
    tr = D.train.values; te = ~tr; y = (D.out >= D.out[tr].quantile(2 / 3)).values.astype(float); A = D[GEO].replace([np.inf, -np.inf], np.nan); A = A.fillna(A[tr].median()); Z = ((A - A[tr].mean()) / A[tr].std().replace(0, 1)).clip(-5, 5).values
    V = ((D[['ATRP']] - D.ATRP[tr].mean()) / D.ATRP[tr].std()).values; ZV = np.c_[Z, V]; print('  models (label = top third of train net return; scores evaluated on test): AUC | IC | top-bot winsorized pp (cuts from train scores) t')
    for nm, M in (('GEO', Z), ('ATR% only', V), ('GEO+ATR%', ZV)):
        for mn in ('LR', 'GBM'):
            mdl = LogisticRegression(C=.1, max_iter=2000) if mn == 'LR' else lgb.LGBMClassifier(num_leaves=7, n_estimators=200, learning_rate=.03, min_child_samples=40, subsample=.8, subsample_freq=1, colsample_bytree=.8, verbose=-1, random_state=1)
            mdl.fit(M[tr], y[tr]); sc = mdl.decision_function(M) if mn == 'LR' else mdl.predict_proba(M)[:, 1]; cuts = np.quantile(sc[tr], [1 / 3, 2 / 3]); line = f'   {mn:<3} {nm:<10}'
            for per, sel in (('test', te), ('2018', (D.era == '2018').values), ('2022-23', (D.era == '2022-23').values), ('2024-26', (D.era == '2024-26').values)):
                d = D[sel]; s_ = sc[sel]
                if len(d) < 60: continue
                ic = spearmanr(s_, d.out).statistic; au = roc_auc_score(y[sel], s_) if len(np.unique(y[sel])) > 1 else np.nan; t = d.assign(g=np.where(s_ >= cuts[1], 1, np.where(s_ <= cuts[0], -1, 0))); t = t[t.g != 0]
                r = sm.OLS(t.out, sm.add_constant((t.g == 1).astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(t.d)[0]}); line += f'| {per}: AUC {au:.3f} IC {ic:+.3f} d {r.params.iloc[1] * 100:+5.2f}pp t{r.tvalues.iloc[1]:+4.1f} '
            print(line)
    for sd in range(2):
        ys = np.random.default_rng(sd).permutation(y[tr]); mdl = lgb.LGBMClassifier(num_leaves=7, n_estimators=200, learning_rate=.03, min_child_samples=40, subsample=.8, subsample_freq=1, colsample_bytree=.8, verbose=-1, random_state=1).fit(ZV[tr], ys)
        sc = mdl.predict_proba(ZV)[:, 1]; cuts = np.quantile(sc[tr], [1 / 3, 2 / 3]); d = D[te]; s_ = sc[te]; t = d.assign(g=np.where(s_ >= cuts[1], 1, np.where(s_ <= cuts[0], -1, 0))); t = t[t.g != 0]
        r = sm.OLS(t.out, sm.add_constant((t.g == 1).astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(t.d)[0]}); print(f'   GBM GEO+ATR% SHUFFLED{sd}: AUC {roc_auc_score(y[te], s_):.3f} IC {spearmanr(s_, d.out).statistic:+.3f} d {r.params.iloc[1] * 100:+5.2f}pp t{r.tvalues.iloc[1]:+4.1f}')
    imp = pd.Series(lgb.LGBMClassifier(num_leaves=7, n_estimators=200, learning_rate=.03, min_child_samples=40, subsample=.8, subsample_freq=1, colsample_bytree=.8, verbose=-1, random_state=1).fit(ZV[tr], y[tr]).booster_.feature_importance('gain'), index=GEO + ['ATRP']).sort_values(ascending=False)
    print('  GBM GEO+ATR% gain:', ', '.join(f'{k} {v / imp.sum():.0%}' for k, v in imp.head(6).items()))
if __name__ == '__main__':
    W = pickle.load(open(S + 'ext/wide_daily_ohlcv.pkl', 'rb')); DS = book(W.items(), 0.004, True); DS.to_pickle(S + 'geo_small.pkl'); report('S sub-$5 daily vector flips', DS, 1)
    def large():
        for f in sorted(os.listdir('data/yahoo/daily_v')):
            q = pd.read_parquet('data/yahoo/daily_v/' + f); q.columns = [c.lower() for c in q.columns]; q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) is not None else pd.to_datetime(q.index); yield f[:-8], q.sort_index()
    DL = book(large(), 0.0004, False); DL.to_pickle(S + 'geo_large.pkl'); report('L large-cap (69 daily_v names) daily vector flips', DL, 1)
