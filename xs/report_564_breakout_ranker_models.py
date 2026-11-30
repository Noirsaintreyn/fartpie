"""Nov 30 2026 (Rey: feed an advanced model - CNN / BiLSTM / whatever - the breakout trading strategies so it can rate flips). PRE-REGISTERED before running.
Prior: reports 398/399 (CNN-BiLSTM on raw price windows, intraday flips) found IC ~0 out of time (AUC .47-.52). New here: the inputs are BREAKOUT STRATEGY SIGNALS (xs/brk_feats.py: Donchian 20/50/250 breakout + volume confirmation, days since breakout, channel position, 52w-high proximity, Bollinger squeeze release, NR7/inside-day breakout, Keltner breakout, gap-and-go, base/drawdown) read at the prior session, and the question is whether they let a model RATE flips.
Books: S = sub-$5 daily flips (flip_history.csv, 1,504; label r50 = PEAK >= +50%; secondary outcome 5/95-winsorized r at the vector exit); L = large-cap flips (b302, 12,360; label = ret in the top third of the train distribution; secondary outcome ret).
Split: train 2019-21 only (last 15% by time = early-stop validation), test 2022+ (flip data starts 2019, so no 2018), by era 2022-23 | 2024-26. Nothing tuned on test.
Models (fixed): LR (standardised, C=0.1) | GBM (LightGBM 7 leaves, 200 trees, lr .03, min leaf 40, subsample/colsample .8) | CNN-BiLSTM (60 daily bars x 9 channels incl. breakout channels + the scalars, 3 seeds averaged). Feature sets: BASE (the existing entry-time features), BRK (breakout signals only), BASE+BRK.
Controls: shuffled-label LR/GBM (3 seeds). Metrics on test: Spearman IC(score, outcome), AUC on the label, top-third minus bottom-third mean outcome (cuts from the TRAIN score distribution, date-clustered t).
Trials: 3 models x 2 books x (BRK, BASE+BRK) = 12 primary (+ BASE baselines); Bonferroni alpha .004. Admit only: top-minus-bottom > 0 with t >= 2.9 in test, IC > 0, same sign in 2022-23 and 2024-26, AUC > its shuffled control by > .02, and BASE+BRK beats BASE alone (otherwise breakout signals add nothing to what we already have)."""
import sys, os, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm, lightgbm as lgb, torch, torch.nn as nn
from scipy.stats import spearmanr; from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.metrics import roc_auc_score
sys.path.insert(0, 'xs'); from brk_feats import feats, BRK
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'; torch.set_num_threads(2); WL = 60
def seq_channels(q, F):
    c = q.close.values.astype(float); atr = pd.Series(np.maximum.reduce([q.high.values - q.low.values, abs(q.high.values - np.r_[c[0], c[:-1]]), abs(q.low.values - np.r_[c[0], c[:-1]])])).rolling(14).mean().values
    v = np.log(q.volume.values / pd.Series(q.volume.values).rolling(20).median().values)
    return c, atr, v, np.c_[F.brk20.values, F.brk50.values, F.pos20.values, F.pos50.values, F.near_hi250.values]
def window(q, F, j):
    c, atr, v, br = seq_channels(q, F)
    if j < WL + 20 or not np.isfinite(atr[j]) or atr[j] <= 0: return None
    s = slice(j - WL + 1, j + 1); ref = c[j]; X = np.c_[(q.open.values[s] - ref) / atr[j], (q.high.values[s] - ref) / atr[j], (q.low.values[s] - ref) / atr[j], (c[s] - ref) / atr[j], np.nan_to_num(v[s], nan=0, posinf=0, neginf=0).clip(-3, 3), br[s]]
    return np.nan_to_num(X, nan=0).astype('float32')
def load_small():
    W = pickle.load(open(S + 'ext/wide_daily_ohlcv.pkl', 'rb')); Fh = pd.read_csv('flip_history.csv', parse_dates=['d']); rows = []; X = []; cache = {}
    for _, r in Fh.iterrows():
        q = W.get(r.tk)
        if q is None: continue
        if r.tk not in cache: qq = q[['open', 'high', 'low', 'close', 'volume']].dropna(); qq = qq[qq.volume > 0]; cache[r.tk] = (qq, feats(qq))
        qq, F = cache[r.tk]; j = qq.index.searchsorted(r.d) - 1; w = window(qq, F, j) if j >= 0 else None
        if w is None: continue
        rows.append(dict(d=r.d, tk=r.tk, y_raw=r.r, r50=float(r.PEAK >= .5), ATRP=r.ATRP, OVH=r.OVH, BRD=r.BRD, **{k: F[k].iat[j] for k in BRK})); X.append(w)
    D = pd.DataFrame(rows); D['out'] = D.y_raw.clip(D.y_raw.quantile(.05), D.y_raw.quantile(.95)); D['lab'] = D.r50; return D, np.stack(X), ['ATRP', 'OVH', 'BRD']
def load_large():
    B = pd.read_parquet(S + 'b302.parquet'); B['entry'] = pd.to_datetime(B.entry); B['d'] = B.entry.dt.normalize(); rows = []; X = []; cache = {}
    base = ['room', 'bearlen', 's1', 'rvol', 'rngatr', 'hi52', 'flipm', 'ratio', 'trend', 'mom', 'h52b', 'ldv', 'mom20', 'beta', 'vol20', 'vr', 'ac1', 'rs20']
    for _, r in B.iterrows():
        p = f'data/yahoo/daily_v/{r.tk}.parquet'
        if not os.path.exists(p): continue
        if r.tk not in cache: q = pd.read_parquet(p); q.columns = [c.lower() for c in q.columns]; q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) is not None else pd.to_datetime(q.index); q = q.sort_index(); cache[r.tk] = (q, feats(q))
        qq, F = cache[r.tk]; j = qq.index.searchsorted(r.d) - 1; w = window(qq, F, j) if j >= 0 else None
        if w is None: continue
        rows.append(dict(d=r.d, tk=r.tk, out=r.ret, **{k: r[k] for k in base}, **{k: F[k].iat[j] for k in BRK})); X.append(w)
    D = pd.DataFrame(rows); return D, np.stack(X), base
class Net(nn.Module):
    def __init__(s, ch, ns):
        super().__init__(); s.c = nn.Sequential(nn.Conv1d(ch, 16, 5, padding=2), nn.ReLU(), nn.Conv1d(16, 16, 5, padding=2), nn.ReLU()); s.l = nn.LSTM(16, 16, batch_first=True, bidirectional=True)
        s.sc = nn.Sequential(nn.Linear(ns, 16), nn.ReLU()); s.h = nn.Sequential(nn.Linear(64 + 16, 32), nn.ReLU(), nn.Dropout(.3), nn.Linear(32, 1))
    def forward(s, x, z):
        h = s.c(x.transpose(1, 2)).transpose(1, 2); o, _ = s.l(h); return s.h(torch.cat([o.mean(1), o[:, -1], s.sc(z)], 1)).squeeze(1)
def fit_seq(Xtr, Ztr, ytr, Xv, Zv, yv, seed):
    torch.manual_seed(seed); np.random.seed(seed); m = Net(Xtr.shape[2], Ztr.shape[1]); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); lf = nn.BCEWithLogitsLoss(); best = (9, None); bad = 0
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    for ep in range(40):
        m.train(); idx = np.random.permutation(len(Xtr))
        for k in range(0, len(idx), 64): b = idx[k:k + 64]; opt.zero_grad(); lf(m(T(Xtr[b]), T(Ztr[b])), T(ytr[b])).backward(); opt.step()
        m.eval()
        with torch.no_grad(): vl = lf(m(T(Xv), T(Zv)), T(yv)).item()
        if vl < best[0] - 1e-4: best = (vl, {k: v.clone() for k, v in m.state_dict().items()}); bad = 0
        else:
            bad += 1
            if bad >= 6: break
    m.load_state_dict(best[1]); m.eval(); return m
def clus(D, score, cuts, y):
    t = D.assign(g=np.where(score >= cuts[1], 1, np.where(score <= cuts[0], -1, 0))); t = t[t.g != 0]
    if (t.g == 1).sum() < 20 or (t.g == -1).sum() < 20: return np.nan, np.nan, 0
    X = sm.add_constant((t.g == 1).astype(float)); f = sm.OLS(t[y], X).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(t.d)[0]}); return f.params.iloc[1], f.tvalues.iloc[1], len(t)
def evaluate(name, D, score_tr, score_te, y_out, y_lab, tr, te):
    cuts = np.quantile(score_tr, [1 / 3, 2 / 3]); res = {}
    for per, sel in (('test 2022+', np.ones(len(D[te]), bool)), ('2022-23', (D[te].d.dt.year <= 2023).values), ('2024-26', (D[te].d.dt.year >= 2024).values)):
        d = D[te][sel]; s = score_te[sel]
        if len(d) < 60: continue
        ic = spearmanr(s, d[y_out]).statistic; auc = roc_auc_score(d[y_lab], s) if d[y_lab].nunique() > 1 else np.nan; df_, t_, n_ = clus(d, s, cuts, y_out); res[per] = (ic, auc, df_, t_)
    return res
def prep(D, cols, tr):
    A = D[cols].astype(float).replace([np.inf, -np.inf], np.nan); med = A[tr].median(); A = A.fillna(med); mu, sd = A[tr].mean(), A[tr].std().replace(0, 1); return ((A - mu) / sd).clip(-5, 5).values
def run_book(book, D, X, base):
    D = D.reset_index(drop=True); tr = (D.d < '2022-01-01').values; te = ~tr; ytop = D.out >= D.out[tr].quantile(2 / 3)
    D['lab'] = D['lab'] if 'lab' in D else ytop.astype(float); y = D.lab.values; fsets = {'BASE': base, 'BRK': BRK, 'BASE+BRK': base + BRK}
    print(f'\n######## {book}: n={len(D)} train {tr.sum()} test {te.sum()}; label base rate train {y[tr].mean():.3f} test {y[te].mean():.3f}; outcome test mean {D.out[te].mean():+.4f}')
    tri = np.flatnonzero(tr); cut = int(len(tri) * .85); fit_i, val_i = tri[:cut], tri[cut:]; out = {}
    def show(nm, sc_all, sc_ctrl=None):
        r = evaluate(nm, D, sc_all[tr], sc_all[te], 'out', 'lab', tr, te); s = f'  {nm:<22}'
        for per, v in r.items(): s += f'| {per}: IC {v[0]:+.3f} AUC {v[1]:.3f} top-bot {v[2] * 100 if book[0] == "L" else v[2]:+.3f}{"pp" if book[0] == "L" else ""} t{v[3]:+.1f} '
        print(s)
    for fn, cols in fsets.items():
        Z = prep(D, cols, tr)
        lr = LogisticRegression(C=.1, max_iter=2000).fit(Z[tr], y[tr]); show(f'LR  {fn}', lr.decision_function(Z))
        g = lgb.LGBMClassifier(num_leaves=7, n_estimators=200, learning_rate=.03, min_child_samples=40, subsample=.8, subsample_freq=1, colsample_bytree=.8, verbose=-1, random_state=1).fit(Z[tr], y[tr]); show(f'GBM {fn}', g.predict_proba(Z)[:, 1])
        if fn == 'BRK':
            for sd in range(3):
                ys = np.random.default_rng(sd).permutation(y[tr]); g2 = lgb.LGBMClassifier(num_leaves=7, n_estimators=200, learning_rate=.03, min_child_samples=40, subsample=.8, subsample_freq=1, colsample_bytree=.8, verbose=-1, random_state=1).fit(Z[tr], ys); show(f'GBM {fn} SHUFFLED{sd}', g2.predict_proba(Z)[:, 1])
                l2 = LogisticRegression(C=.1, max_iter=2000).fit(Z[tr], ys); show(f'LR  {fn} SHUFFLED{sd}', l2.decision_function(Z))
    Z = prep(D, BRK, tr); sc = []
    for sd in range(3):
        m = fit_seq(X[fit_i], Z[fit_i], y[fit_i], X[val_i], Z[val_i], y[val_i], sd)
        with torch.no_grad(): sc.append(m(torch.tensor(X), torch.tensor(Z, dtype=torch.float32)).numpy())
    show('CNN-BiLSTM (3 seeds)', np.mean(sc, 0))
    for sd in range(2):
        ys = np.random.default_rng(10 + sd).permutation(y[fit_i]); m = fit_seq(X[fit_i], Z[fit_i], ys, X[val_i], Z[val_i], y[val_i][np.random.default_rng(20 + sd).permutation(len(val_i))], 100 + sd)
        with torch.no_grad(): show(f'CNN-BiLSTM SHUFFLED{sd}', m(torch.tensor(X), torch.tensor(Z, dtype=torch.float32)).numpy())
if __name__ == '__main__':
    D, X, base = load_small(); print('small flips with a 60-bar window:', len(D)); run_book('S sub-$5 daily flips (label r50, outcome winsorized r)', D, X, base)
    D, X, base = load_large(); print('large flips with a 60-bar window:', len(D)); run_book('L large-cap flips (label top third ret, outcome ret)', D, X, base)
