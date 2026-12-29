"""915 (declared in IDEOLOGY before results): take / skip read at the 15m close, judged from a late entry. Run from the repo root: python3 xs/report_915_take_skip.py"""
import sys, glob, math, numpy as np, pandas as pd, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from clean877 import flag_candidates
LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; SEED = '/home/claude/wt_main/live_data/opt_feat_seed/'; ERAS = ['18-19', '20-21', '22', '23-24', '25-26']
def rth(b):
    b = b.copy(); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None); b = b.drop_duplicates('t').set_index('t').sort_index()
    m = b.index.hour * 60 + b.index.minute; return b[(m >= 570) & (m < 960)][['open', 'high', 'low', 'close', 'volume']]
def ent(r, w=40, nb=10):
    out = np.full(len(r), np.nan)
    for i in range(w, len(r)):
        x = r[i - w + 1:i + 1]; lo, hi = x.min(), x.max()
        if hi <= lo: out[i] = 0.0; continue
        c = np.bincount(np.minimum(((x - lo) / (hi - lo) * nb).astype(int), nb - 1), minlength=nb) / w; c = c[c > 0]; out[i] = -(c * np.log(c)).sum() / np.log(nb)
    return out
Phi = np.vectorize(lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2))))
def pct(x): return x.rolling(252, min_periods=60).apply(lambda w: (w <= w[-1]).mean(), raw=True)
X, P = pd.read_pickle('/home/claude/data833/r839_lc_15m.pkl'); X = X.copy(); X['R12'] = np.asarray(P['R12'], float); X['entry'] = X.t + pd.Timedelta('15min')
files = sorted(glob.glob(LSE + '*_15m_*.parquet')); bad = flag_candidates(X, files); X = X[~bad].reset_index(drop=True); print(f"flips {len(X)} ({bad.sum()} bad prints dropped)", flush=True)
for c in ('OI4', 'H', 'NEAR', 'W0', 'W1', 'W2', 'H05_1', 'NEV1', 'ROOM', 'EXIT_BY_E2'): X[c] = np.nan
day = X.t.dt.normalize()
def first(mask):
    i = np.argmax(mask); return i if mask[i] else 10 ** 9
def ladder(ep, a, hh, ll, k):
    if len(hh) == 0: return 0.0
    up = first(hh >= ep + k * a); dn = first(ll <= ep - .5 * a)
    return 1.0 if up < dn else 0.0
for f in files:
    tk = f.split('/')[-1].split('_15m')[0]; idx = np.where(X.tk.values == tk)[0]
    if not len(idx): continue
    b = rth(pd.read_parquet(f)); r = np.log(b.close).diff().values
    dp = b.close.diff(); sd = dp.rolling(96).std().shift(1); buy = pd.Series(Phi((dp / sd).fillna(0).values), index=b.index)
    oi = (((2 * buy - 1) * b.volume).rolling(4).sum() / b.volume.rolling(4).sum()).where(sd.notna()); H = ent(r)
    d = b.groupby(b.index.normalize()).agg(high=('high', 'max'), close=('close', 'last')); near = (d.close / d.high.rolling(252).max()).shift(1)
    T = b.index.values; O, Hh, Ll, Cc = b.open.values, b.high.values, b.low.values, b.close.values
    for j in idx:
        i0 = np.searchsorted(T, np.datetime64(X.t.iat[j])); ie = np.searchsorted(T, np.datetime64(X.exit.iat[j]), 'right') - 1
        if i0 >= len(T) or T[i0] != np.datetime64(X.t.iat[j]): continue
        X.at[j, 'OI4'] = oi.values[i0]; X.at[j, 'H'] = H[i0]; X.at[j, 'NEAR'] = near.reindex([day.iat[j]]).values[0]
        a = X.ATRP.iat[j] * Cc[i0]; ep0 = Cc[i0]; ie = max(ie, i0); hi1, lo1 = Hh[i0 + 1:ie + 1], Ll[i0 + 1:ie + 1]
        X.at[j, 'W0'] = ladder(ep0, a, hi1, lo1, 1.0)
        if i0 + 1 < len(T):
            ep1 = O[i0 + 1]; X.at[j, 'ROOM'] = (ep1 - ep0) / a
            X.at[j, 'W1'] = ladder(ep1, a, hi1, lo1, 1.0); X.at[j, 'H05_1'] = ladder(ep1, a, hi1, lo1, .5)
            X.at[j, 'NEV1'] = float(len(hi1) == 0 or hi1.max() < ep1 + .5 * a)
            X.at[j, 'EXIT_BY_E2'] = float(ie <= i0 + 1)
            X.at[j, 'W2'] = 0.0 if ie <= i0 + 1 else ladder(Cc[i0 + 1], a, Hh[i0 + 2:ie + 1], Ll[i0 + 2:ie + 1], 1.0)
print('labels done', flush=True); X.to_pickle('/home/claude/data912/out/lab915.pkl')
S = rth(pd.read_parquet(glob.glob(LSE + 'SPY_15m_*.parquet')[0])); dc = S.close.groupby(S.index.normalize()).last()
c945 = S[(S.index.hour == 9) & (S.index.minute == 45)].close; c945.index = c945.index.normalize(); FH = c945 / dc.shift(1).reindex(c945.index) - 1
X['FH0'] = np.where(X.entry.dt.hour * 60 + X.entry.dt.minute >= 600, FH.reindex(day).values, np.nan); X['FHK'] = X.FH0.notna().astype(float); X['FH0'] = X.FH0.fillna(0.0)
for c in ('SKWP', 'DSKWP', 'PCVP', 'CHMP'): X[c] = np.nan
for f in glob.glob(SEED + '*.csv'):
    tk = f.split('/')[-1][:-4]; g = np.where(X.tk.values == tk)[0]
    if not len(g): continue
    q = pd.read_csv(f, parse_dates=['date']).set_index('date').sort_index(); o = pd.DataFrame({'SKWP': pct(q['skew']), 'DSKWP': pct(q['skew'].diff(5)), 'PCVP': pct(q.pc_vol.clip(upper=20)), 'CHMP': pct(q.charm)}).shift(1)
    i = o.index.searchsorted(day.values[g], side='right') - 1
    for c in o.columns: X.loc[g, c] = np.where(i >= 0, o[c].values[np.clip(i, 0, None)], np.nan)
X['SKK'] = X.SKWP.notna().astype(float)
for c in ('SKWP', 'DSKWP', 'PCVP', 'CHMP'): X[c] = X[c].fillna(.5)
X['RA'] = X.R12 / X.ATRP; X['lFVOL'] = np.log1p(X.FVOL); y = X.t.dt.year; X['era'] = np.select([y <= 2019, y <= 2021, y == 2022, y <= 2024], ERAS[:4], ERAS[4])
X['per'] = np.where(y <= 2021, '2019-21', '2022+'); X.loc[y == 2018, 'per'] = '2018'; X['m'] = X.t.dt.to_period('M')
FE = ['R12', 'RA', 'OI4', 'H', 'ATRP', 'lFVOL', 'NEAR', 'FH0', 'FHK', 'SKWP', 'DSKWP', 'PCVP', 'CHMP', 'SKK', 'HOUR']
X['TAKE'] = np.nan; months = sorted(X.m.unique()); cuts = {}
for mm in months:
    W = X[(X.m >= mm - 12) & (X.m < mm) & (X.exit < mm.to_timestamp())].dropna(subset=['W1']); Q = X.m == mm
    if len(W) >= 1000:
        med = W[FE].median().fillna(0.0); mdl = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(W[FE].fillna(med), W.W1)
        X.loc[Q, 'TAKE'] = mdl.predict_proba(X.loc[Q, FE].fillna(med))[:, 1]
    Wc = X[(X.m >= mm - 12) & (X.m < mm)]
    if len(Wc) >= 500: cuts[mm] = (Wc.R12.quantile(.8), Wc.OI4.quantile(2 / 3), Wc.NEAR.quantile(2 / 3), Wc.loc[Wc.FHK == 1, 'FH0'].quantile(2 / 3))
cu = pd.DataFrame.from_dict(cuts, orient='index', columns=['cR', 'cO', 'cN', 'cF']); J = cu.reindex(X.m).values
X['CHECK'] = np.where(np.isnan(J[:, 0]), np.nan, (X.R12.values >= J[:, 0]).astype(int) + (X.OI4.values >= J[:, 1]) + (X.H.values < .8) + (X.NEAR.values >= J[:, 2]) + ((X.FHK.values == 1) & (X.FH0.values >= J[:, 3])))
X.to_pickle('/home/claude/data912/out/flips915.pkl')
Z = X.dropna(subset=['W1', 'TAKE', 'R12']); print(f"\nscored flips {len(Z)} from {Z.t.min():%Y-%m}; base WORKS (+1 ATR before -0.5) E0 {Z.W0.mean():.1%} E1 {Z.W1.mean():.1%} E2 {Z.W2.mean():.1%}; +0.5 rung E1 {Z.H05_1.mean():.1%}; NEVER E1 {Z.NEV1.mean():.1%}; exited before E2 {Z.EXIT_BY_E2.mean():.1%}")
print(f"room used by E1 (next-bar open minus flip close, daily ATRs): median {Z.ROOM.median():+.3f}, mean {Z.ROOM.mean():+.3f}")
print('\nAUC for WORKS (E1)')
for per, g in Z.groupby('per'):
    print(f"  {per:7s} n {len(g):5d} base {g.W1.mean():.1%} | TAKE {roc_auc_score(g.W1, g.TAKE):.3f} | R12 {roc_auc_score(g.W1, g.R12):.3f} | R12/ATR {roc_auc_score(g.W1, g.RA):.3f} | CHECK {roc_auc_score(g.W1, g.CHECK.fillna(0)):.3f} | OI4 {roc_auc_score(g.W1, g.OI4.fillna(0)):.3f}")
def fifths(col, g):
    q = pd.qcut(g[col].rank(method='first'), 5, labels=False); return g.groupby(q)
print('\nby fifth (low -> high): WORKS E1 | +0.5 rung | NEVER | pnl to the vector exit')
for col in ('TAKE', 'R12'):
    for per, g in Z[Z.per != '2018'].groupby('per'):
        print(f"  {col:5s} {per}: " + ' | '.join(f"{x.W1.mean():.0%} {x.H05_1.mean():.0%} {x.NEV1.mean():.0%} {x.pnl.mean():+.2%}" for _, x in fifths(col, g)))
print('  CHECK count: ' + ' | '.join(f"{int(k)}: n {len(x)} WORKS {x.W1.mean():.0%} NEVER {x.NEV1.mean():.0%} pnl {x.pnl.mean():+.2%}" for k, x in Z.dropna(subset=['CHECK']).groupby('CHECK')))
Z['TOP'] = Z.groupby('m').TAKE.rank(pct=True) >= .8
print('\nTAKE top fifth (within month) vs base, WORKS E1 by era:')
ok = 0
for e in ERAS:
    g = Z[Z.era == e]
    if not len(g): continue
    d = g[g.TOP].W1.mean() - g.W1.mean(); ok += d >= .05; print(f"  {e}: top {g[g.TOP].W1.mean():.1%} vs base {g.W1.mean():.1%} ({d:+.1%}) | NEVER {g[g.TOP].NEV1.mean():.0%} vs {g.NEV1.mean():.0%} | pnl {g[g.TOP].pnl.mean():+.2%} vs {g.pnl.mean():+.2%} | n {int(g.TOP.sum())}")
T5 = Z[Z.TOP]; print(f"TAKE top fifth WORKS by entry: E0 {T5.W0.mean():.1%} E1 {T5.W1.mean():.1%} E2 {T5.W2.mean():.1%} (base {Z.W0.mean():.1%} / {Z.W1.mean():.1%} / {Z.W2.mean():.1%}); room used {T5.ROOM.median():+.3f} ATR")
a1 = {p: roc_auc_score(g.W1, g.TAKE) for p, g in Z.groupby('per')}; a2 = {p: roc_auc_score(g.W1, g.R12) for p, g in Z.groupby('per')}
ps = ('2019-21', '2022+'); print(f"\nVERDICT: AUC >= .55 both {all(a1[p] >= .55 for p in ps)}, above R12 both {all(a1[p] > a2[p] for p in ps)}, top fifth +5 pts in {ok}/5 eras -> {'PASS' if all(a1[p] >= .55 and a1[p] > a2[p] for p in ps) and ok >= 4 else 'FAIL'}")
