"""834: run the live expected-move module (wt_main/expmove.py) on research data, out of sample (IDEOLOGY 834). Also writes the live seed ledger."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
from scipy.stats import spearmanr
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
D6 = pd.read_pickle(S + 'daily660.pkl'); D7 = pd.read_pickle('/home/claude/data772/daily.pkl'); FR = pd.read_pickle('/home/claude/data808/fresh809.pkl')
def dnorm(z):
    z = z.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']].dropna(); z.index = pd.to_datetime(z.index)
    if getattr(z.index, 'tz', None) is not None: z.index = z.index.tz_localize(None)
    return z.sort_index()
rows = []
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    if tk not in D6: continue
    x = pd.read_parquet(f); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = x.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b = b[b.volume > 0]
    DF = EM.daily_feats(dnorm(D6[tk]))
    for tf in ('15m', '1h'):
        r = EM.flips(EM.resample(b, tf, 'pre'), DF)
        if len(r): rows.append(r.assign(book='lc', tf=tf, tk=tk))
H = pickle.load(open('/home/claude/data833/h1.pkl', 'rb')); ALL = {**D7, **FR}
for tk, b in H.items():
    if b is None or len(b) < 200 or tk not in ALL: continue
    b = b.copy(); b.index = pd.to_datetime(b.index); b.index = b.index.tz_localize(None) if b.index.tz is not None else b.index
    DF = EM.daily_feats(dnorm(ALL[tk]))
    for tf in ('1h', '4h'):
        r = EM.flips(EM.resample(b, tf), DF, 5.0, 5e5)
        if len(r): rows.append(r.assign(book='sc', tf=tf, tk=tk))
A = pd.concat(rows, ignore_index=True); A.to_pickle('/home/claude/data833/flips834.pkl')  # LC on premarket+RTH bars (live SESSION 'pre')
def oos(L, months=12, minn=150):
    P = pd.Series(np.nan, index=L.index); mon = L.t.dt.to_period('M'); X = EM._X(L); ok = X.notna().all(axis=1)
    for m in sorted(mon.unique()):
        mdl = EM.fit(L, m.to_timestamp(), months, minn); te = (mon == m) & ok
        if not mdl or not te.any(): continue
        Az = np.c_[np.ones(te.sum()), (X[te].values - np.array(mdl['mu'])) / np.array(mdl['sd'])]; P[te] = Az @ np.array(mdl['beta'])
    return P
for (book, tf), L in A.groupby(['book', 'tf']):
    L = L.reset_index(drop=True); L['P'] = oos(L); Z = L.dropna(subset=['P']).copy()
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['q'] = Z.groupby('era').P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1); Z['big'] = Z.groupby('era').run.transform(lambda s: s >= s.quantile(.9))
    top, bot = Z[Z.q == 5], Z[Z.q == 1]; rho = spearmanr(Z.P, Z.run)[0]
    eras = ' '.join(f"{e} {spearmanr(g.P, g.run)[0]:+.2f}" for e, g in Z.groupby('era') if len(g) >= 30)
    extra = f" | +2% {(top.run >= .02).mean():.0%} vs {(bot.run >= .02).mean():.0%}" if book == 'lc' else f" | +30% {(top.run >= .3).mean():.0%} vs {(bot.run >= .3).mean():.0%} | +100% {(top.run >= 1).mean():.0%} vs {(bot.run >= 1).mean():.0%}"
    print(f"{book} {tf}: flips {len(L):,}, scored {len(Z):,} ({Z.t.min():%Y-%m} ->) | rho {rho:+.2f} [{eras}] | catch {Z[Z.big].q.eq(5).mean():.0%} | median run top {top.run.median():.1%} vs bottom {bot.run.median():.1%}{extra}")
seed = A[A.exit >= pd.Timestamp('2025-09-01')].drop(columns=[c for c in A.columns if c not in ['book', 'tf', 'tk', 't', 'exit', 'px', 'run'] + EM.FEAT])
seed.to_parquet('/home/claude/wt_main/live_data/expmove_seed.parquet', index=False); print('seed rows', len(seed), seed.groupby(['book', 'tf']).size().to_dict(), 'last exit', seed.exit.max())
