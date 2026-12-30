"""921 (declared in IDEOLOGY before results): probability model for daily vector rejections. Run from the repo root after 920."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}; BASE, K = 0.21, 20
def rth(b):
    b = b.copy(); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None); b = b.drop_duplicates('t').set_index('t').sort_index()
    m = b.index.hour * 60 + b.index.minute; return b[(m >= 570) & (m < 960)][['open', 'high', 'low', 'close', 'volume']]
E = pd.read_pickle('/home/claude/data918/out/events920.pkl'); D = E[E.tf == 'D'].copy(); D['exit'] = pd.NaT
for tk in D.tk.unique():
    f = glob.glob(f'{LSE}{tk}_15m_*.parquet')[0]; b = rth(pd.read_parquet(f)); X = b.groupby(b.index.normalize()).agg(AGG); rg, _, _, _ = run_state_machine(X)
    bear = X.index[1:][(rg[1:] == -1) & (rg[:-1] == 1)]
    for ix in D.index[D.tk == tk]:
        nx = bear[bear > D.at[ix, 't']]; D.at[ix, 'exit'] = nx[0] if len(nx) else pd.NaT
def own(row, hist):
    h = hist[(hist.tk == row.tk) & (hist.exit < row.t)]; return (h.win.sum() + BASE * K) / (len(h) + K)
D['OWNWR'] = [own(r, D) for r in D.itertuples()]; D['OWNN'] = [((D.tk == r.tk) & (D.exit < r.t)).sum() for r in D.itertuples()]
D['QBEAR'] = 1 - D.QQQB; D['SECBEAR'] = 1 - D.SECBULL; D['EXTc'] = D.EXT.clip(0, 15); D['lPB'] = np.log1p(D.PBARS); D['lRV'] = np.log(D.RVOL.clip(.2, 5))
PRE = ['PIVOT', 'EXTc', 'lPB', 'SMA50AT', 'QBEAR', 'BREADTH', 'SECBEAR', 'OWNWR']; POST = PRE + ['CLV', 'lRV', 'OF']
y = D.t.dt.year; tr = D[y.isin([2019, 2020, 2021])].dropna(subset=POST); te = D[~y.isin([2019, 2020, 2021])].dropna(subset=POST)
print(f"daily rejections {len(D)}; train {len(tr)} (base {tr.win.mean():.1%}), test {len(te)} (base {te.win.mean():.1%})")
OUT = {}
for nm, F in (('PRE (before the rejection bar)', PRE), ('POST (+ rejection-bar reads)', POST)):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)).fit(tr[F], tr.win); p = m.predict_proba(te[F])[:, 1]
    print(f"\n{nm}: test AUC {roc_auc_score(te.win, p):.3f} | coefficients (standardized): " + ', '.join(f"{f} {c:+.2f}" for f, c in zip(F, m[-1].coef_[0])))
    q = pd.qcut(pd.Series(p).rank(method='first'), 5, labels=False).values; T = te.assign(p=p, q=q)
    print('  test by predicted fifth: ' + ' | '.join(f"pred {g.p.mean():.0%} -> WIN {g.win.mean():.0%} PEAK {g.peak.mean():+.0%} RET {g.ret.mean():+.0%} (n {len(g)})" for _, g in T.groupby('q')))
    for per, g in T.groupby(np.where(T.t.dt.year <= 2018, '2018', np.where(T.t.dt.year == 2022, '2022', '2023+'))):
        print(f"   {per}: AUC {roc_auc_score(g.win, g.p):.3f}, top fifth WIN {g[g.q == 4].win.mean():.0%} vs base {g.win.mean():.0%} (n {len(g)})")
    OUT[nm.split()[0]] = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)).fit(D.dropna(subset=F)[F], D.dropna(subset=F).win)
print(f"\nown-record alone, test AUC {roc_auc_score(te.win, te.OWNWR):.3f}; own record >= 30% (shrunk): WIN {te[te.OWNWR >= .3].win.mean():.1%} n {(te.OWNWR >= .3).sum()} vs < 20%: {te[te.OWNWR < .2].win.mean():.1%} n {(te.OWNWR < .2).sum()}")
pickle.dump({'PRE': OUT['PRE'], 'POST': OUT['POST'], 'FPRE': PRE, 'FPOST': POST, 'SECBEAR_mean': D.SECBEAR.mean(), 'base': BASE, 'K': K}, open('/home/claude/data918/out/model921.pkl', 'wb'))
D.to_pickle('/home/claude/data918/out/events921.pkl')
