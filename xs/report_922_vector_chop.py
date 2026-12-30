"""922 (declared in IDEOLOGY before results): daily vector chop (flips in the prior 60 sessions) and daily rejections; plus today's candidates. Run from the repo root after 921."""
import sys, glob, json, numpy as np, pandas as pd, warnings, statsmodels.api as sm
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; ERAS = ['18-19', '20-21', '22', '23-24', '25-26']; AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
def rth(b):
    b = b.copy(); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None); b = b.drop_duplicates('t').set_index('t').sort_index()
    m = b.index.hour * 60 + b.index.minute; return b[(m >= 570) & (m < 960)][['open', 'high', 'low', 'close', 'volume']]
D = pd.read_pickle('/home/claude/data918/out/events921.pkl'); D['CHOP'] = np.nan
for tk in D.tk.unique():
    b = rth(pd.read_parquet(glob.glob(f'{LSE}{tk}_15m_*.parquet')[0])); X = b.groupby(b.index.normalize()).agg(AGG); rg, _, _, fl = run_state_machine(X)
    fi = np.array([i for i, s in fl])
    for ix in D.index[D.tk == tk]:
        i = X.index.get_loc(D.at[ix, 't'].normalize()); D.at[ix, 'CHOP'] = ((fi >= i - 60) & (fi < i)).sum()
q = pd.qcut(D.CHOP.rank(method='first'), 3, labels=False); D['HI'] = np.where(q == 2, 1.0, np.where(q == 0, 0.0, np.nan))
print(f"daily rejections {len(D)}; flips in the prior 60 sessions: median {D.CHOP.median():.0f}, thirds cut {D.CHOP.quantile([1/3, 2/3]).tolist()}")
print('by chop third: ' + ' | '.join(f"{k}: WIN {g.win.mean():.1%} PEAK {g.peak.mean():+.1%} RET {g.ret.mean():+.1%} n {len(g)} (flips {g.CHOP.min():.0f}-{g.CHOP.max():.0f})" for k, g in D.groupby(pd.qcut(D.CHOP.rank(method='first'), 3, labels=['calm', 'middle', 'choppy']))))
Z = D.dropna(subset=['HI']); out = [sm.OLS(Z[y], sm.add_constant(Z.HI)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(Z.day)[0]}) for y in ('win', 'peak', 'ret')]
d = lambda g: g[g.HI == 1].win.mean() - g[g.HI == 0].win.mean(); tr, te = d(Z[Z.half == 'train']), d(Z[Z.half == 'test'])
ok = out[0].tvalues['HI'] <= -2 and tr < 0 and te < 0
print(f"choppy minus calm third: WIN {out[0].params['HI'] * 100:+.1f} pts [t {out[0].tvalues['HI']:+.2f}] (train {tr * 100:+.1f} / test {te * 100:+.1f}) | PEAK {out[1].params['HI']:+.2%} [{out[1].tvalues['HI']:+.2f}] | "
      f"RET {out[2].params['HI']:+.2%} [{out[2].tvalues['HI']:+.2f}] -> {'PASS' if ok else 'fail'} | eras " + ' '.join(f"{e} {d(Z[Z.era == e]) * 100:+.0f}" for e in ERAS))
for nm, s in (('QQQ bear', D.QBEAR == 1), ('QQQ bull', D.QBEAR == 0)):
    g = D[s]; print(f"  inside {nm}: " + ' | '.join(f"{k}: WIN {x.win.mean():.1%} n {len(x)}" for k, x in g.groupby(pd.qcut(g.CHOP.rank(method='first'), 3, labels=['calm', 'middle', 'choppy']))))
cuts = D.CHOP.quantile([1 / 3, 2 / 3]).tolist(); rates = D.groupby(pd.qcut(D.CHOP.rank(method='first'), 3, labels=False)).win.mean().tolist()
print("\nTODAY'S CANDIDATES (Yahoo 10y daily): flips in the last 60 sessions")
R = pd.read_csv('/home/claude/data921/ranked921.csv')
for _, r in R.iterrows():
    j = json.load(open(f'/home/claude/data921/raw10y/{r.tk}.json'))['chart']['result'][0]; q_ = j['indicators']['quote'][0]
    X = pd.DataFrame({k: q_[k] for k in ('open', 'high', 'low', 'close', 'volume')}).dropna(subset=['close']); _, _, _, fl = run_state_machine(X); n = len(X)
    c = sum(1 for i, s in fl if n - 1 - 60 <= i < n - 1); t3 = 0 if c <= cuts[0] else (2 if c > cuts[1] else 1)
    print(f"  {r.tk:5s} model {r.prob:.0%} | flips in 60 sessions {c:2d} -> {['calm', 'middle', 'choppy'][t3]} third (historical WIN {rates[t3]:.0%})")
