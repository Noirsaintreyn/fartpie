"""929 (declared in IDEOLOGY before results): weak bull flip (strong push in, little push above, slip back) -> fake-out? Run from the repo root."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
def rth(b):
    b = b.copy(); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None); b = b.drop_duplicates('t').set_index('t').sort_index()
    m = b.index.hour * 60 + b.index.minute; return b[(m >= 570) & (m < 960)][['open', 'high', 'low', 'close', 'volume']]
CFG = {'4h': dict(k=4, push=4.0), 'D': dict(k=2, push=3.0)}
rows = []
for f in sorted(glob.glob(LSE + '*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_15m')[0]
    if tk == 'SPY': continue
    b = rth(pd.read_parquet(f)); D = b.groupby(b.index.normalize()).agg(AGG); mm = b.index.hour * 60 + b.index.minute
    H4 = b.groupby(b.index.normalize() + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')).agg(AGG)
    for tf, X in (('4h', H4), ('D', D)):
        k, pth = CFG[tf]['k'], CFG[tf]['push']; rg, lv, at, fl = run_state_machine(X); rg = np.asarray(rg); at = np.asarray(at)
        o, h, l, c = (X[x].values for x in ('open', 'high', 'low', 'close')); n = len(X)
        ups = [i for i, s in fl if s == 1]; dns = [i for i, s in fl if s == -1]
        for fi in ups:
            kk = fi + k
            if fi < 12 or kk >= n - 1 or not np.isfinite(at[fi]) or at[fi] <= 0 or (rg[fi:kk + 1] != 1).any(): continue
            A = at[fi]; push = (c[fi] - l[fi - 12:fi + 1].min()) / A; little = (h[fi + 1:kk + 1].max() - c[fi]) / A; slip = c[kk] < c[fi]
            nb = [j for j in dns if j > kk]; fb = nb[0] if nb else None
            post_hi = h[fi:kk + 1].max()
            r = dict(tk=tk, tf=tf, t=X.index[kk], yr=X.index[kk].year, push=push, little=little, slip=slip, fake12=bool(fb is not None and fb - kk <= 12), fake30=bool(fb is not None and fb - kk <= 30))
            if fb is not None and fb - kk <= 30:
                r['antic_atr'] = (c[kk] - c[fb]) / A                                   # + = anticipating at k gained vs waiting for the flip-back
                r['above_hi_first'] = bool((c[kk + 1:fb] > post_hi).any())
                nu = [j for j in ups if j > fb]; ex = nu[0] if nu else n - 1
                r['sh_ret'] = (c[fb] - c[ex]) / c[fb] * 100; r['sh_peak'] = (c[fb] - l[fb + 1:ex + 1].min()) / c[fb] * 100 if ex > fb else 0.0
                r['sh_ret_atr'] = (c[fb] - c[ex]) / at[fb]; r['sh_bars'] = ex - fb
            else:
                r['above_hi_first'] = bool((c[kk + 1:min(n, kk + 31)] > post_hi).any())
            rows.append(r)
    print(tk, len(rows), flush=True) if len(rows) % 5000 < 60 else None
E = pd.DataFrame(rows); E.to_pickle('/home/claude/data928/events929.pkl')
E['PUSH'] = E.push >= E.tf.map({k: v['push'] for k, v in CFG.items()}); E['LITTLE'] = E.little <= 1.0; E['SETUP'] = E.PUSH & E.LITTLE & E.slip
E['half'] = np.where(E.yr.between(2019, 2021), 'train 19-21', 'test 18+22+'); E['era'] = pd.cut(E.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26'])
def summ(g):
    s = g[g.fake30]; return pd.Series({'n': len(g), 'FAKE12': g.fake12.mean(), 'FAKE30': g.fake30.mean(), 'closed above post-flip high first': g.above_hi_first.mean(),
        'anticipate gain (ATR, med)': s.antic_atr.median() if len(s) else np.nan, 'flip-back short win': (s.sh_ret > 0).mean() if len(s) else np.nan,
        'short peak % (med)': s.sh_peak.median() if len(s) else np.nan, 'short ret % (mean)': s.sh_ret.mean() if len(s) else np.nan, 'short ret ATR (mean)': s.sh_ret_atr.mean() if len(s) else np.nan})
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 20)
for tf in ('4h', 'D'):
    G = E[E.tf == tf]; print(f'\n===== {tf}: bull flips still bull at k={CFG[tf]["k"]} =====')
    T = pd.DataFrame({nm: summ(G[m]) for nm, m in (('BASE', G.index == G.index), ('PUSH', G.PUSH), ('LITTLE', G.LITTLE), ('SLIP', G.slip), ('LITTLE+SLIP', G.LITTLE & G.slip), ('SETUP', G.SETUP))}).T
    print(T.round(3).to_string())
    H = pd.DataFrame({f'{nm} {hf}': summ(G[m & (G.half == hf)]) for nm, m in (('BASE', G.index == G.index), ('SETUP', G.SETUP)) for hf in ('train 19-21', 'test 18+22+')}).T
    print(H.round(3).to_string())
    ok = all((H.loc[f'SETUP {hf}', 'FAKE12'] >= H.loc[f'BASE {hf}', 'FAKE12'] + .10) and H.loc[f'SETUP {hf}', 'n'] >= 30 for hf in ('train 19-21', 'test 18+22+'))
    print('PASS' if ok else 'FAIL', '(SETUP FAKE12 >= BASE + 10 pts in both halves, n >= 30)')
    ER = pd.DataFrame({f'{nm} {e}': summ(G[m & (G.era == e)]) for e in ['18-19', '20-21', '22', '23-24', '25-26'] for nm, m in (('BASE', G.index == G.index), ('SETUP', G.SETUP))}).T
    print(ER[['n', 'FAKE12', 'FAKE30', 'flip-back short win', 'short ret % (mean)']].round(3).to_string())
