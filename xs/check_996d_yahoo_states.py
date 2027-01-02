"""996d: 1h / 4h / D / W vector states from Yahoo 1h (730 days) + Yahoo daily vs the research (LSE) bars, at every research 15m bull flip Jun 2025 - Sep 2026. Run with python -I."""
import sys, glob, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/fartpie/xs'); sys.path.insert(0, '/home/claude/wt_main')
import tree_live as TL
OUT = '/home/claude/data996/yahoo/'; names = open('/home/claude/wt_main/live_data/tree_universe.txt').read().split()
try: H1 = pd.read_pickle(OUT + 'h1.pkl')
except Exception: H1 = {k: TL.rth(v) for k, v in TL._yf(names, '730d', '1h').items()}; pd.to_pickle(H1, OUT + 'h1.pkl')
def yday(tk):
    r = json.load(open(f'/home/claude/data980/raw/{tk}_1d.json'))['chart']['result'][0]; q = r['indicators']['quote'][0]
    X = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()).dropna()
    return X[(X[['open', 'high', 'low', 'close']] > 0).all(axis=1)]
A = pd.read_pickle('/home/claude/data938/b981.pkl'); A = A[(A.t >= '2025-06-01') & (A.t < '2026-09-12')]
agree = {tf: [] for tf in ('1h', '4h', 'D', 'W')}; tierA = []
for tk in names:
    if tk not in H1: print('no yahoo 1h', tk); continue
    h = H1[tk]; h = h[h.index < '2026-09-12']; d = yday(tk)
    L = h.copy()                                                           # no 15m here: the 1h bars stand in for the 15m roll-up (same bins)
    F = {}; H = L; F4 = H.groupby(TL.bin4h(H.index)).agg(TL.AGG); Dh = H.groupby(H.index.normalize()).agg(TL.AGG); D = pd.concat([d[d.index < Dh.index.min()], Dh])
    W = D.groupby(TL.monday(D.index)).agg(TL.AGG); F = {k: (X, TL.vec(X)) for k, X in (('1h', H), ('4h', F4), ('D', D), ('W', W))}
    for r in A[A.tk == tk].itertuples():
        s = TL.states_at(F, r.t)
        for tf in agree: agree[tf].append(s[tf] == getattr(r, f'rg_{tf}'))
        tierA.append((TL.tier_a(s), r.rg_W == 1 and r.rg_D == -1 and r.rg_4h == 1 and r.rg_1h == 1, r.ret_X1))
ta = np.array([(a, b) for a, b, _ in tierA]); rx = np.array([x for _, _, x in tierA], float)
print('996d  Yahoo-state agreement with research at research 15m bull flips (Jun 2025 - Sep 2026): ' + ', '.join(f"{tf} {np.mean(v):.1%}" for tf, v in agree.items()) + f" (n {len(agree['1h'])})")
print(f"  tier A: research {ta[:, 1].sum()} | Yahoo {ta[:, 0].sum()} | both {(ta[:, 0] & ta[:, 1]).sum()} | recall {(ta[:, 0] & ta[:, 1]).sum() / max(ta[:, 1].sum(), 1):.0%}")
lr = lambda m: np.log1p(rx[m]).mean()
y, r = ta[:, 0], ta[:, 1]
print(f"  per trade (4h-vector exit, log): research set {lr(r):+.2%} (n {r.sum()}) | Yahoo set {lr(y):+.2%} (n {y.sum()}) | both {lr(y & r):+.2%} | research-only {lr(r & ~y):+.2%} (n {(r & ~y).sum()}) | Yahoo-only {lr(y & ~r):+.2%} (n {(y & ~r).sum()}) | all 15m bull flips {lr(np.ones(len(y), bool)):+.2%}")
