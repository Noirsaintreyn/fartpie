import json, sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/fartpie/xs')
from vector_pine import run_state_machine
AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
def load(f):
    r = json.load(open(f))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()
    return pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t).dropna(subset=['close'])
for sym in ('NDX', 'QQQ'):
    D = load(f'raw/{sym}_1d.json'); W = D.resample('W-FRI').agg(AGG).dropna(subset=['close']); rg, lv, at, fl = run_state_machine(W)
    if sym == 'QQQ':
        print('\nQQQ weekly bars, Sep -> now (rebuilt vector):')
        for k in range(len(W) - 18, len(W)):
            print(f"  wk {W.index[k].date()} close {W.close.iloc[k]:7.2f} low {W.low.iloc[k]:7.2f} high {W.high.iloc[k]:7.2f} | vector {lv[k]:7.2f} {'BULL' if rg[k] == 1 else 'BEAR'}")
        continue
    print(f"{sym}: each weekly BEAR flip -> weeks of push-down after the flip (to the lowest low before the first rally back to the vector), depth of that push, weeks below before the retest, outcome")
    for i, s in fl:
        if s != -1: continue
        back = next((j for j, s2 in fl if j > i and s2 == 1), len(W))
        hit = next((k for k in range(i + 1, min(back + 1, len(W))) if W.high.values[k] >= lv[k - 1] - .25 * at[k - 1]), back)
        seg = W.low.values[i:hit + 1]; lo_k = i + int(np.argmin(seg)); push_w = lo_k - i; depth = seg.min() / W.close.values[i] - 1
        pre = W.high.values[max(0, i - 26):i + 1].max(); pre_dd = W.close.values[i] / pre - 1
        if back >= len(W): out = 'OPEN (now)'
        else:
            after = W.low.values[hit + 1:back + 1]; newlow = len(after) and after.min() < seg.min()
            bear_len = back - i; mdd = W.low.values[i:i + 53].min() / W.close.values[i] - 1
            out = ('FLUSH' if (newlow and mdd < -.15) or (bear_len >= 26 and mdd < -.2) else 'fake / ripple') + f" (below {bear_len} wk, max drawdown 52w {mdd:+.0%})"
        print(f"  {W.index[i].date()} | already {pre_dd:+5.0%} off the 26w high at the flip | push after flip {push_w:2d} wk, {depth:+6.1%} | retest after {hit - i:3d} wk | {out}")
