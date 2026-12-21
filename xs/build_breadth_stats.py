"""Dec 20 2026: live_data/breadth_stats.json for the market-read breadth line (research 814 / 814b): sector-spread cuts (2019-21 terciles) and SPY's next 20 sessions per tercile, all years."""
import json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
src = open('xs/report_814b.py').read(); exec(src[:src.index("print('(1)")])
q = T('SD'); out = dict(cuts=[round(float(x), 4) for x in q], since=f"{D.index[0]:%Y}", n_days=int(len(D)), fwd={})
for k in ('low', 'mid', 'high'):
    f = D[D.sdt == k].f20; out['fwd'][k] = dict(mean=round(float(f.mean()) * 100, 2), worst10=round(float(f.quantile(.1)) * 100, 1), up=round(float((f > 0).mean()) * 100), n=int(len(f)))
out['note'] = '814: drawdown odds by sector spread failed 2018-21 -> not shown; 814b: next-month mean and worst tenth by sector spread pass (train, test, test eras).'
json.dump(out, open('/home/claude/wt_main/live_data/breadth_stats.json', 'w'), indent=1); print(json.dumps(out, indent=1))
