"""996e: live engine exits (tree_live.trade_exit) vs research exit_new for tier A trades 2025 - Aug 2026 (research bars). Run with python -I."""
import sys, glob, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/fartpie/xs'); sys.path.insert(0, '/home/claude/wt_main')
import tree_live as TL, report_957_stock_5m as SM
from check_996c_live_engine import l15, yday
T = pd.read_pickle('/home/claude/data938/t981.pkl'); A = T[(T.TIER == 'A') & (T.t >= '2025-01-01') & (T.t < '2026-08-15')]
FS = TL.frames(l15('SPY'), None, yday('SPY')); far = pd.Timestamp('2030-01-01'); res = []
for tk, g in A.groupby('tk'):
    F = TL.frames(l15(tk), None, yday(tk))
    for r in g.itertuples():
        x = TL.trade_exit(F, FS, r.t, TL.spy_armed(FS, r.t), far)
        te = x[0] if x else None; res.append((tk, r.t, r.exit_new, te, x[1] / r.c - 1 if x else np.nan, r.r_new))
R = pd.DataFrame(res, columns=['tk', 't', 'ex_res', 'ex_live', 'r_live', 'r_res'])
same = ((pd.to_datetime(R.ex_res) + pd.Timedelta("15min") == pd.to_datetime(R.ex_live)) | (pd.to_datetime(R.ex_res) == pd.to_datetime(R.ex_live))); print(f"996e  exits same bar (research stamps the bar start, live the bar end) {same.mean():.0%} of {len(R)}; mean ret research {R.r_res.mean():+.2%} live {R.r_live.mean():+.2%}")
print(R[~same].head(12).to_string())
