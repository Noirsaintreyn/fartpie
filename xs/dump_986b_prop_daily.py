"""Dump the NOW prop algo (895 set) as per-trade rows for a daily P&L file (1 NQ contract per trade, after the 1 pt cost). Runs the 895 harness up to the prop sims."""
import sys, pickle
src = open('/home/claude/fartpie/xs/report_895_chart_stats.py').read(); src = src[:src.index("VAR = {")]
NS = {'__name__': '__main__', '__file__': 'xs/report_895_chart_stats.py'}; exec(compile(src, 'r895', 'exec'), NS)
out = {'NAMES': NS['NAMES'], 'BASE_NEW': [(T_.copy(), u, yz) for (T_, u, yz) in NS['BASE_NEW']], 'NEWL': {k: NS['LEGS3'][k].copy() for k in NS['NEWL']}}
for (T_, u, yz), nm in zip(out['BASE_NEW'], out['NAMES']): print(nm, T_.shape, list(T_.columns)[:20])
for k, v in out['NEWL'].items(): print(k, v.shape, list(v.columns))
pickle.dump(out, open('/home/claude/data833/prop_now_trades.pkl', 'wb')); print('saved')
