"""959 scan (not a test): the 958 weekly / monthly bull flips - where price is vs the flip close, the high since, and the weekly stop line (Dec 31 2026 close). Run: python -I xs/scan959_pullbacks.py"""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
exec(open('/home/claude/fartpie/xs/scan958_weekly_monthly.py').read().split('rows = []; hist = []')[0])      # bars() / vec()
rows = []
for tk in ('AFRM', 'TSLA', 'CHWY', 'RBLX', 'UPS', 'WYNN', 'U', 'LOW', 'TSN'):
    W = bars(tk, '1wk'); D = bars(tk, '1d'); rg, lv, at, fl = vec(W); n = len(W)
    i = [k for k, s in fl if s == 1][-1]; fpx = W.close.iat[i]; fdate = W.index[i]
    px = W.close.iat[-1]; hi = W.high.iloc[i:].max(); line = lv[-1] - .35 * at[-1]
    drg, dlv, dat, dfl = vec(D); dline = dlv[-1] - drg[-1] * .35 * dat[-1]
    last_d = [(D.index[k].strftime('%m-%d'), s) for k, s in dfl][-1]
    rows.append(dict(tk=tk, flip_week=fdate.strftime('%Y-%m-%d'), flip_close=fpx, high_since=hi, close=px, vs_flip=px / fpx - 1, off_high=px / hi - 1,
                     weekly_line=line, risk=px - line, risk_pct=(px - line) / px, risk_at_flip=fpx - line, daily='bull' if drg[-1] == 1 else 'bear',
                     daily_last_flip=f"{last_d[0]} {'up' if last_d[1] == 1 else 'down'}", daily_flip_line=dline, sh10=int(10 // max(px - line, 1e-9)), sh20=int(20 // max(px - line, 1e-9))))
O = pd.DataFrame(rows); pd.set_option('display.width', 250)
print('959: weekly bull flips since early Nov 2026, as of the Dec 31 close. vs_flip = close vs the flip week\'s close; off_high = close vs the high since the flip; risk = close minus the weekly stop line.')
print(O.to_string(index=False, float_format=lambda x: f'{x:.2f}', formatters={'vs_flip': lambda x: f'{x:+.1%}', 'off_high': lambda x: f'{x:+.1%}', 'risk_pct': lambda x: f'{x:.1%}'}))
