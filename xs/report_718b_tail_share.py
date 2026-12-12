import os, sys, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_707_learner_largecap import UP, bars15
from report_718_intraday_learner import tf_bars, COST
from vector_pine import run_state_machine
rows = []
for f in sorted(glob.glob(UP + 'lse_ohlcv_cache/*_15m_*.parquet')):
    tk = os.path.basename(f).split('_15m_')[0]; H = bars15(f)
    for tf in ('15m', '1h'):
        B = tf_bars(H, tf); reg = np.asarray(run_state_machine(B[['open', 'high', 'low', 'close']].assign(datetime=B.index))[0]); c, end = B.close.values, B.end.values; n = len(B)
        for i in np.where((reg == 1) & (np.r_[0, reg[:-1]] != 1))[0]:
            if i < 30: continue
            j = i + 1
            while j < n and reg[j] == 1: j += 1
            if j < n: rows.append((tf, pd.Timestamp(end[i]).year, c[j] / c[i] - 1 - 2 * COST))
A = pd.DataFrame(rows, columns=['tf', 'yr', 'net'])
for tf, g in A.groupby('tf'):
    s = np.sort(g.net.values)[::-1]; tot = s.sum(); n = len(s)
    print(f"{tf} LONG {n} flips: mean {s.mean():+.3%} median {np.median(s):+.3%} win {np.mean(s > 0):.0%} | total P&L share from top 1% {s[:n // 100].sum() / tot:.0%}, top 5% {s[:n // 20].sum() / tot:.0%}, top 10% {s[:n // 10].sum() / tot:.0%} | rest (bottom 90%) sum {s[n // 10:].sum() / tot:.0%}")
    print('   by year, mean without top 5%: ' + ' '.join(f"{y} {np.sort(h.net.values)[::-1][len(h) // 20:].mean():+.2%}" for y, h in g.groupby('yr')))
