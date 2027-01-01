"""958b (descriptive, not a test): weekly / monthly bull-flip base rates split by the name's 12-1 momentum at the flip and by monthly agreement. Run: python -I xs/scan958b_base_rates.py"""
import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
exec(open('/home/claude/fartpie/xs/scan958_weekly_monthly.py').read().split('rows = []; hist = []')[0])      # reuse bars() / vec()
out = []
for tk in NAMES:
    try: W = bars(tk, '1wk'); Mo = bars(tk, '1mo')
    except Exception: continue
    if len(W) < 80 or len(Mo) < 40: continue
    mrg = pd.Series(vec(Mo)[0], index=Mo.index)
    for lab, X, lag, look in (('W', W, 4, 52), ('M', Mo, 1, 12)):
        rg, lv, at, fl = vec(X); n = len(X); c = X.close.values
        for k, (i, s) in enumerate(fl):
            if i < look or X.index[i] < pd.Timestamp('2012-01-01'): continue
            j = fl[k + 1][0] if k + 1 < len(fl) else n - 1; mom = c[i - lag] / c[i - look] - 1
            mk = mrg.index.searchsorted(X.index[i].replace(day=1)) - 1; m_agree = (mrg.iat[mk] == s) if (lab == 'W' and mk >= 0) else np.nan
            out.append(dict(tk=tk, tf=lab, side=s, t=X.index[i], ret=s * (c[j] / c[i] - 1), hold=j - i, mom_with=np.sign(mom) == s, m_agree=m_agree, etf=tk in ETF))
H = pd.DataFrame(out); H = H[~H.etf]
print('958b BASE RATES for BULL flips (stocks only, flips 2012 onward, held to the next flip of the same vector, open trades at the Dec 31 close). Descriptive: survivorship in today\'s name list inflates the means.')
for tf, lab in (('W', 'weekly'), ('M', 'monthly')):
    g = H[(H.tf == tf) & (H.side == 1)]
    for nm, q in (('all', g), ('12-1 momentum > 0 (with the flip)', g[g.mom_with]), ('12-1 momentum < 0 (against)', g[~g.mom_with])) + ((('monthly vector bull too', g[g.m_agree == True]), ('monthly vector bear', g[g.m_agree == False])) if tf == 'W' else ()):
        print(f"  {lab:7s} {nm:34s} n {len(q):4d} | win {(q.ret > 0).mean():.0%} | median {q.ret.median():+.1%} | mean {q.ret.mean():+.1%} | trimmed mean (5-95%) {q.ret.clip(q.ret.quantile(.05), q.ret.quantile(.95)).mean():+.1%} | median hold {q.hold.median():.0f}")
