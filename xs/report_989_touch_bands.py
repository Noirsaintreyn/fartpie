"""989: NQ vector-flip touch probabilities for k x ATR bands, by session and vector timeframe (descriptive)."""
import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M
K = [0.5, 1.0, 1.5, 2.0, 3.0]
Nq = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet').sort_values('dt').set_index('dt')[['open', 'high', 'low', 'close', 'volume']]
tod = Nq.index.hour * 60 + Nq.index.minute
SESS = {'EXT': (tod < 17 * 60) | (tod >= 18 * 60), 'RTH': (tod >= 570) & (tod < 960), 'OVN': (tod >= 18 * 60) | (tod < 570)}
ANCH = {'EXT': 18 * 60, 'RTH': 570, 'OVN': 18 * 60}
def bars(sess, mins):
    X = Nq[SESS[sess]].copy(); t = X.index; m = t.hour * 60 + t.minute
    sday = (t + pd.Timedelta(hours=6)).normalize()                                     # futures day starts 18:00
    since = (m - ANCH[sess]) % 1440
    key = sday + pd.to_timedelta((since // mins) * mins, unit='m')
    return X.groupby(key).agg(M.AGG) if mins > 5 else X
rows = []; out = {}
for sess in ('EXT', 'RTH', 'OVN'):
    for mins in (5, 15, 60):
        B = bars(sess, mins); rg, lv, at, fl = M.vec(B); h, l, c = B.high.values, B.low.values, B.close.values; yr = B.index.year
        res = []
        for k_, s in fl:
            if k_ < 60 or not np.isfinite(at[k_]): continue
            nx = np.where(rg[k_ + 1:] != s)[0]
            if not len(nx): continue
            e = k_ + 1 + nx[0]; ext = (h[k_ + 1:e + 1].max() - c[k_]) if s == 1 else (c[k_] - l[k_ + 1:e + 1].min())
            res.append(dict(s=s, yr=yr[k_], run=ext / at[k_], bars=e - k_))
        R = pd.DataFrame(res); R['split'] = np.where((R.yr >= 2019) & (R.yr <= 2021), 'train', np.where((R.yr == 2018) | (R.yr >= 2022), 'test', 'other'))
        for s, g in R.groupby('s'):
            p = [(g.run >= k).mean() for k in K]; ptr = [(g[g.split == 'train'].run >= k).mean() for k in K]; pte = [(g[g.split == 'test'].run >= k).mean() for k in K]
            out.setdefault(sess, {}).setdefault(str(mins), {})['bull' if s == 1 else 'bear'] = [int(round(100 * x)) for x in p]
            print(f"{sess} {mins:>2}m {'bull' if s == 1 else 'bear'}: n {len(g):6d}, median bars to flip-back {g.bars.median():.0f} | touch % at {K} ATR: " + ' / '.join(f"{100 * x:.0f}" for x in p)
                  + " | train " + '/'.join(f"{100 * x:.0f}" for x in ptr) + " | test " + '/'.join(f"{100 * x:.0f}" for x in pte))
json.dump(out, open('/home/claude/fartpie/xs/s989_touch_table.json', 'w'), indent=1); print(json.dumps(out))
