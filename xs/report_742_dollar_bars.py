"""Report 742 (IDEOLOGY 742): the vector on approximate dollar bars (merged RTH 15m bars) vs time bars, 54 large caps, long flips, Rey's fills."""
import os, sys, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import UP
from report_736_vector_stories import load15, agg
from report_740_afml_lc import wbook, verdict, mstats, ec, E3
from vector_pine import run_state_machine
COST = 0.0003

def dollar_bars(H, mult):
    dv = H.close * H.volume; day = H.index.normalize(); dd = dv.groupby(day).sum(); th = (dd.rolling(20, min_periods=10).mean().shift(1) / 26 * mult).reindex(day).values
    o, h, l, c, v, e, x = H.open.values, H.high.values, H.low.values, H.close.values, H.volume.values, (H.index + pd.Timedelta('15min')).values, dv.values
    rows = []; acc = 0.0; start = None
    for i in range(len(H)):
        if np.isnan(th[i]): continue
        if start is None: start, hi, lo, vol, acc = i, h[i], l[i], 0.0, 0.0
        hi, lo = max(hi, h[i]), min(lo, l[i]); vol += v[i]; acc += x[i]
        if acc >= th[i]: rows.append((H.index[start], o[start], hi, lo, c[i], vol, e[i])); start = None
    B = pd.DataFrame(rows, columns=['dt', 'open', 'high', 'low', 'close', 'volume', 'tend']).set_index('dt'); return B

def trades(B, tk, tag):
    reg = np.asarray(run_state_machine(B[['open', 'high', 'low', 'close']].assign(datetime=B.index))[0]); c = B.close.values; e = B.tend.values; out = []; i = 1
    while i < len(B):
        if reg[i] == 1 and reg[i - 1] != 1:
            j = i + 1
            while j < len(B) and reg[j] == 1: j += 1
            if j >= len(B): break
            out.append((tk, tag, e[i], e[j], c[j] / c[i] - 1 - 2 * COST, j - i)); i = j
        else: i += 1
    return out

if __name__ == '__main__':
    files = {os.path.basename(f).split('_15m_')[0]: f for f in sorted(glob.glob(UP + 'lse_ohlcv_cache/*_15m_*.parquet'))}; rows = []; nb = {}
    for tk in sorted(files):
        H = load15(files[tk]); m = H.index.hour * 60 + H.index.minute; H = H[(m >= 570) & (m < 960)]
        sets = {'T15': agg(H, '15m'), 'T60': agg(H, '1h'), 'D15': dollar_bars(H, 1), 'D60': dollar_bars(H, 4)}
        for tag, B in sets.items(): rows += trades(B, tk, tag); nb[tag] = nb.get(tag, 0) + len(B)
        print(f'  {tk}: ' + ' '.join(f"{k} {len(v)} bars" for k, v in sets.items()), flush=True)
    X = pd.DataFrame(rows, columns=['tk', 'tag', 't', 'exit', 'net', 'bars']); X['t'] = pd.to_datetime(X.t); X['exit'] = pd.to_datetime(X.exit); X = X[X.t >= '2018-03-01']
    X['days'] = (X.exit - X.t).dt.total_seconds() / 86400; X.to_pickle(SP + 'x742.pkl')
    print(f"\n742: bars per tag (54 names) " + ', '.join(f"{k} {v:,}" for k, v in nb.items()))
    for tag, g in X.groupby('tag'):
        print(f"  {tag}: flips {len(g):6d} | mean net {g.net.mean():+.2%} median {g.net.median():+.2%} win {(g.net > 0).mean():.0%} p90 {g.net.quantile(.9):+.1%} p99 {g.net.quantile(.99):+.1%} | median held {g.days.median():.1f}d | "
              + ' '.join(f"{e} {g[g.t.dt.year.between(a, b)].net.mean():+.2%}" for e, (a, b) in E3))
    bd = pd.bdate_range(X.t.min().normalize(), X.exit.max().normalize()); R = {}
    for tag in ('T15', 'D15', 'T60', 'D60'):
        r, n = wbook(X[X.tag == tag], 'net', bd, rng=np.random.default_rng(1)); R[tag] = r; c = mstats(r)
        print(f"  book {tag}: trades {n:5d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3), flush=True)
    for d, t in (('D15', 'T15'), ('D60', 'T60')):
        ok, ne, p = verdict(R[d], R[t], bd); print(f"  {d} vs {t}: Sharpe {mstats(R[d])[0]:.2f} vs {mstats(R[t])[0]:.2f}, DD {mstats(R[d])[2]:.1%} vs {mstats(R[t])[2]:.1%}, eras {ne}/3, P {p:.0%} -> {'PASS' if ok else 'fail'}")
    pd.to_pickle(pd.DataFrame(R), SP + 'r742.pkl')
