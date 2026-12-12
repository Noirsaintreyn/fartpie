"""Report 719 (declared in IDEOLOGY.md 719): 1h / 4h bear-flip shorts only while SPY's daily and/or weekly vector is bear. Run from the repo root."""
import os, sys, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import UP, clean, bars15
from report_718_intraday_learner import tf_bars, mstats, COST, BORROW, K
from vector_pine import run_state_machine

ERA = (('2018', (2018, 2018)), ('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))

def book_rand(D, bdays, seed):
    g = np.random.default_rng(seed); D = D.assign(_k=g.random(len(D))).sort_values(['t', '_k'], kind='stable'); op = []; pnl = {}; n = 0
    for e, x, r in zip(D.t.values, D.exit.values, D.net.values):
        op = [o for o in op if o > e]
        if len(op) >= K: continue
        op.append(x); n += 1; dd = pd.Timestamp(x).normalize(); pnl[dd] = pnl.get(dd, 0.0) + r / K
    return pd.Series(pnl).reindex(bdays).fillna(0.0), n

if __name__ == '__main__':
    RAW = pd.read_pickle(SP + 'daily660.pkl'); spy = clean(RAW['SPY'])
    dreg = pd.Series(np.asarray(run_state_machine(spy[['open', 'high', 'low', 'close']].assign(datetime=spy.index))[0]), index=spy.index)
    W = spy.resample('W-FRI').agg(dict(open='first', high='max', low='min', close='last')).dropna(subset=['close']); W.index = spy.index[spy.index.searchsorted(W.index, side='right') - 1]; W = W[~W.index.duplicated()]
    wreg = pd.Series(np.asarray(run_state_machine(W[['open', 'high', 'low', 'close']].assign(datetime=W.index))[0]), index=W.index)   # indexed by the week's last session
    rows = []
    for f in sorted(glob.glob(UP + 'lse_ohlcv_cache/*_15m_*.parquet')):
        tk = os.path.basename(f).split('_15m_')[0]; H = bars15(f)
        for tf in ('1h', '4h'):
            B = tf_bars(H, tf); reg = np.asarray(run_state_machine(B[['open', 'high', 'low', 'close']].assign(datetime=B.index))[0]); c, end = B.close.values, B.end.values; n = len(B)
            for i in np.where((reg == -1) & (np.r_[0, reg[:-1]] != -1))[0]:
                if i < 30: continue
                j = i + 1
                while j < n and reg[j] == -1: j += 1
                if j >= n: continue
                e, x = pd.Timestamp(end[i]), pd.Timestamp(end[j]); rows.append(dict(tk=tk, tf=tf, t=e, exit=x, net=-(c[j] / c[i] - 1) - 2 * COST - BORROW * (x - e).days / 365))
    A = pd.DataFrame(rows); d = A.t.dt.normalize().values
    kd = dreg.index.searchsorted(d) - 1; A['GD'] = np.where(kd >= 0, dreg.values[np.clip(kd, 0, None)] == -1, False)                      # SPY daily state at the prior close
    kw = wreg.index.searchsorted(d) - 1; A['GW'] = np.where(kw >= 0, wreg.values[np.clip(kw, 0, None)] == -1, False)                      # last completed week (its last session < entry day)
    A['GDW'] = A.GD & A.GW; A['ALL'] = True; A['y_'] = A.t.dt.year; A['mon'] = A.t.dt.strftime('%Y-%m')
    sd = spy.index[(spy.index >= '2018-01-01') & (spy.index <= A.t.max())]; kd2 = dreg.index.searchsorted(sd) - 1; kw2 = wreg.index.searchsorted(sd) - 1
    on = pd.DataFrame({'GD': dreg.values[kd2] == -1, 'GW': wreg.values[kw2] == -1}, index=sd); on['GDW'] = on.GD & on.GW
    print(f"719: {len(A)} 1h/4h bear flips, 54 names. Share of sessions each gate is on (2018 / 19-21 / 22-23 / 24-26): " + ' ; '.join(f"{g} " + ' / '.join(f"{on[g][(on.index.year >= a) & (on.index.year <= b)].mean():.0%}" for _, (a, b) in ERA) for g in ('GD', 'GW', 'GDW')))
    bdays = pd.bdate_range('2018-01-02', A.exit.max().normalize()); mon = bdays.to_period('M'); blocks = [np.where(mon == m)[0] for m in mon.unique()]
    for tf in ('1h', '4h'):
        print(f"\n{tf} SHORTS")
        for g in ('ALL', 'GD', 'GW', 'GDW'):
            D = A[(A.tf == tf) & A[g]]; mm = D.groupby('mon').net.mean(); t = mm.mean() / mm.std() * np.sqrt(len(mm)) if len(mm) > 2 else np.nan
            eras = [D[D.y_.between(a, b)].net.mean() if (D.y_.between(a, b)).sum() >= 10 else np.nan for _, (a, b) in ERA]; pos = sum(x > 0 for x in eras if pd.notna(x))
            runs = [book_rand(D, bdays, s) for s in range(20)]; sh = [mstats(r.values)[0] for r, _ in runs]; k = int(np.argsort(sh)[len(sh) // 2]); r, ntr = runs[k]; cs = mstats(r.values)
            rng = np.random.default_rng(7); bs = np.array([mstats(r.values[np.concatenate([blocks[q] for q in rng.integers(0, len(blocks), len(blocks))])])[0] for _ in range(2000)]); p0 = np.mean(bs > 0)
            ok = g != 'ALL' and D.net.mean() > 0 and t >= 2 and p0 >= .9 and pos >= 3
            print(f"  {g:4s} flips {len(D):5d} mean {D.net.mean():+.2%} median {D.net.median():+.2%} win {np.mean(D.net > 0):.0%} (month-clustered t {t:+.1f}) | eras " + ' '.join(f"{n} {x:+.2%}" for (n, _), x in zip(ERA, eras))
                  + f"\n       book (median of 20 orders) trades {ntr} | CAGR {cs[1]:+.1%} Sharpe {cs[0]:.2f} maxDD {cs[2]:.1%} | P(Sharpe > 0) {p0:.0%}" + ('' if g == 'ALL' else f" -> {'PASS' if ok else 'fail'}"))
