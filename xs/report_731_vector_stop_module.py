"""Report 731 (declared in IDEOLOGY.md 731): is the vector's edge its STOP? The vector ratchet stop as an exit module on random and classic entries,
vs a chandelier and a 10-day-low exit. Daily S&P, 2018 -> 2026-10. Run from the repo root."""
import sys, zlib, numpy as np, pandas as pd, warnings
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_705_online_learner import SPX
from report_707_learner_largecap import clean
from vector_core import compute_atr_series, ema
from vector_pine import _piv, run_state_machine

COST, P, LVL, BRK, MOVE, RATCH = 0.0004, 8, 0.15, 0.35, 0.80, 8
ENTRIES = ['RAND', 'FLIP', 'DON20', 'EMA', 'RSI2', 'HI52', 'GAPUP']; EXITS = ['X_VEC', 'X_VECB', 'X_CH3', 'X_DON10']
ERA = (('2018', (2018, 2018)), ('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))

def vec_exit(i, c, lowx, pl, patr, atr, n):
    a = atr[i]; cs = pl[i] - patr[i] * LVL if np.isfinite(pl[i]) and np.isfinite(patr[i]) else np.nan
    ns = cs if (np.isfinite(cs) and cs < c[i]) else lowx[i] - a * LVL; level = min(ns, c[i] - a * LVL); lr = i
    for j in range(i + 1, n):
        a = atr[j]
        if c[j] < level - a * BRK: return j
        if np.isfinite(pl[j]) and np.isfinite(patr[j]):
            cj = pl[j] - patr[j] * LVL
            if cj < c[j] and cj > level + a * MOVE and j - lr >= RATCH: level, lr = cj, j
    return -1

def ch_exit(i, c, atr22, n):
    hc = c[i]
    for j in range(i + 1, n):
        hc = max(hc, c[j])
        if c[j] < hc - 3 * atr22[j]: return j
    return -1

def don_exit(i, c, l, n):
    for j in range(max(i + 1, 10), n):
        if c[j] < l[j - 10:j].min(): return j
    return -1

def rsi(c, n=2):
    d = np.diff(c, prepend=np.nan); up = pd.Series(np.where(d > 0, d, 0.0)).ewm(alpha=1 / n, adjust=False).mean(); dn = pd.Series(np.where(d < 0, -d, 0.0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).values

def book(D, bdays, seed, K=6):
    g = np.random.default_rng(seed); D = D.assign(_k=g.random(len(D))).sort_values(['t', '_k'], kind='stable'); op = []; pnl = {}
    for e, x, r in zip(D.t.values, D.x.values, D.net.values):
        op = [o for o in op if o > e]
        if len(op) >= K: continue
        op.append(x); dd = pd.Timestamp(x).normalize(); pnl[dd] = pnl.get(dd, 0.0) + r / K
    return pd.Series(pnl).reindex(bdays).fillna(0.0)

def mstats(r):
    r = np.asarray(r); e = np.cumprod(1 + r); y = len(r) / 252; return r.mean() / r.std() * np.sqrt(252), e[-1] ** (1 / y) - 1, (e / np.maximum.accumulate(e) - 1).min()

if __name__ == '__main__':
    RAW = pd.read_pickle(SP + 'daily660.pkl'); rows = []
    for tk in sorted(SPX & set(RAW)):
        if tk == 'SPY': continue
        q = clean(RAW[tk])
        if len(q) < 400: continue
        o, h, l, c = (q[k].values.astype(float) for k in ('open', 'high', 'low', 'close')); ix = q.index; n = len(c); body = np.minimum(o, c)
        atr = compute_atr_series(h, l, c, 14); atr22 = compute_atr_series(h, l, c, 22); patr = np.r_[np.full(P, np.nan), atr[:-P]]
        plw, plb = _piv(l, P, False), _piv(body, P, False); reg = np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=ix))[0])
        ef, es = ema(c, 21), ema(c, 55); r2 = rsi(c); sma200 = pd.Series(c).rolling(200).mean().values; hi20 = pd.Series(c).shift(1).rolling(20).max().values; hi252 = pd.Series(c).shift(1).rolling(252).max().values
        g = np.random.default_rng(zlib.crc32(tk.encode())); rnd = g.random(n) < 1 / 40
        sig = dict(RAND=rnd, FLIP=(reg == 1) & (np.r_[0, reg[:-1]] != 1), DON20=c > hi20, EMA=(ef > es) & (np.r_[np.nan, ef[:-1]] <= np.r_[np.nan, es[:-1]]),
                   RSI2=(r2 < 10) & (c > sma200), HI52=c > hi252, GAPUP=(o - np.r_[np.nan, c[:-1]]) >= np.r_[np.nan, atr[:-1]])
        k0 = max(ix.searchsorted(pd.Timestamp('2018-01-01')), 260)
        for en, s in sig.items():
            for i in np.where(s)[0]:
                if i < k0 or c[i] < 5 or not atr[i] > 0: continue
                xs = dict(X_VEC=vec_exit(i, c, l, plw, patr, atr, n), X_VECB=vec_exit(i, c, body, plb, patr, atr, n), X_CH3=ch_exit(i, c, atr22, n), X_DON10=don_exit(i, c, l, n))
                for ex, j in xs.items():
                    if j > 0: rows.append((en, ex, tk, ix[i], ix[j], c[j] / c[i] - 1 - 2 * COST, j - i))
        print(f'  {tk}', end='', flush=True) if len(rows) % 50 == 0 else None
    A = pd.DataFrame(rows, columns=['entry', 'exit', 'tk', 't', 'x', 'net', 'hold']); A['y_'] = A.t.dt.year; A['mon'] = A.t.dt.strftime('%Y-%m'); A.to_pickle(SP + 'a731.pkl')
    print(f"\n731: {len(A)} entry x exit trades, {A.tk.nunique()} names")
    spy = clean(RAW['SPY']).close; bdays = pd.bdate_range('2018-01-02', A.x.max().normalize()); sr = spy.reindex(bdays).ffill().pct_change().fillna(0); cs = mstats(sr.values)
    print(f"  SPY buy-and-hold 2018 -> : CAGR {cs[1]:+.1%} Sharpe {cs[0]:.2f} maxDD {cs[2]:.1%}")
    BK = {}
    print('\nentry x exit: trades | mean / median / win | hold | top-5% profit share | book (6 slots, random order, median of 5) CAGR / Sharpe / DD | era CAGR 2018 / 19-21 / 22-23 / 24-26')
    for en in ENTRIES:
        for ex in EXITS:
            z = A[(A.entry == en) & (A.exit == ex)]
            if len(z) < 50: continue
            s = np.sort(z.net.values)[::-1]; top5 = s[:max(1, len(s) // 20)].sum() / s.sum() if s.sum() > 0 else np.nan
            runs = [book(z, bdays, k) for k in range(5)]; sh = [mstats(r.values)[0] for r in runs]; r = runs[int(np.argsort(sh)[2])]; BK[(en, ex)] = r; m = mstats(r.values)
            er = ' / '.join(f"{mstats(r[(r.index.year >= a) & (r.index.year <= b)].values)[1]:+.1%}" for _, (a, b) in ERA)
            print(f"  {en:6s} {ex:8s} n {len(z):6d} | {z.net.mean():+.2%} / {z.net.median():+.2%} / {np.mean(z.net > 0):.0%} | {z.hold.mean():5.1f}d | {top5:5.0%} | {m[1]:+.1%} / {m[0]:.2f} / {m[2]:.1%} | {er}", flush=True)
    mon = bdays.to_period('M'); blocks = [np.where(mon == q_)[0] for q_ in mon.unique()]
    def pboot(a, b, nb=3000):
        g = np.random.default_rng(7); return np.mean([mstats(a.values[ix])[0] > mstats(b.values[ix])[0] for ix in (np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))]) for _ in range(nb))])
    def paired(en, e1, e2):
        a = A[(A.entry == en) & (A.exit == e1)][['tk', 't', 'net', 'mon', 'y_']]; b = A[(A.entry == en) & (A.exit == e2)][['tk', 't', 'net']]
        m = a.merge(b, on=['tk', 't'], suffixes=('', '_2')); m['d'] = m.net - m.net_2
        t = smf.ols('d ~ 1', m).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(m.mon)[0]}).tvalues['Intercept']
        er = [m[m.y_.between(x, y)].d.mean() for _, (x, y) in ERA]; return m.d.mean(), t, er
    print('\nQ1 / Q2: X_VEC minus the generic exits on the SAME entries (per trade, month-clustered t; book P(X_VEC Sharpe better))'); wins = {}
    for en in ENTRIES:
        ok_all = True; parts = []
        for e2 in ('X_CH3', 'X_DON10'):
            d, t, er = paired(en, 'X_VEC', e2); pb = pboot(BK[(en, 'X_VEC')], BK[(en, e2)]); ok = d > 0 and t >= 2 and sum(x > 0 for x in er) >= 3 and pb >= .8; ok_all &= ok
            parts.append(f"vs {e2}: {d:+.2%} (t {t:+.1f}; eras " + ' '.join(f"{x:+.1%}" for x in er) + f") P {pb:.0%} {'WIN' if ok else 'no'}")
        wins[en] = ok_all; print(f"  {en:6s} " + ' | '.join(parts))
    q2 = sum(wins[e] for e in ('DON20', 'EMA', 'RSI2', 'HI52', 'GAPUP'))
    print(f"  -> Q1 stop edge on random entries: {'YES' if wins['RAND'] else 'NO'}; Q2 transfer: wins on {q2} of 5 other entries -> the stop {'IS' if wins['RAND'] and q2 >= 3 else 'is NOT'} the edge by the declared rule")
    pb = pboot(BK[('FLIP', 'X_VEC')], BK[('RAND', 'X_VEC')]); print(f"\nQ3 entry value: FLIP vs RAND under X_VEC: Sharpe {mstats(BK[('FLIP', 'X_VEC')].values)[0]:.2f} vs {mstats(BK[('RAND', 'X_VEC')].values)[0]:.2f}, P(FLIP better) {pb:.0%} -> {'flip entry adds' if pb >= .8 else 'no entry value'}")
    print('Q4 body vs wick pivots:')
    for en in ('RAND', 'FLIP'):
        d, t, er = paired(en, 'X_VECB', 'X_VEC'); pb = pboot(BK[(en, 'X_VECB')], BK[(en, 'X_VEC')])
        print(f"  {en}: X_VECB minus X_VEC {d:+.2%} (t {t:+.1f}; eras " + ' '.join(f"{x:+.1%}" for x in er) + f"), book P {pb:.0%} -> {'body better' if d > 0 and t >= 2 and sum(x > 0 for x in er) >= 3 and pb >= .8 else 'no difference / wick'}")
