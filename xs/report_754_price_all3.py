"""754: price Nasdaq, S&P and the 10y off each other + a vector over all of them (declared in IDEOLOGY.md first)."""
import io, os, sys, pickle
import numpy as np, pandas as pd, requests
sys.path.insert(0, os.path.dirname(__file__))
from vector_pine import run_state_machine

HERE = os.path.dirname(__file__)
CACHE, OUT = os.path.join(HERE, 'd754.pkl'), os.path.join(HERE, 'r754.pkl')
COST = {'NQ': 1.0, 'ES': 0.5}          # index points per round trip
DIV = {'NQ': 0.008, 'ES': 0.015}
E3 = [('19-21', '2019-01-01', '2021-12-31'), ('22-23', '2022-01-01', '2023-12-31'), ('24-26', '2024-01-01', '2026-12-31')]
rng = np.random.default_rng(754)


def fred(sid):
    t = requests.get(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}', timeout=60).text
    d = pd.read_csv(io.StringIO(t)); d.columns = ['date', sid]
    d['date'] = pd.to_datetime(d['date']); d[sid] = pd.to_numeric(d[sid], errors='coerce')
    return d.set_index('date')[sid]


def load():
    if os.path.exists(CACHE):
        return pd.read_pickle(CACHE)
    import yfinance as yf
    F = {}
    for k, t in [('NQ', '^NDX'), ('ES', '^GSPC'), ('Y', '^TNX')]:
        d = yf.download(t, start='1985-01-01', progress=False, auto_adjust=False)
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d.index = pd.to_datetime(d.index).tz_localize(None)
        F[k] = d[['Open', 'High', 'Low', 'Close']].rename(columns=str.lower)
    idx = F['NQ'].index.intersection(F['ES'].index)
    D = {}
    for k in F:
        x = F[k].reindex(idx).ffill()
        o, h, l, c = x.open, x.high, x.low, x.close
        o = o.where(o > 0, c.shift(1)).fillna(c)
        D[k] = pd.DataFrame({'open': o, 'high': np.maximum.reduce([h.fillna(c), o, c]),
                             'low': np.minimum.reduce([l.where(l > 0, c).fillna(c), o, c]), 'close': c})
    D['dff'] = fred('DFF').reindex(idx).ffill() / 100
    pd.to_pickle(D, CACHE)
    return D


def roll_fit(y, x1, x2, w=252):
    """no-intercept 2-regressor OLS on the trailing w days through t-1; returns fitted value at t and betas"""
    df = pd.DataFrame({'y': y, 'a': x1, 'b': x2}).dropna()
    s = lambda z: z.rolling(w).sum().shift(1)
    aa, bb, ab, ay, by = s(df.a * df.a), s(df.b * df.b), s(df.a * df.b), s(df.a * df.y), s(df.b * df.y)
    det = aa * bb - ab * ab
    b1 = (bb * ay - ab * by) / det
    b2 = (aa * by - ab * ay) / det
    fit = b1 * df.a + b2 * df.b
    return fit.reindex(y.index), b1.reindex(y.index), b2.reindex(y.index)


def close_bars(c):
    o = c.shift(1).fillna(c)
    return pd.DataFrame({'open': o, 'high': np.maximum(o, c), 'low': np.minimum(o, c), 'close': c})


def vec(df):
    d = df.dropna()
    regs, lv, atr, flips = run_state_machine(d)
    s = pd.Series(regs, index=d.index)
    first = d.index[flips[0][0]] if flips else d.index[-1]
    s[s.index < first] = 0                      # no position before the first real flip
    return s.reindex(df.index).fillna(0).astype(int), pd.Series(lv, index=d.index).reindex(df.index), flips, d.index


def positions(sig_reg, own_reg, side, gate=None):
    """enter on sig_reg flipping into `side`; exit when own_reg (the exit vector) leaves `side`.
    For BASE / PRICED own_reg == sig_reg. gate: bool Series checked at the entry bar."""
    s, o = sig_reg.values, own_reg.values
    g = gate.values if gate is not None else np.ones(len(s), bool)
    pos = np.zeros(len(s)); trades = []; i = 1
    while i < len(s):
        if s[i] == side and s[i - 1] != side and g[i]:
            j = i + 1
            while j < len(s) and o[j] == side:
                j += 1
            j = min(j, len(s) - 1)
            pos[i:j] = side; trades.append((i, j)); i = j
            continue
        i += 1
    return pd.Series(pos, index=sig_reg.index), trades


def pnl(pos, c, dff, mk):
    carry = c.shift(1) * (dff.shift(1).fillna(0) - DIV[mk]) / 252
    p0 = pos.shift(1).fillna(0)
    r = p0 * (c - c.shift(1)) - p0 * carry
    r -= COST[mk] / 2 * (pos - p0).abs()
    return r.fillna(0)


def tr_pts(trades, c, dff, mk, side):
    out = []
    cv, ix = c.values, c.index
    cr = (c * (dff - DIV[mk]) / 252).values
    for i, j in trades:
        pts = side * (cv[j] - cv[i]) - side * cr[i:j].sum() - COST[mk]
        out.append((ix[i], ix[j], pts))
    return pd.DataFrame(out, columns=['entry', 'exit', 'pts'])


def sh(r):
    return r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan


def mdd(r):
    e = r.cumsum(); return (e - e.cummax()).min()


def sl(r, a, b):
    return r[(r.index >= a) & (r.index <= b)]


def boot(r, rb, n=2000):
    m = r.index.to_period('M'); ms = m.unique(); grp = {k: np.where(m == k)[0] for k in ms}
    cnt = 0
    for _ in range(n):
        pick = np.concatenate([grp[k] for k in rng.choice(ms, len(ms))])
        cnt += sh(r.iloc[pick]) > sh(rb.iloc[pick])
    return cnt / n


def evaluate(r, rb):
    T = r[r.index >= '2018-01-01']; TB = rb[rb.index >= '2018-01-01']
    tr = lambda x: sl(x, '2019-01-01', '2021-12-31')
    te = lambda x: pd.concat([sl(x, '2018-01-01', '2018-12-31'), sl(x, '2022-01-01', '2026-12-31')])
    k = TB.std() / T.std() if T.std() > 0 else 1.0
    ne = sum(sl(T * k, a, b).sum() >= sl(TB, a, b).sum() for _, a, b in E3)
    p = boot(T, TB)
    ok = (sh(T) > sh(TB) and sh(tr(r)) > sh(tr(rb)) and sh(te(r)) > sh(te(rb)) and mdd(T) >= mdd(TB) and ne >= 2 and p >= .8)
    return ok, dict(sh=sh(T), shb=sh(TB), tr=sh(tr(r)), trb=sh(tr(rb)), te=sh(te(r)), teb=sh(te(rb)),
                    dd=mdd(T), ddb=mdd(TB), ne=ne, p=p)


def main():
    D = load()
    idx = D['NQ'].index
    c = {k: D[k].close for k in ('NQ', 'ES', 'Y')}
    r = {'NQ': np.log(c['NQ']).diff(), 'ES': np.log(c['ES']).diff(), 'Y': c['Y'].diff() * 100}
    print(f"data {idx[0].date()} .. {idx[-1].date()}  n={len(idx)}")

    # ---- pricing
    PR, SP, BETA = {}, {}, {}
    for X, (A, B) in {'NQ': ('ES', 'Y'), 'ES': ('NQ', 'Y'), 'Y': ('NQ', 'ES')}.items():
        fit, b1, b2 = roll_fit(r[X], r[A], r[B])
        st = fit.first_valid_index()
        f, e = fit[st:].fillna(0), (r[X] - fit)[st:].fillna(0)
        if X == 'Y':
            PR[X] = c[X][st] + f.cumsum() / 100; SP[X] = c[X][st] + e.cumsum() / 100
        else:
            PR[X] = c[X][st] * np.exp(f.cumsum()); SP[X] = 100 * np.exp(e.cumsum())
        PR[X] = PR[X].reindex(idx); SP[X] = SP[X].reindex(idx)
        BETA[X] = pd.DataFrame({'b_' + A: b1, 'b_' + B: b2, 'fit': fit, 'act': r[X]})
    print('\n=== pricing: rolling 252d betas (era means) and R2 of fitted vs actual ===')
    eras = [('1986-99', '1986-01-01', '1999-12-31'), ('2000-09', '2000-01-01', '2009-12-31'), ('2010-17', '2010-01-01', '2017-12-31'),
            ('2018', '2018-01-01', '2018-12-31')] + E3
    for X in BETA:
        Bx = BETA[X]
        line = []
        for e, a, b in eras:
            z = sl(Bx, a, b).dropna()
            if len(z) < 50: continue
            r2 = np.corrcoef(z.fit, z.act)[0, 1] ** 2
            cols = [k for k in z.columns if k.startswith('b_')]
            line.append(f"{e}: " + ' '.join(f"{k[2:]} {z[k].mean():+.3g}" for k in cols) + f" R2 {r2:.2f}")
        print(f"  {X} on others | " + ' | '.join(line))
    print('  (NQ/ES betas: log-return per log-return; Y betas: per bp of 10y; Y on stocks: bp per 1.0 log-return)')

    # ---- vectors over all 9 lines
    V = {}
    for X in ('NQ', 'ES', 'Y'):
        V['raw_' + X] = vec(D[X])
        V['pr_' + X] = vec(close_bars(PR[X]))
        V['sp_' + X] = vec(close_bars(SP[X]))
    print('\n=== current state of the 9 vectors (last bar %s) ===' % idx[-1].date())
    for k, (reg, lv, flips, ix) in V.items():
        last = ix[flips[-1][0]].date() if flips else None
        nm = {'raw': 'raw', 'pr': 'priced (fair line)', 'sp': 'spread (rich/cheap)'}[k.split('_')[0]]
        print(f"  {k.split('_')[1]:3s} {nm:20s} {'BULL' if reg.iloc[-1] == 1 else 'BEAR'} since {last}  flips/yr {len(flips) / (len(ix) / 252):.1f}")

    # ---- yield agreement (regime-aware)
    res, TR = {}, {}
    for X, O in (('NQ', 'ES'), ('ES', 'NQ')):
        cs = np.sign(r[X].rolling(63).corr(r['Y']).shift(1)).fillna(0)
        own, oth, yl = V['raw_' + X][0], V['raw_' + O][0], V['raw_Y'][0]
        prc, spr = V['pr_' + X][0], V['sp_' + X][0]
        for side, sn in ((1, 'LONG'), (-1, 'SHORT')):
            books = {}
            pb, tb = positions(own, own, side)
            books['BASE'] = (pb, tb)
            books['PRICED'] = positions(prc, prc, side)
            g3 = (oth == side) & ((yl * cs) == side)
            books['ALL3'] = positions(own, own, side, gate=g3)
            books['RV'] = positions(own, own, side, gate=(spr == side))
            R = {k: pnl(p, c[X], D['dff'], X) for k, (p, t) in books.items()}
            print(f"\n=== {X} {sn} (index points per contract, carry + {COST[X]} pt/RT) ===")
            for k, (p, t) in books.items():
                T = tr_pts(t, c[X], D['dff'], X, side); TR[(X, sn, k)] = T
                h = T[(T.entry >= '1986-01-01') & (T.entry < '2018-01-01')]; m = T[T.entry >= '2018-01-01']
                tt = m.pts.mean() / (m.pts.std() / np.sqrt(len(m))) if len(m) > 2 else np.nan
                rr = R[k]
                print(f"  {k:7s} 2018-26 trades {len(m):3d} pts/trade {m.pts.mean():+8.1f} (t {tt:+.1f}) win {(m.pts > 0).mean():.0%} | "
                      f"Sharpe {sh(rr[rr.index >= '2018-01-01']):.2f} maxDD {mdd(rr[rr.index >= '2018-01-01']):8.0f} | "
                      + ' '.join(f"{e} {sl(rr, a, b).sum():+7.0f}" for e, a, b in E3)
                      + f" | hist 86-17: {len(h)} tr {h.pts.mean():+.1f}/tr Sharpe {sh(sl(rr, '1987-01-01', '2017-12-31')):.2f}")
            for k in ('PRICED', 'ALL3', 'RV'):
                ok, s = evaluate(R[k], R['BASE'])
                res[(X, sn, k)] = (ok, s)
                print(f"  {k} vs BASE: Sharpe {s['sh']:.2f} vs {s['shb']:.2f} (train {s['tr']:.2f} vs {s['trb']:.2f}, test {s['te']:.2f} vs {s['teb']:.2f}), "
                      f"DD {s['dd']:.0f} vs {s['ddb']:.0f}, eras {s['ne']}/3, P {s['p']:.0%} -> {'PASS' if ok else 'fail'}")
            res[(X, sn, 'R')] = pd.DataFrame(R)
    print('\nPASSES:', [k for k, v in res.items() if isinstance(v, tuple) and v[0]] or 'none')
    pickle.dump({'res': res, 'TR': TR, 'BETA': BETA, 'PR': PR, 'SP': SP}, open(OUT, 'wb'))


if __name__ == '__main__':
    main()
