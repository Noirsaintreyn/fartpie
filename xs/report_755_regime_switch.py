"""Report 755 (IDEOLOGY 755): regime switch between pullback (HTF rejection) and breakout entries. Declared before results."""
import os, sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import clean
from report_718_intraday_learner import mstats
from report_740_afml_lc import wbook, verdict, ec, E3

PAIRS = [('15m', '1h'), ('15m', '4h'), ('1h', '4h'), ('1h', 'D'), ('4h', 'D')]
READS = ('TREND', 'DISP', 'MEM')
HALF = {'train 19-21': lambda y: (y >= 2019) & (y <= 2021), 'test 18+22+': lambda y: (y == 2018) | (y >= 2022)}
ERAS = [('2018', 2018, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)]


def naive(ix):
    ix = pd.DatetimeIndex(pd.to_datetime(ix)); return ix.tz_localize(None) if ix.tz is not None else ix


def daily_reads(RAW, names):
    spy = clean(RAW['SPY']).close; spy.index = naive(spy.index).normalize()
    er = (spy - spy.shift(63)).abs() / spy.diff().abs().rolling(63).sum()
    trend = (er > er.rolling(252).median()).astype(float).where(er.rolling(252).median().notna())
    C = {}
    for tk in names:
        if tk in RAW:
            q = clean(RAW[tk]).close; q.index = naive(q.index).normalize(); C[tk] = q[~q.index.duplicated()]
    C = pd.DataFrame(C).reindex(spy.index)
    r21 = C / C.shift(21) - 1
    disp = r21.std(axis=1).where(r21.notna().sum(axis=1) >= 30)
    dtr = (disp < disp.rolling(252).median()).astype(float).where(disp.rolling(252).median().notna())
    return pd.DataFrame({'TREND': trend, 'DISP': dtr, 'ER': er, 'DSP': disp})


def prior(s, ts):
    """value at the last date strictly before each timestamp's date"""
    ix = s.index.values; k = np.searchsorted(ix, pd.DatetimeIndex(ts).normalize().values, side='left') - 1
    out = np.where(k >= 0, s.values[np.clip(k, 0, None)], np.nan); return out


def mem_read(Q, rej, brk, w=100, minn=30):
    t = Q.t.values.astype('datetime64[ns]'); out = {}
    for nm, m in (('REJ', rej), ('BRK', brk)):
        x = Q[m].sort_values('exit'); ex = x.exit.values.astype('datetime64[ns]'); cs = np.r_[0, np.cumsum(x.net.values)]
        k = np.searchsorted(ex, t, side='left'); n = np.minimum(k, w)
        out[nm] = np.where(n >= minn, (cs[k] - cs[np.maximum(k - n, 0)]) / np.maximum(n, 1), np.nan)
    return np.where(np.isnan(out['REJ']) | np.isnan(out['BRK']), np.nan, (out['BRK'] > out['REJ']).astype(float))


if __name__ == '__main__':
    A = pd.read_pickle(SP + 's749.pkl'); A['t'] = pd.to_datetime(A.t); A['exit'] = pd.to_datetime(A.exit)
    RAW = pd.read_pickle(SP + 'daily660.pkl')
    DR = daily_reads(RAW, sorted(A.tk.unique()))
    print('755 regime reads: share of days in the TREND regime by year (rest = rotation)')
    y = DR[DR.index.year >= 2018]
    print('  ' + ' '.join(f"{yr}: TREND {g.TREND.mean():.0%} DISP {g.DISP.mean():.0%}" + ' |' for yr, g in y.groupby(y.index.year)))
    print(f"  agreement TREND vs DISP (2018+): {(y.TREND == y.DISP).mean():.0%}")
    for rd in ('TREND', 'DISP'):
        A[rd] = prior(DR[rd].dropna(), A.t.values)
    SAVE, PASSES = {}, []
    for ltf, h in PAIRS:
        Q = A[A.tf == ltf].copy(); yr = Q.t.dt.year
        rej = Q[f'RJ_{h}'].astype(bool); al = Q[f'AL_{h}'].astype(bool); brk = al & ~rej
        Q['MEM'] = mem_read(Q, rej, brk)
        print(f"\n===== {ltf} | {h}: flips {len(Q)}, ALIGNED {al.sum()}, REJ {rej.sum()}, BRK {brk.sum()} =====")
        print('  MEM trend share of aligned flips by year: ' + ' '.join(f"{k} {v:.0%}" for k, v in Q[al].groupby(yr[al]).MEM.mean().items()))
        mech = {}
        for rd in READS:
            tr = Q[rd]
            line = []
            for en, a, b in ERAS:
                e = (yr >= a) & (yr <= b); cells = []
                for rg, rn in ((1.0, 'trend'), (0.0, 'rot')):
                    m = e & (tr == rg); dr = Q[m & rej].net.mean() - Q[m & brk].net.mean()
                    cells.append(f"{rn} {dr:+.2%} (n {int((m & rej).sum())})")
                line.append(f"{en}: " + ', '.join(cells))
            ok = True; hs = []
            for hn, f in HALF.items():
                hm = f(yr); d_t = Q[hm & (tr == 1) & rej].net.mean() - Q[hm & (tr == 1) & brk].net.mean()
                d_r = Q[hm & (tr == 0) & rej].net.mean() - Q[hm & (tr == 0) & brk].net.mean()
                ok &= bool(d_r > d_t); hs.append(f"{hn} rot {d_r:+.2%} vs trend {d_t:+.2%}")
            mech[rd] = ok
            print(f"  {rd:5s} REJ - BRK per trade | " + ' | '.join(line))
            print(f"        MECHANISM ({'; '.join(hs)}) -> {'holds' if ok else 'fails'}")
        bd = pd.bdate_range(Q.t.min().normalize(), Q.exit.max().normalize())
        R = {}
        R['ALL'], na = wbook(Q, 'net', bd, rng=np.random.default_rng(1))
        R['ALIGNED'], nal = wbook(Q[al], 'net', bd, rng=np.random.default_rng(1))
        R['REJ'], nrj = wbook(Q[rej], 'net', bd, rng=np.random.default_rng(1))
        R['BRK'], nbk = wbook(Q[brk], 'net', bd, rng=np.random.default_rng(1))
        N = {'ALL': na, 'ALIGNED': nal, 'REJ': nrj, 'BRK': nbk}
        for rd in READS:
            tr = Q[rd]
            hard = (brk & (tr == 1)) | (rej & (tr == 0)) | (al & tr.isna())
            soft = al & ~(rej & (tr == 1))
            R[f'HARD_{rd}'], N[f'HARD_{rd}'] = wbook(Q[hard], 'net', bd, rng=np.random.default_rng(1))
            R[f'SOFT_{rd}'], N[f'SOFT_{rd}'] = wbook(Q[soft], 'net', bd, rng=np.random.default_rng(1))
        for k, r in R.items():
            c = mstats(r)
            tag = ''
            if k.startswith(('HARD', 'SOFT')):
                rd = k.split('_')[1]; ok, ne, p = verdict(r, R['ALIGNED'], bd); ps = ok and mech[rd]
                tag = f" | vs ALIGNED eras {ne}/3, P {p:.0%}, mech {'Y' if mech[rd] else 'N'} -> {'PASS' if ps else 'fail'}"
                if ps: PASSES.append((ltf, h, k))
            print(f"  {k:11s} trades {N[k]:5d} | CAGR {c[1]:+6.1%} Sharpe {c[0]:.2f} maxDD {c[2]:6.1%} | " + ' '.join(f"{e} {ec(r, a, b):+6.1%}" for e, (a, b) in E3) + tag, flush=True)
        SAVE[f'{ltf}|{h}'] = pd.DataFrame(R)
    print('\n755 PASSES:', PASSES or 'none')
    pd.to_pickle({'books': SAVE, 'reads': DR}, SP + 'r755.pkl')
