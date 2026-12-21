"""808: seven standalone strategies on LC (54 large caps), SC (sub-$5), IX (SPY/QQQ since 2000). Declared in IDEOLOGY.md before results."""
import sys, numpy as np, pandas as pd, pickle, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
import lib808 as L
from vector_pine import run_state_machine
OUT = {}
PX = L.load_px805(); SPY, QQQ = PX['SPY'].close, PX['QQQ'].close
ERA3 = [('19-21', '2019', '2021'), ('22-23', '2022', '2023'), ('24-26', '2024', '2026')]
ERA7 = [('00-02', '2000', '2002'), ('03-07', '2003', '2007'), ('08-09', '2008', '2009'), ('10-19', '2010', '2019'), ('20-21', '2020', '2021'), ('22-23', '2022', '2023'), ('24-26', '2024', '2026')]
def row(nm, s, eras, extra=''):
    a = L.stats(s); ee = [L.stats(s[x:y])['sh'] for _, x, y in eras]
    print(f"  {nm:34s} Sh {a['sh']:5.2f} | CAGR {a['cagr']:+6.1%} | DD {a['dd']:6.1%} | " + ' '.join(f"{e} {v:5.2f}" for (e, _, _), v in zip(eras, ee)) + (f" | {extra}" if extra else ''))
    return a, ee
def verdict(s, bh, eras):
    a, b = L.stats(s), L.stats(bh); w = sum(L.stats(s[x:y])['sh'] > L.stats(bh[x:y])['sh'] for _, x, y in eras)
    need = 2 if len(eras) == 3 else 4
    return f"beats B&H Sharpe {w}/{len(eras)} eras, DD {'no worse' if a['dd'] >= b['dd'] - 1e-9 else 'WORSE'} -> {'YES' if w >= need and a['dd'] >= b['dd'] - 1e-9 else 'no'}"
def trades_daily(fn, data, cal, cols, start):
    T = []
    for tk, q in data.items():
        if tk not in cols: continue
        pos = cal.get_indexer(q.index); c = q.close.values
        for e, x, rk in fn(q):
            if pos[e] < 0 or pos[x] < 0 or q.index[e] < pd.Timestamp(start): continue
            T.append((cols[tk], pos[e], c[e], pos[x], c[x], rk))
    return T
def trades_4h(data4, cal, cols, start, vector=False):
    T = []
    for tk, g in data4.items():
        if g is None or tk not in cols: continue
        d = cal.get_indexer(g.index.normalize()); c = g.close.values
        for e, x, rk in L.s_fake4h(g, vector):
            if d[e] < 0 or d[x] < 0 or g.index[e] < pd.Timestamp(start): continue
            T.append((cols[tk], d[e], c[e], d[x], c[x], rk))
    return T
STRATS = [('S1 Gann swings', L.s_gann_swing), ('S2 Gann angles', L.s_gann_angle), ('S3 Turtle (55/20, 2N)', L.s_turtle),
          ('   Turtle S1 20/10 (info)', lambda q: L.s_turtle(q, 20, 10)), ('S5 ADX(14)', L.s_adx)]

# ============================================================ LC
print('=' * 30, 'LARGE CAPS (54 names, 6 slots, 10bp)', '=' * 30)
LCd = L.load_lc(); calL = SPY.index[(SPY.index >= '2017-01-03')]; namesL = sorted(LCd); colL = {t: i for i, t in enumerate(namesL)}
CLL = np.column_stack([LCd[t].close.reindex(calL).values for t in namesL]); stL = '2019-08-13'
RL = pd.DataFrame(CLL, index=calL, columns=namesL).pct_change()
ewL = RL.mean(1)[stL:]; spyL = SPY.pct_change().reindex(calL)[stL:]
print('  comparators:'); row('EW 54 buy & hold', ewL, ERA3); row('SPY buy & hold', spyL, ERA3); print('  (vector live book, 804 MTM: Sh 1.54 | CAGR +33.7% | DD -19.1%)')
for nm, fn in STRATS:
    s, n = L.slot_book(trades_daily(fn, LCd, calL, colL, stL), calL, CLL, 6, .001); s = s[stL:]; OUT[('LC', nm)] = s
    row(nm, s, ERA3, f"{n} trades | {verdict(s, ewL, ERA3)}")
LC4 = {t: L.bars4h(t) for t in namesL}
for nm, v in (('S4 4h fake breakdown', False), ('   4h vector wick (info)', True)):
    s, n = L.slot_book(trades_4h(LC4, calL, colL, stL, v), calL, CLL, 6, .001); s = s[stL:]; OUT[('LC', nm)] = s
    row(nm, s, ERA3, f"{n} trades | {verdict(s, ewL, ERA3)}")

# ============================================================ SC
print('\n' + '=' * 30, 'SUB-$5 (738-name file, eligible < $5 & $vol >= $500k, 8 slots, 40bp)', '=' * 30)
SCd = L.load_sc(); calS = SPY.index[(SPY.index >= '2017-06-01')]; namesS = sorted(SCd); colS = {t: i for i, t in enumerate(namesS)}
CLS = np.column_stack([SCd[t].close.reindex(calS).values for t in namesS]); DVS = np.column_stack([SCd[t].dv.reindex(calS).values for t in namesS])
ELS = (CLS < 5) & (DVS >= 5e5); stS = '2019-01-02'
RS = pd.DataFrame(CLS, index=calS, columns=namesS).pct_change().clip(-.9, 3)
elS = pd.DataFrame(ELS, index=calS, columns=namesS).shift(1).fillna(False)
ewS = RS.where(elS).mean(1)[stS:]
print('  comparators:'); row('EW eligible sub-$5 (daily)', ewS, ERA3); print('  (sub-$5 vector book, 772: CAGR +37.0% | DD -47.8%, 149 trades, booked at exit)')
for nm, fn in STRATS:
    s, n = L.slot_book(trades_daily(fn, SCd, calS, colS, stS), calS, CLS, 8, .004, elig=ELS); s = s[stS:]; OUT[('SC', nm)] = s
    row(nm, s, ERA3, f"{n} trades | {verdict(s, ewS, ERA3)}")
print('  S4 4h fake breakdown: not testable (no intraday bars for sub-$5 names)')

# ============================================================ IX
print('\n' + '=' * 30, 'SPY / QQQ (100% in or out, 5bp)', '=' * 30)
for tk, ser in (('SPY', SPY), ('QQQ', QQQ)):
    q = PX[tk].copy(); q = q[q.index >= '1999-01-01']; calI = q.index; CLI = q.close.values[:, None]; bh = ser.pct_change().reindex(calI)['2000':]
    print(f'  {tk}'); row(f'{tk} buy & hold', bh, ERA7)
    for nm, fn in STRATS:
        s, n = L.slot_book(trades_daily(fn, {tk: q}, calI, {tk: 0}, '2000-01-03'), calI, CLI, 1, .0005); s = s['2000':]; OUT[(tk, nm)] = s
        row(nm, s, ERA7, f"{n} trades | {verdict(s, bh, ERA7)}")
    g = L.bars4h(tk) if tk == 'SPY' else None
    if g is None:
        import glob
        f = sorted(glob.glob(f'/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/{tk}_5m_*.parquet'))
        if f:
            z = pd.read_parquet(f[-1]); z['datetime'] = pd.to_datetime(z['datetime']); z = z.set_index('datetime').sort_index()
            z = z[(z.index.time >= pd.Timestamp('09:30').time()) & (z.index.time < pd.Timestamp('16:00').time())]
            key = z.index.normalize() + pd.to_timedelta(np.where(z.index.time < pd.Timestamp('13:30').time(), 13.5, 16.0), unit='h')
            g = z.groupby(key).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), volume=('volume', 'sum'))
    if g is not None:
        st4 = str(g.index.min().date()); bh4 = bh[st4:]
        for nm, v in (('S4 4h fake breakdown (2018+)', False), ('   4h vector wick (info)', True)):
            s, n = L.slot_book(trades_4h({tk: g}, calI, {tk: 0}, st4, v), calI, CLI, 1, .0005); s = s[st4:]; OUT[(tk, nm)] = s
            row(nm, s, ERA3, f"{n} trades (B&H same window Sh {L.stats(bh4)['sh']:.2f}) | {verdict(s, bh4, ERA3)}")
pickle.dump(OUT, open('/home/claude/data808/r808_part1.pkl', 'wb'))
print('\npart 1 done')
