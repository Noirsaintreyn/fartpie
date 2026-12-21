"""808c: S4 4h fake breakdown re-run with RTH 4h bars in New York time (lib808.bars4h fixed Dec 20)."""
import numpy as np, pandas as pd
src = open('xs/report_808_standalone.py').read(); exec(src[:src.index("# ============================================================ LC")])
print('=' * 20, 'LARGE CAPS (54 names, 6 slots, 10bp) - S4 only, fixed 4h bars', '=' * 20)
LCd = L.load_lc(); calL = SPY.index[(SPY.index >= '2017-01-03')]; namesL = sorted(LCd); colL = {t: i for i, t in enumerate(namesL)}
CLL = np.column_stack([LCd[t].close.reindex(calL).values for t in namesL]); stL = '2019-08-13'
RL = pd.DataFrame(CLL, index=calL, columns=namesL).pct_change(); ewL = RL.mean(axis=1)[stL:]
row('EW 54 buy & hold', ewL, ERA3)
LC4 = {t: L.bars4h(t) for t in namesL}
for nm, v in (('S4 4h fake breakdown', False), ('   4h vector wick (info)', True)):
    s, n = L.slot_book(trades_4h(LC4, calL, colL, stL, v), calL, CLL, 6, .001); s = s[stL:]; row(nm, s, ERA3, f"{n} trades | {verdict(s, ewL, ERA3)}")
for tk, ser in (('SPY', SPY), ('QQQ', QQQ)):
    q = PX[tk].copy(); q = q[q.index >= '1999-01-01']; calI = q.index; CLI = q.close.values[:, None]; bh = ser.pct_change().reindex(calI)['2000':]
    if tk == 'SPY': g = L.bars4h('SPY')
    else:
        import glob
        z = pd.read_parquet(sorted(glob.glob(f'/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/{tk}_5m_*.parquet'))[-1])
        z['datetime'] = pd.to_datetime(z['datetime'], utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None); z = z.drop_duplicates('datetime').set_index('datetime').sort_index()
        z = z[(z.index.time >= pd.Timestamp('09:30').time()) & (z.index.time < pd.Timestamp('16:00').time()) & (z.volume > 0)]
        key = z.index.normalize() + pd.to_timedelta(np.where(z.index.time < pd.Timestamp('13:30').time(), 13.5, 16.0), unit='h')
        g = z.groupby(key).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), volume=('volume', 'sum'))
    st4 = str(g.index.min().date()); bh4 = bh[st4:]; print(f'  {tk} (4h bars {st4} -> {g.index.max():%Y-%m-%d}, {len(g)} bars)')
    for nm, v in (('S4 4h fake breakdown (2018+)', False), ('   4h vector wick (info)', True)):
        s, n = L.slot_book(trades_4h({tk: g}, calI, {tk: 0}, st4, v), calI, CLI, 1, .0005); s = s[st4:]
        row(nm, s, ERA3, f"{n} trades (B&H same window Sh {L.stats(bh4)['sh']:.2f}) | {verdict(s, bh4, ERA3)}")
