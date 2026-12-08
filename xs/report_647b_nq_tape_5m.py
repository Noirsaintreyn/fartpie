"""647b (declared before results): Part B of 647 had only 53 NQ 15m flips. Repeat on NQ 5m flips (real tape: 1-min MNQ n_trades, aggressor imbalance, contracts/trade aggregated to 5m), Dec 2024-Nov 2025, entering at i+2 after the confirmation bar, points per contract, terciles, descriptive (one year, no split)."""
import sys; sys.path.insert(0, 'xs'); exec(open('xs/report_647_tape_speed_after_flip.py').read().split("\nif __name__ == '__main__':")[0])
from vector_pine import run_state_machine
m = pd.read_parquet('/mnt/user-data/uploads/fartpie/mnq_orderflow_1min.parquet'); m['dt'] = pd.to_datetime(m.datetime, utc=True).dt.tz_convert(ET).dt.tz_localize(None); mm = m.dt.dt.hour * 60 + m.dt.dt.minute
m = m[(mm >= 570) & (mm < 960)].set_index('dt').sort_index(); m['vol'] = m.buy_vol + m.sell_vol
nq = pd.read_parquet('/home/claude/nqdrive/nq5_drive_et.parquet'); nq['dt'] = pd.to_datetime(nq.dt); k = nq.dt.dt.hour * 60 + nq.dt.dt.minute
b = nq[(k >= 570) & (k < 960) & (nq.dt >= '2024-06-01')].sort_values('dt').drop_duplicates('dt').set_index('dt')[['open', 'high', 'low', 'close', 'volume']].copy()
regs, lv, a, _ = run_state_machine(b[['high', 'low', 'close']]); b['reg'] = np.asarray(regs); b['lv'] = np.asarray(lv, float); b['a'] = np.asarray(a, float); b['end'] = b.index + pd.Timedelta(minutes=5)
T = m.resample('5min', origin='start_day', offset='9h30min', label='left', closed='left').agg(dict(n_trades='sum', signed_vol='sum', vol='sum')).reindex(b.index)
tn = T.n_trades.values; tm = pd.Series(tn).rolling(20).median().shift(1).values
extra = {'5m': dict(TR1=tn / tm, IMB1=(T.signed_vol / T.vol.replace(0, np.nan)).values, SIZE1=(T.vol / T.n_trades.replace(0, np.nan)).values)}
bb = b.reset_index().rename(columns={'dt': 'start'}); Q = pd.DataFrame(ev({'5m': bb}, ('5m',), extra, pts=True)); Q = Q[Q.t >= '2024-12-19'].dropna(subset=['TR1', 'IMB1', 'SIZE1'])
print(f'NQ 5m flips with tape, n {len(Q)}, mean {Q.ret.mean():+.2f}pt false {Q.false.mean()*100:.0f}%')
for f in ('TR1', 'IMB1', 'SIZE1', 'V1', 'DIR1'):
    q = Q[f].quantile([1 / 3, 2 / 3]).values; lo_ = Q[Q[f] <= q[0]]; hi_ = Q[Q[f] >= q[1]]
    h1 = Q[Q.t < Q.t.median()]; h2 = Q[Q.t >= Q.t.median()]; d = lambda S: (S[S[f] >= S[f].quantile(2 / 3)].ret.mean() - S[S[f] <= S[f].quantile(1 / 3)].ret.mean())
    print(f'  {f:5s} bottom {lo_.ret.mean():+6.2f}pt false {lo_.false.mean()*100:3.0f}% (n {len(lo_)}) | top {hi_.ret.mean():+6.2f}pt false {hi_.false.mean()*100:3.0f}% (n {len(hi_)}) | top-bottom first half {d(h1):+.2f} second half {d(h2):+.2f}')
