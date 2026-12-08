"""Report 647 (Dec 7 2026, Rey: test speed of tape / volume AFTER the flip). DECLARED BEFORE RESULTS.
Idea: the flip bar says little (643, 646); what the tape does in the bar right AFTER the flip should say whether the break is accepted. Speed = volume rate (bar volume vs trailing-20-bar median) and price speed (range/ATR, close-to-close move/ATR) of the confirmation bar (bar i+1, flip bar = i). Everything known at the close of i+1, so the trade is entered at the OPEN of i+2 (one bar later than the live signal) and only if the vector is still bull at the close of i+1.
Features (bar i+1): V1 volume/median20; SP1 range/ATR; DIR1 (close[i+1]-close[i])/ATR; VFADE V1 / flip-bar volume ratio. Outcome: net return of the vector-only exit (next open after first close reg!=1, 3bp), false% = vector exits before +1 ATR above close[i+1].
Part A equities: 33 names, 5m/15m/1h (4h/1D too thin). Terciles cut on TRAIN 2019-21; top minus bottom tercile, train | test (2018+2022+), month-clustered t on test, and the same difference stratified within terciles of flip stretch EXT (643 confound). Baselines: all survivors entering at i+2.  PASS = same sign train/test on 15m AND 1h, |t_test|>=2 on one, EXT-stratified same sign. 4 features x 3 TFs: |t|<3 is a Lead at best.
Part B NQ (real tape, 1-min MNQ n_trades + aggressor volume, Dec 2024-Nov 2025, ONE year, no split): 15m flips of the NQ vector, features of bar i+1: TR1 trades-count / median20, IMB1 signed volume / volume (buyer aggression), SIZE1 contracts per trade; points per contract, terciles, descriptive only (n small)."""
import os, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
exec(open('xs/report_636_ladder_promotion.py').read().split("if __name__")[0])
FE = ['V1', 'SP1', 'DIR1', 'VFADE']
def ev(R, tfs, extra=None, pts=False):
    rows = []
    for tf in tfs:
        B = R[tf]; reg = B.reg.values; op = B.open.values; hi = B.high.values; cl = B.close.values; lv = B.lv.values; a = B.a.values; vo = B.volume.values.astype(float); st = B.start.values; n = len(B)
        vm = pd.Series(vo).rolling(20).median().shift(1).values
        X = None if extra is None else extra[tf]
        for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
            if i < 30 or i + 4 >= n or not a[i] > 0 or not vm[i] > 0 or reg[i + 1] != 1: continue
            e = op[i + 2]; x = None; hit = 0; tgt = cl[i + 1] + a[i]
            for j in range(i + 2, n):
                if hi[j] >= tgt and reg[j] == 1: hit = 1
                if reg[j] != 1: x = op[j + 1] if j + 1 < n else None; break
            if x is None: continue
            r = dict(tf=tf, t=pd.Timestamp(st[i]), ret=(x - e) if pts else (x / e - 1) - .0003, false=1 - hit, EXT=(cl[i] - lv[i]) / a[i], V1=vo[i + 1] / vm[i], SP1=(hi[i + 1] - B.low.values[i + 1]) / a[i], DIR1=(cl[i + 1] - cl[i]) / a[i], VFADE=vo[i + 1] / max(vo[i], 1))
            if X is not None: r.update({k: v[i + 1] for k, v in X.items()})
            rows.append(r)
    return rows
def tcl(A, B, col='ret'):
    if len(A) < 30 or len(B) < 30: return np.nan
    m1, m0 = A[col].mean(), B[col].mean(); g = pd.concat([A.assign(s=1), B.assign(s=-1)]).groupby('mon').apply(lambda x: pd.Series(dict(a=(x.s == 1).sum(), b=(x.s == -1).sum(), sa=(x[col][x.s == 1] - m1).sum(), sb=(x[col][x.s == -1] - m0).sum())))
    se = np.sqrt(((g.sa / len(A) - g.sb / len(B)) ** 2).sum()); return (m1 - m0) / se if se > 0 else np.nan
if __name__ == '__main__':
    rows = []
    for tk in sorted(f[:-8] for f in os.listdir(SP + 'lse_5m') if f.endswith('.parquet')):
        try: rows += [dict(d, tk=tk) for d in ev(frames(tk), ('5m', '15m', '1h'))]
        except Exception as e: print('skip', tk, e)
    E = pd.DataFrame(rows); E.to_pickle(SP + 'e647.pkl'); yr = E.t.dt.year; E['split'] = np.where((yr >= 2019) & (yr <= 2021), 'train', 'test'); E['mon'] = E.t.dt.to_period('M')
    print('PART A  survivors entering at i+2: ' + ' | '.join(f'{tf} n {int((E.tf==tf).sum())} {E[E.tf==tf].ret.mean()*1e4:+.1f}bp false {E[E.tf==tf].false.mean()*100:.0f}%' for tf in ('5m', '15m', '1h')))
    ok = {}
    for f in FE:
        print(f'\n== {f}: top minus bottom tercile (cuts from train); net bp | false pp ; train | test [t test] | strat-by-EXT test bp')
        for tf in ('5m', '15m', '1h'):
            S = E[E.tf == tf]; q = S[S.split == 'train'][f].quantile([1 / 3, 2 / 3]).values; res = {}; cells = []
            for sp in ('train', 'test'):
                z = S[S.split == sp]; A = z[z[f] >= q[1]]; B = z[z[f] <= q[0]]; d = (A.ret.mean() - B.ret.mean()) * 1e4; fp = (A.false.mean() - B.false.mean()) * 100; t = tcl(A, B); res[sp] = (d, fp, t); cells.append(f'{d:+6.1f}bp {fp:+5.1f}pp' + (f' [{t:+.1f}]' if sp == 'test' else ''))
            qe = S.EXT.quantile([1 / 3, 2 / 3]).values; z = S[S.split == 'test']; ds = []
            for lo_, hi_ in ((-9, qe[0]), (qe[0], qe[1]), (qe[1], 99)):
                y = z[(z.EXT > lo_) & (z.EXT <= hi_)]; A = y[y[f] >= q[1]]; B = y[y[f] <= q[0]]
                if len(A) >= 20 and len(B) >= 20: ds.append((A.ret.mean() - B.ret.mean()) * 1e4)
            s = np.mean(ds) if len(ds) == 3 else np.nan; ok[(f, tf)] = (res, s)
            print(f'  {tf:3s} train {cells[0]:>20s} | test {cells[1]:>26s} | strat {s:+6.1f}bp')
    print('\n== PASS? (same sign train/test on 15m and 1h, |t_test|>=2 on one, strat same sign)')
    for f in FE:
        g = True; t2 = False
        for tf in ('15m', '1h'):
            r, s = ok[(f, tf)]
            if np.sign(r['train'][0]) != np.sign(r['test'][0]) or np.sign(s) != np.sign(r['test'][0]): g = False
            if abs(r['test'][2]) >= 2: t2 = True
        print(f'  {f:6s} {"PASS" if g and t2 else "no"}')
    # PART B NQ tape
    try:
        import vector_pine
        from report_636 import x  # noqa
    except Exception: pass
    try:
        m = pd.read_parquet('/mnt/user-data/uploads/fartpie/mnq_orderflow_1min.parquet'); m['dt'] = pd.to_datetime(m.datetime, utc=True).dt.tz_convert(ET).dt.tz_localize(None); mm = m.dt.dt.hour * 60 + m.dt.dt.minute
        m = m[(mm >= 570) & (mm < 960)].set_index('dt').sort_index(); m['vol'] = m.buy_vol + m.sell_vol
        nq = pd.read_parquet('/home/claude/nqdrive/nq5_drive_et.parquet'); nq['dt'] = pd.to_datetime(nq.dt); k = nq.dt.dt.hour * 60 + nq.dt.dt.minute
        d5 = nq[(k >= 570) & (k < 960)].sort_values('dt').drop_duplicates('dt').set_index('dt')[['open', 'high', 'low', 'close', 'volume']]
        d5 = d5[d5.index >= pd.Timestamp('2024-06-01')]  # warm-up for the vector
        b = d5.resample('15min', origin='start_day', offset='9h30min', label='left', closed='left').agg(AG).dropna(subset=['close']).copy()
        from vector_pine import run_state_machine; regs, lv, a, _ = run_state_machine(b[['high', 'low', 'close']]); b['reg'] = np.asarray(regs); b['lv'] = np.asarray(lv, float); b['a'] = np.asarray(a, float)
        T = m.resample('15min', origin='start_day', offset='9h30min', label='left', closed='left').agg(dict(n_trades='sum', signed_vol='sum', vol='sum')); T = T.reindex(b.index)
        b['st'] = b.index; b['end'] = b.index + pd.Timedelta(minutes=15); R = {'15m': b.reset_index().rename(columns={'dt': 'start'})}
        tn = T.n_trades.values; tm = pd.Series(tn).rolling(20).median().shift(1).values
        extra = {'15m': dict(TR1=tn / tm, IMB1=(T.signed_vol / T.vol.replace(0, np.nan)).values, SIZE1=(T.vol / T.n_trades.replace(0, np.nan)).values)}
        R['15m'] = R['15m'].rename(columns={'index': 'start'}); R['15m']['start'] = b.index
        rows = ev(R, ('15m',), extra, pts=True); Q = pd.DataFrame(rows); Q = Q[Q.t >= pd.Timestamp('2024-12-19')].dropna(subset=['TR1', 'IMB1', 'SIZE1'])
        print(f'\nPART B NQ 15m flips with tape data (Dec 2024-Nov 2025), n {len(Q)}, mean {Q.ret.mean():+.1f}pt false {Q.false.mean()*100:.0f}% (entering at i+2, points per contract, one year, descriptive)')
        for f in ('TR1', 'IMB1', 'SIZE1', 'V1', 'DIR1'):
            if len(Q) < 60: break
            q = Q[f].quantile([1 / 3, 2 / 3]).values; lo_ = Q[Q[f] <= q[0]]; hi_ = Q[Q[f] >= q[1]]
            print(f'  {f:5s} bottom tercile {lo_.ret.mean():+7.1f}pt false {lo_.false.mean()*100:3.0f}% (n {len(lo_)}) | top {hi_.ret.mean():+7.1f}pt false {hi_.false.mean()*100:3.0f}% (n {len(hi_)})')
    except Exception as e: print('PART B failed', repr(e)[:200])
