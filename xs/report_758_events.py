"""Report 758 (IDEOLOGY 758): earnings / deal 8-Ks vs the vector state, grade, 1h / 4h context and the options-implied move. Descriptive."""
import os, sys, glob, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import UP, clean
from report_713_dealer_learner import naive, yclose
from report_736_vector_stories import load15, agg
from report_755_regime_switch import daily_reads
from vector_pine import run_state_machine

GEX = '/home/claude/wt_main/live_data/gex/'
ERAS = [('2018', 2018, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)]


def etype(items):
    s = str(items)
    if '2.02' in s: return 'EARN'
    if any(k in s for k in ('1.01', '1.02', '2.01')): return 'DEAL'
    for k, n in (('5.02', 'EXEC'), ('7.01', 'REGFD'), ('8.01', 'OTHER')):
        if k in s: return n
    return None


def grade_frame(RAW, names):
    R = pd.read_pickle(SP + 'r757.pkl')['R'].copy()
    q = clean(RAW['SPY']); q.index = naive(q.index).normalize(); q = q[~q.index.duplicated()]
    R['SPYBULL'] = pd.Series(np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]) == 1, index=q.index).astype(float).reindex(R.index)
    vx = yclose('^VIX'); vx.index = naive(vx.index).normalize(); R['VIXCALM'] = (vx <= vx.rolling(20).mean()).astype(float).reindex(R.index).ffill()
    R['GROWTHOK'] = 1 - R.GROWTH; R['NOINFL'] = 1 - R.INFLRISK
    R['GRADE'] = R[['SPYBULL', 'VIXCALM', 'GROWTHOK', 'NOINFL']].sum(axis=1, min_count=4)
    R['DISP'] = daily_reads(RAW, names)['DISP'].reindex(R.index)
    return R


def tf_state(B):
    reg = np.asarray(run_state_machine(B[['open', 'high', 'low', 'close']].assign(datetime=B.index))[0])
    return reg, B.tend.values.astype('datetime64[ns]')


if __name__ == '__main__':
    files = {os.path.basename(f).split('_15m_')[0]: f for f in sorted(glob.glob(UP + 'lse_ohlcv_cache/*_15m_*.parquet'))}
    names = sorted(set(pd.read_pickle(SP + 'a720.pkl').tk))
    RAW = pd.read_pickle(SP + 'daily660.pkl'); R = grade_frame(RAW, names)
    K = pd.read_pickle(SP + 'all8k693.pkl'); K = K[K.tk.isin(names)].copy()
    K['tau'] = pd.to_datetime(K.acc, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None); K = K[K.tau >= '2018-01-01']
    K['etype'] = K['items'].map(etype); K = K[K.etype.notna()]
    IV = {}
    for f in glob.glob(GEX + '*.csv'):
        z = pd.read_csv(f, parse_dates=['date']).set_index('date').sort_index(); z.index = naive(z.index).normalize(); IV[os.path.basename(f)[:-4]] = z.atm_iv.where(z.atm_iv > 0).dropna()
    rows = []
    for tk, g in K.groupby('tk'):
        if tk not in files: continue
        H = load15(files[tk]); m = H.index.hour * 60 + H.index.minute; Rb = H[(m >= 570) & (m < 960)]
        B15 = agg(Rb, '15m'); r15, e15 = tf_state(B15); r1, e1 = tf_state(agg(Rb, '1h')); r4, e4 = tf_state(agg(Rb, '4h'))
        c15 = B15.close.values
        day = Rb.groupby(Rb.index.normalize()).agg(open=('open', 'first'), close=('close', 'last')); days = day.index
        qd = clean(RAW[tk]) if tk in RAW else None
        if qd is not None:
            qd.index = naive(qd.index).normalize(); qd = qd[~qd.index.duplicated()]
            rD = pd.Series(np.asarray(run_state_machine(qd[['open', 'high', 'low', 'close']].assign(datetime=qd.index))[0]), index=qd.index)
        for _, ev in g.iterrows():
            tau = ev.tau; tod = tau.hour * 60 + tau.minute; d = tau.normalize()
            if tod >= 960:
                i0 = days.searchsorted(d, side='right') - 1; i1 = i0 + 1
            else:
                i0 = days.searchsorted(d, side='left') - 1; i1 = days.searchsorted(d, side='left')
            if i0 < 25 or i1 >= len(days): continue
            D0, D1 = days[i0], days[i1]; dc = np.datetime64(D0 + pd.Timedelta(hours=16), 'ns')
            k15 = np.searchsorted(e15, dc, side='right') - 1; k1 = np.searchsorted(e1, dc, side='right') - 1; k4 = np.searchsorted(e4, dc, side='right') - 1
            if min(k15, k1, k4) < 0: continue
            s15, s1, s4 = int(r15[k15] == 1), int(r1[k1] == 1), int(r4[k4] == 1)
            sD = float(rD.asof(D0) == 1) if qd is not None else np.nan
            c0 = day.close.iloc[i0]; react = day.close.iloc[i1] / c0 - 1; gap = day.open.iloc[i1] / c0 - 1
            hold = stop_open = np.nan
            if s15 == 1 and k15 + 1 < len(r15):
                j = k15 + 1; stop_open = float(r15[j] != 1)
                while j < len(r15) and r15[j] == 1: j += 1
                if j < len(r15): hold = c15[j] / c0 - 1
            eim = ivpre = dliv = np.nan
            if tk in IV:
                s = IV[tk]; pre = s.asof(D0); base = s[(s.index <= days[i0 - 15]) & (s.index >= days[i0 - 25])].median()
                if pd.notna(pre) and pd.notna(base): eim = np.sqrt(max(pre ** 2 - base ** 2, 0) * 30 / 365); ivpre = pre
                post = s.asof(D1)
                if pd.notna(pre) and pd.notna(post) and s.index.min() <= D0: dliv = np.log(post / pre)
            rr = R.asof(D0) if D0 >= R.index.min() else None
            rows.append(dict(tk=tk, etype=ev.etype, items=ev['items'], tau=tau, D0=D0, D1=D1, s15=s15, s1h=s1, s4h=s4, sD=sD, REACT=react, GAP=gap, HOLD=hold, STOPOPEN=stop_open,
                             EIM=eim, IVPRE=ivpre, DLIV=dliv, GRADE=rr.GRADE if rr is not None else np.nan, DISP=rr.DISP if rr is not None else np.nan, INT=rr.INT if rr is not None else np.nan))
        print(f'  {tk} {len(g)}', flush=True)
    E = pd.DataFrame(rows); E.to_pickle(SP + 's758.pkl')
    E['yr'] = E.D0.dt.year; E['gb'] = pd.cut(E.GRADE, [-1, 1, 2, 4], labels=['0-1', '2', '3-4']); E['mtf'] = ((E.s1h == 1) & (E.s4h == 1)).astype(int)
    def st(x, hold=False):
        if len(x) == 0: return 'n 0'
        s = f"react {x.REACT.mean():+.2%} med {x.REACT.median():+.2%} up {(x.REACT > 0).mean():.0%} |move| {x.REACT.abs().mean():.1%}"
        if hold: s += f" | hold-through {x.HOLD.mean():+.2%} (med {x.HOLD.median():+.2%}) stop@open {x.STOPOPEN.mean():.0%}"
        return s + f" (n {len(x)}{' !' if len(x) < 20 else ''})"
    print(f"\n758: {len(E)} events ({', '.join(f'{k} {v}' for k, v in E.etype.value_counts().items())}); 15m bull at decision {E.s15.mean():.0%}")
    OUT = {}
    for et in ('EARN', 'DEAL'):
        X = E[E.etype == et]; B = X[X.s15 == 1]
        print(f"\n=== {et} ===\n  over the 15m vector (bull): {st(B, True)}\n  under it (bear):           {st(X[X.s15 == 0])}")
        print('  over the 15m vector, by GRADE:'); [print(f"    grade {gb}: {st(B[B.gb == gb], True)}") for gb in ('0-1', '2', '3-4')]
        print('  over the 15m vector, 1h + 4h context:'); [print(f"    {lab}: {st(B[B.mtf == v], True)}") for v, lab in ((1, '1h + 4h bull'), (0, 'not both'))]
        print('  over the 15m vector, grade x 1h+4h:')
        for gb in ('0-1', '2', '3-4'):
            for v in (1, 0): print(f"    grade {gb}, {'1h+4h bull' if v else 'not both '}: {st(B[(B.gb == gb) & (B.mtf == v)], True)}")
        print('  over the 15m vector, macro intensity >= 3 vs not:'); [print(f"    {lab}: {st(B[m_], True)}") for lab, m_ in (('INT>=3', B.INT >= 3), ('INT<3', B.INT < 3))]
        print('  over the 15m vector, low vs high dispersion:'); [print(f"    {lab}: {st(B[B.DISP == v], True)}") for v, lab in ((1, 'low disp'), (0, 'high disp'))]
        print('  over the 15m vector, by era:'); [print(f"    {en}: {st(B[(B.yr >= a) & (B.yr <= b)], True)}") for en, a, b in ERAS]
        Xi = X[X.EIM > 0]
        if len(Xi):
            ratio = Xi.REACT.abs() / Xi.EIM
            print(f"  implied event move (n {len(Xi)}): EIM median {Xi.EIM.median():.1%}, realised |react| median {Xi.REACT.abs().median():.1%}; realised/implied median {ratio.median():.2f}; moved MORE than implied {(ratio > 1).mean():.0%}")
            for lab, m_ in (('over 15m', Xi.s15 == 1), ('under 15m', Xi.s15 == 0)):
                z = Xi[m_]; print(f"    {lab}: realised/implied {(z.REACT.abs() / z.EIM).median():.2f}, beat implied {((z.REACT.abs() / z.EIM) > 1).mean():.0%}, react {z.REACT.mean():+.2%} (n {len(z)})")
        for gb in ('0-1', '2', '3-4'):
            for v in (1, 0):
                z = B[(B.gb == gb) & (B.mtf == v)]
                OUT[f"{et}|bull15|g{gb}|mtf{v}"] = dict(n=int(len(z)), react=float(z.REACT.mean()) if len(z) else None, med=float(z.REACT.median()) if len(z) else None,
                                                       up=float((z.REACT > 0).mean()) if len(z) else None, move=float(z.REACT.abs().mean()) if len(z) else None,
                                                       hold=float(z.HOLD.mean()) if z.HOLD.notna().any() else None, stop_open=float(z.STOPOPEN.mean()) if len(z) else None)
        OUT[f"{et}|bear15"] = dict(n=int((X.s15 == 0).sum()), react=float(X[X.s15 == 0].REACT.mean()), up=float((X[X.s15 == 0].REACT > 0).mean()), move=float(X[X.s15 == 0].REACT.abs().mean()))
        if len(Xi): OUT[f"{et}|implied"] = dict(n=int(len(Xi)), ratio_med=float((Xi.REACT.abs() / Xi.EIM).median()), beat=float(((Xi.REACT.abs() / Xi.EIM) > 1).mean()))
    print('\n=== IV around 8-Ks (ATM IV change decision -> reaction day; 26 names with IV) ===')
    for et in ('EARN', 'DEAL', 'EXEC', 'REGFD', 'OTHER'):
        z = E[(E.etype == et) & E.DLIV.notna()]
        if len(z): print(f"  {et:6s} IV change mean {z.DLIV.mean():+.1%} med {z.DLIV.median():+.1%} | IV rose {(z.DLIV > 0).mean():.0%} | |react| {z.REACT.abs().mean():.1%} (n {len(z)})")
    base = []
    for tk, s in IV.items():
        if tk == 'QQQ': continue
        ev_days = set(E[E.tk == tk].D0) | set(E[E.tk == tk].D1); d = np.log(s).diff().dropna(); d = d[~d.index.isin(ev_days)]; base.append(d)
    b = pd.concat(base); print(f"  no-8-K days: IV change mean {b.mean():+.1%} med {b.median():+.1%}, sd {b.std():.1%} (n {len(b)})")
    json.dump(OUT, open('xs/event_stats_758.json', 'w'), indent=1)
    print('\nsaved xs/event_stats_758.json:', len(OUT), 'cells')
