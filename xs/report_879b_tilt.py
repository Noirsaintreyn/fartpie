"""879b: skew tilt (call skew - put skew) as a top-fifth filter vs stricter, on JUMP rate and big-run retention (IDEOLOGY 879b)."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
src = open('xs/report_879_vol.py').read()
pre = src[:src.index('print("(A) VOL MODEL')] + src[src.index('# option levels (lc chain names)'):src.index('VOLC = [')]
exec(pre)
import pickle
for tf in ('15m', '1h'):
    Z = pickle.load(open(f'/home/claude/data833/r857_lc_{tf}.pkl', 'rb')); Z['t'] = pd.to_datetime(Z.t); Z['exit'] = pd.to_datetime(Z.exit); Z['row'] = np.arange(len(Z)); Z['d0'] = Z.t.dt.normalize().astype('datetime64[ns]')
    M2 = pd.merge_asof(Z.sort_values('d0'), OP[['tk', 'day', 'PSKEW', 'CSKEW']], left_on='d0', right_on='day', by='tk', allow_exact_matches=False, tolerance=pd.Timedelta('7D')).sort_values('row')
    Z['TILT'] = (M2.CSKEW - M2.PSKEW).values
    W = pd.read_parquet('/mnt/user-data/uploads/fartpie/xs/ext/wide_T.parquet', columns=['tk', 'entry', 'ratio', 'sp']); e = pd.to_datetime(W.entry); W['wd'] = (e.dt.tz_localize(None) if e.dt.tz is not None else e).dt.normalize().astype('datetime64[ns]')
    W = W.groupby(['tk', 'wd']).agg(ratio=('ratio', 'last'), sp=('sp', 'last')).reset_index().sort_values('wd')
    Mw = pd.merge_asof(Z.sort_values('d0'), W, left_on='d0', right_on='wd', by='tk', tolerance=pd.Timedelta('3D')).sort_values('row'); Z['GATE'] = ((Mw.ratio >= 1.5) & Mw.sp.astype(bool)).values
    y = np.log1p(Z.run.values); Z['fc'] = wf(Z, X_of(Z).astype(float), y, 'ridge'); Z = Z.dropna(subset=['fc']).reset_index(drop=True)
    Z['big'] = Z.groupby('era').run.transform(lambda s: s >= s.quantile(.9)); mon = Z.t.dt.to_period('M')
    cuts = {mo: Z.fc[(Z.t < mo.to_timestamp()) & (Z.t >= mo.to_timestamp() - pd.DateOffset(months=12))].quantile(.8) for mo in mon.unique()}; Z['top'] = Z.fc >= mon.map(cuts).values.astype(float)
    for pname, P in (('chain names, full universe', Z[Z.TILT.notna()]), ('chain names, options-ratio universe', Z[Z.TILT.notna() & Z.GATE])):
        T = P[P.top].copy().reset_index(drop=True); T['JUMP'] = (T.run >= .5 * np.expm1(T.fc)).astype(int); T['yr'] = T.t.dt.year; mT = T.t.dt.to_period('M')
        tc = {mo: T.TILT[(T.t < mo.to_timestamp()) & (T.t >= mo.to_timestamp() - pd.DateOffset(months=12))].quantile(.8) if ((T.t < mo.to_timestamp()) & (T.t >= mo.to_timestamp() - pd.DateOffset(months=12))).sum() >= 40 else np.nan for mo in mT.unique()}
        T['tc'] = mT.map(tc).values.astype(float); T = T[T.tc.notna()].reset_index(drop=True); skip = T.TILT > T.tc
        keep_t = T[~skip]; nyr = skip.groupby(T.yr).sum()
        keep_s = pd.concat([g.drop(g.fc.nsmallest(int(nyr.get(yy, 0))).index) for yy, g in T.groupby('yr')])
        print(f"\nlc {tf} - {pname}: top fifth {len(T):,} (JUMP {T.JUMP.mean():.0%}, big runs {int(T.big.sum())}) | TILT skips {skip.mean():.0%} (skipped JUMP {T[skip].JUMP.mean():.0%})")
        print(f"   kept: TILT JUMP {keep_t.JUMP.mean():.1%} big runs kept {keep_t.big.sum() / max(T.big.sum(), 1):.0%} | STRICTER JUMP {keep_s.JUMP.mean():.1%} big runs kept {keep_s.big.sum() / max(T.big.sum(), 1):.0%}")
        yrs = [yy for yy in sorted(T.yr.unique()) if yy not in (2018, 2022)]; wj = wb = 0; line = []
        for yy in yrs:
            a, b = keep_t[keep_t.yr == yy], keep_s[keep_s.yr == yy]; wj += a.JUMP.mean() > b.JUMP.mean(); wb += a.big.sum() > b.big.sum(); line.append(f"{yy} {a.JUMP.mean() - b.JUMP.mean():+.0%}/{int(a.big.sum() - b.big.sum()):+d}")
        print(f"   TILT vs STRICTER by year (JUMP rate / big runs): {' '.join(line)} | more JUMPs {wj}/{len(yrs)} | more big runs {wb}/{len(yrs)} -> {'PASS' if (tf == '15m' and wj >= 5 and wb >= 5) else 'fail' if tf == '15m' else 'info'}")
