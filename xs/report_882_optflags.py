"""882: do the live options flags (+ skew moving to calls) improve the big-move model's top-fifth book? (IDEOLOGY 882)"""
import glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
rows = []
for f in glob.glob('/home/claude/wt_main/live_data/opt_feat_seed/*.csv'):
    x = pd.read_csv(f, parse_dates=['date']).sort_values('date').reset_index(drop=True); tk = f.split('/')[-1][:-4]
    def rk(s):
        a = s.values; out = np.full(len(a), np.nan)
        for i in range(len(a)):
            p = a[max(0, i - 252):i]; p = p[np.isfinite(p)]
            if len(p) > 30 and np.isfinite(a[i]): out[i] = (p < a[i]).mean()
        return out
    pc, sk, ch = x.pc_vol.astype(float), x['skew'].astype(float), x.charm.astype(float); d5 = sk.diff(5)
    z = np.full(len(x), np.nan)
    for i in range(len(x)):
        p = pc.values[max(0, i - 252):i]; p = p[np.isfinite(p)]
        if len(p) > 30 and p.std() > 0 and np.isfinite(pc.values[i]): z[i] = (pc.values[i] - p.mean()) / p.std()
    allexp = x.gex.notna().sum() == 0
    rows.append(pd.DataFrame({'tk': tk, 'od': x.date, 'PCr': rk(pc), 'PCz': z, 'SKr': np.nan if allexp else rk(sk), 'CHr': np.nan if allexp else rk(ch), 'D5r': np.nan if allexp else rk(d5)}))
O = pd.concat(rows); O['od'] = O.od.astype('datetime64[ns]'); O = O.sort_values('od')
for tf in ('15m', '1h'):
    Z = pickle.load(open(f'/home/claude/data833/r857_lc_{tf}.pkl', 'rb')); Z['t'] = pd.to_datetime(Z.t); Z['row'] = np.arange(len(Z)); Z['d0'] = Z.t.dt.normalize().astype('datetime64[ns]')
    M = pd.merge_asof(Z.sort_values('d0'), O, left_on='d0', right_on='od', by='tk', allow_exact_matches=False, tolerance=pd.Timedelta('5D')).sort_values('row')
    for c in ['PCr', 'PCz', 'SKr', 'CHr', 'D5r']: Z[c] = M[c].values
    Z['fc'] = np.expm1(Z.BASE); Z['JUMP'] = (Z.run >= .5 * Z.fc).astype(int)
    T = Z[Z.top & Z.PCr.notna()].copy(); T['yr'] = T.t.dt.year
    T['PC'] = (T.PCz > 1) | (T.PCr >= 2 / 3); T['SKW'] = T.SKr >= 2 / 3; T['CHM'] = T.CHr >= 2 / 3; T['SKM'] = T.D5r <= .2
    T['n'] = T[['PC', 'SKW', 'CHM', 'SKM']].sum(1); T['any'] = T.n >= 1
    print(f"\n===== high-prob book lc {tf}: top-fifth flips with options rows {len(T):,} (JUMP {T.JUMP.mean():.0%}, net {T.net.mean():+.2%})")
    yrs = [y for y in sorted(T.yr.unique()) if y not in (2018, 2022)]
    for flag in ['PC', 'SKW', 'CHM', 'SKM', 'any']:
        a, b = T[T[flag]], T[~T[flag] & (T[flag].notna())]
        wj = sum(a[a.yr == y].JUMP.mean() > b[b.yr == y].JUMP.mean() for y in yrs); wn = sum(a[a.yr == y].net.mean() > b[b.yr == y].net.mean() for y in yrs)
        tr, te = T.yr.between(2019, 2021), ~T.yr.between(2019, 2021)
        print(f"  {flag:4s} flagged {T[flag].mean():4.0%} | JUMP {a.JUMP.mean():.0%} vs {b.JUMP.mean():.0%} ({wj}/{len(yrs)}) | net {a.net.mean():+.2%} vs {b.net.mean():+.2%} ({wn}/{len(yrs)}) | "
              f"train {a[tr].net.mean():+.2%} vs {b[tr].net.mean():+.2%} | test {a[te].net.mean():+.2%} vs {b[te].net.mean():+.2%}")
    g = T.groupby(T.n.clip(upper=3)).agg(n=('net', 'size'), jump=('JUMP', 'mean'), net=('net', 'mean'), C2=('C2n', 'mean'))
    print("  by flag count (3 = 3+): " + ' | '.join(f"{int(k)}: n {int(r.n)} JUMP {r.jump:.0%} net {r.net:+.2%} C2 {r.C2:+.2%}" for k, r in g.iterrows()))
    # book rule: keep the flagged flips + fill with unflagged up to the same count as STRICTER (top forecasts) per year
    keep = T[T['any']]; strict = pd.concat([g_.nlargest(int(g_['any'].sum()), 'BASE') for y, g_ in T.groupby('yr')])
    ws = sum(keep[keep.yr == y].net.mean() > strict[strict.yr == y].net.mean() for y in yrs)
    print(f"  rule 'only flagged flips' {keep.net.mean():+.2%} JUMP {keep.JUMP.mean():.0%} vs STRICTER same count {strict.net.mean():+.2%} JUMP {strict.JUMP.mean():.0%} | beats stricter {ws}/{len(yrs)} yrs | "
          + ' '.join(f"{y} {keep[keep.yr == y].net.mean() - strict[strict.yr == y].net.mean():+.2%}" for y in sorted(T.yr.unique())))
