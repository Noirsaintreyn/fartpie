"""967 (declared in IDEOLOGY before results): the expected-move channel's reads as overlays on the tree setup (PULLBACK tier A + 964c RULE tier B)."""
import glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
B = pd.read_pickle('/home/claude/data938/b967.pkl'); B['yr'] = B.t.dt.year; B['half'] = np.where(B.yr.between(2019, 2021), 'train', 'test')
B['era'] = pd.cut(B.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26'])
B['PB'] = (B.rg_W == 1) & (B.rg_D == -1) & (B.rg_4h == 1) & (B.rg_1h == 1); B['RULE'] = (B.dl_4h > .34) & (B.since_D > 3.38) & (B.since_D <= 4.48); B['BASE'] = B.PB | B.RULE
B['tier'] = np.where(B.PB, 'A pullback', np.where(B.RULE, 'B rule', ''))

# ---- 1. expected move: the channel's ridge, refit monthly on flips that exited in the prior 12 months (all 57 names' 5m long flips)
FEAT = ['ATRP', 'RVd', 'RVw', 'RVm', 'D20', 'D50', 'D200', 'R5', 'R20', 'LPX', 'LDV', 'FRNG', 'FVOL', 'HOUR', 'DIST']; LOGF = {'ATRP', 'RVd', 'RVw', 'RVm', 'FRNG', 'FVOL'}
X = B[FEAT].astype(float).copy()
for f in LOGF: X[f] = np.log(X[f].clip(lower=1e-8))
X = X.replace([np.inf, -np.inf], np.nan); okX = X.notna().all(axis=1); y = np.log1p(B.run5.astype(float)); B['fcl'] = np.nan; B['TOP'] = np.nan; B['TOP40'] = np.nan
for ms in pd.date_range('2019-01-01', '2026-10-01', freq='MS'):
    tr = okX & B.exited5 & (B.exit5 < ms) & (B.t >= ms - pd.DateOffset(months=12)); te = okX & (B.t >= ms) & (B.t < ms + pd.DateOffset(months=1))
    if tr.sum() < 150 or te.sum() == 0: continue
    A = X[tr].values; mu, sd = A.mean(0), A.std(0); sd[sd == 0] = 1; Az = np.c_[np.ones(len(A)), (A - mu) / sd]
    beta = np.linalg.solve(Az.T @ Az + np.eye(Az.shape[1]), Az.T @ y[tr].values); P = Az @ beta
    pt = np.c_[np.ones(te.sum()), (X[te].values - mu) / sd] @ beta
    B.loc[te, 'fcl'] = pt; B.loc[te, 'TOP'] = (pt >= np.quantile(P, .8)).astype(float); B.loc[te, 'TOP40'] = (pt >= np.quantile(P, .6)).astype(float)
B['fc'] = np.expm1(B.fcl); B['JUMP'] = (B.run5 >= .5 * B.fc).astype(float).where(B.fc.notna())
S = B[B.BASE].copy(); TR = S.half == 'train'
print(f"967 EXPECTED-MOVE CHANNEL OVERLAYS on the tree setup: {len(S):,} 5m long flips (tier A pullback {S.PB.sum():,}, tier B rule-only {(S.tier == 'B rule').sum():,}), 57 stocks 2018-2026.")
print(f"  expected-move forecast available for {S.fc.notna().mean():.0%} (from 2019; the channel's rolling 12 months). Forecast vs real 5m run: Spearman {S[['fc', 'run5']].corr('spearman').iat[0, 1]:+.2f};"
      f" top fifth share of the base {S.TOP.mean():.0%}. On ALL 5m long flips the TOP fifth ran a median {B[B.TOP == 1].run5.median():+.2%} vs {B[B.TOP == 0].run5.median():+.2%} (the channel's own claim, checked).")

# ---- 2. weak-flip flags (cut points = base 2019-21 quintiles)
S['rsd'] = S.stk_open / S.DATR - S.spy_ret / S.ATRP
def reach(trig, rg):
    r = S.fc / trig; return np.where(rg == 1, np.inf, np.where(trig > 0, r, np.inf))
S['reach15'] = np.where(S.fc.notna() & S.trig_15m.notna() | (S.rg_15m == 1), reach(S.trig_15m, S.rg_15m), np.nan)
S['reachD'] = np.where(S.fc.notna() & S.trig_D.notna() | (S.rg_D == 1), reach(S.trig_D, S.rg_D), np.nan)
S.loc[S.fc.isna(), ['reach15', 'reachD']] = np.nan
q = lambda c, p: np.nanquantile(S.loc[TR & np.isfinite(S[c]), c], p)
cut = dict(rsd=q('rsd', .2), ovh=q('ovh', .8), reach15=q('reach15', .2), reachD=q('reachD', .2))
def flag(cond, known): return pd.Series(np.where(known, cond, np.nan), index=S.index)
S['F_vwap'] = flag(S.vwap_sess < 0, S.vwap_sess.notna()); S['F_avwap15'] = flag(S.avwap_15m < 0, S.avwap_15m.notna())
S['F_spy'] = flag(S.rsd < cut['rsd'], S.rsd.notna()); S['F_ovh'] = flag(S.ovh > cut['ovh'], S.ovh.notna()); S['F_reach'] = flag(S.reach15 < cut['reach15'], S.reach15.notna())
S['nflag'] = S[['F_vwap', 'F_avwap15', 'F_spy', 'F_ovh', 'F_reach']].fillna(0).sum(axis=1); S['WEAK'] = (S.nflag >= 2).astype(float)
for tf in ('1h', '4h', 'D'): S[f'F_avwap{tf}'] = flag(S[f'avwap_{tf}'] < 0, S[f'avwap_{tf}'].notna())
S['F_reachD'] = flag(S.reachD < cut['reachD'], S.reachD.notna())

# ---- 4. options (prior close), as research 882
rows = []
for f in glob.glob('/home/claude/wt_main/live_data/opt_feat_seed/*.csv'):
    x = pd.read_csv(f, parse_dates=['date']).sort_values('date').reset_index(drop=True); tk = f.split('/')[-1][:-4]
    def rk(s):
        a = s.values.astype(float); out = np.full(len(a), np.nan)
        for i in range(len(a)):
            p = a[max(0, i - 252):i]; p = p[np.isfinite(p)]
            if len(p) > 30 and np.isfinite(a[i]): out[i] = (p < a[i]).mean()
        return out
    pc = x.pc_vol.astype(float); z = np.full(len(x), np.nan)
    for i in range(len(x)):
        p = pc.values[max(0, i - 252):i]; p = p[np.isfinite(p)]
        if len(p) > 30 and p.std() > 0 and np.isfinite(pc.values[i]): z[i] = (pc.values[i] - p.mean()) / p.std()
    allexp = x.gex.notna().sum() == 0
    rows.append(pd.DataFrame({'tk': tk, 'od': x.date, 'PCr': rk(pc), 'PCz': z, 'SKr': np.nan if allexp else rk(x['skew']), 'CHr': np.nan if allexp else rk(x.charm), 'D5r': np.nan if allexp else rk(x['skew'].astype(float).diff(5))}))
O = pd.concat(rows); O['od'] = O.od.astype('datetime64[ns]'); O = O.sort_values('od'); S['row'] = np.arange(len(S)); S['d0'] = S.t.dt.normalize().astype('datetime64[ns]')
Mg = pd.merge_asof(S.sort_values('d0'), O, left_on='d0', right_on='od', by='tk', allow_exact_matches=False, tolerance=pd.Timedelta('5D')).sort_values('row')
for c in ('PCr', 'PCz', 'SKr', 'CHr', 'D5r'): S[c] = Mg[c].values
S['O_pc'] = flag((S.PCz > 1) | (S.PCr >= 2 / 3), S.PCr.notna()); S['O_skew'] = flag(S.SKr >= 2 / 3, S.SKr.notna()); S['O_charm'] = flag(S.CHr >= 2 / 3, S.CHr.notna()); S['O_skewmove'] = flag(S.D5r <= .2, S.D5r.notna())

# ---- 5. volatility alone
S['HARr'] = S.RVw / S.RVm
for c in ('HARr', 'ATRP', 'RVm', 'FRNG', 'FVOL'):
    lo, hi = q(c, .2), q(c, .8); S[f'V_{c}_hi'] = flag(S[c] > hi, S[c].notna()); S[f'V_{c}_lo'] = flag(S[c] < lo, S[c].notna())

# ---- judging
def m3(g, x='X1'): return ((g[f'ret_{x}'] > 0).mean(), g[f'peak_{x}'].median(), g[f'ret_{x}'].mean(), len(g))
def judge(col, kind, x='X1'):
    """kind 'support': flagged beats the rest on win, peak AND return; 'warn': flagged worse on all three. Both halves + >= 4/5 eras."""
    known = S[col].notna(); f, r = S[known & (S[col] == 1)], S[known & (S[col] == 0)]; better = lambda a, b: all(u > v for u, v in zip(m3(a, x)[:3], m3(b, x)[:3]))
    sgn = (lambda a, b: better(a, b)) if kind == 'support' else (lambda a, b: better(b, a))
    halves = [sgn(f[f.half == h], r[r.half == h]) for h in ('train', 'test')]; ne = 0; tot = 0; es = []
    for e in f.era.cat.categories:
        a, b = f[f.era == e], r[r.era == e]
        if len(a) < 30: es.append(f"{e} n<30"); continue
        tot += 1; ok = sgn(a, b); ne += ok; w1, p1, r1, _ = m3(a, x); w0, p0, r0, _ = m3(b, x); es.append(f"{e} {w1:.0%}/{r1:+.1%} vs {w0:.0%}/{r0:+.1%}{'*' if ok else ''}")
    ps = all(halves) and ne >= 4
    out = []
    for h in ('train', 'test'):
        w1, p1, r1, n1 = m3(f[f.half == h], x); w0, p0, r0, n0 = m3(r[r.half == h], x)
        out.append(f"{h} flagged n {n1:5d} win {w1:4.0%} peak {p1:+6.2%} ret {r1:+6.2%} | rest n {n0:5d} win {w0:4.0%} peak {p0:+6.2%} ret {r0:+6.2%}")
    tiers = []
    for tname in ('A pullback', 'B rule'):
        a, b = f[(f.tier == tname) & (f.half == 'test')], r[(r.tier == tname) & (r.half == 'test')]
        if len(a) >= 20: tiers.append(f"{tname} test: {m3(a, x)[0]:.0%}/{m3(a, x)[2]:+.2%} (n {len(a)}) vs {m3(b, x)[0]:.0%}/{m3(b, x)[2]:+.2%}")
    print(f"  {col:16s} flags {S.loc[known, col].mean():4.0%} of known ({known.mean():.0%} known) -> {'PASS' if ps else 'fail'} ({kind}, eras {ne}/{tot})\n      " + '\n      '.join(out)
          + "\n      eras (win/ret flagged vs rest; * = passes): " + ' ; '.join(es) + ("\n      " + ' || '.join(tiers) if tiers else ''))
    return ps
print(f"\n  base: train {m3(S[TR])[0]:.0%} win, peak {m3(S[TR])[1]:+.2%}, ret {m3(S[TR])[2]:+.2%} | test {m3(S[~TR])[0]:.0%} win, peak {m3(S[~TR])[1]:+.2%}, ret {m3(S[~TR])[2]:+.2%}")
res = {}
for x in ('X1', 'X2'):
    print(f"\n================ exit {x} ================")
    print("\n1. EXPECTED MOVE (supporting)"); res[(x, 'TOP')] = judge('TOP', 'support', x); res[(x, 'TOP40')] = judge('TOP40', 'support', x)
    print(f"     JUMP rate (5m run >= half the forecast): TOP {S[S.TOP == 1].JUMP.mean():.0%} vs rest {S[S.TOP == 0].JUMP.mean():.0%}")
    print("\n2. WEAK-FLIP FLAGS (warning; cuts: rsd < %.3f, overhead > %.3f, reach15 < %.3f, reachD < %.3f)" % (cut['rsd'], cut['ovh'], cut['reach15'], cut['reachD']))
    for c in ('WEAK', 'F_vwap', 'F_avwap15', 'F_spy', 'F_ovh', 'F_reach', 'F_avwap1h', 'F_avwap4h', 'F_avwapD', 'F_reachD'): res[(x, c)] = judge(c, 'warn', x)
    print("     by flag count (test): " + ' ; '.join(f"{k}: n {len(g)} win {(g[f'ret_{x}'] > 0).mean():.0%} ret {g[f'ret_{x}'].mean():+.2%}" for k, g in S[~TR].groupby(S.nflag.clip(upper=3))))
    print("\n4. OPTIONS (supporting; prior close)")
    for c in ('O_pc', 'O_skew', 'O_charm', 'O_skewmove'): res[(x, c)] = judge(c, 'support', x)
    print("\n5. VOLATILITY alone (supporting, either tail)")
    for c in ('HARr', 'ATRP', 'RVm', 'FRNG', 'FVOL'):
        for t in ('hi', 'lo'): res[(x, f'V_{c}_{t}')] = judge(f'V_{c}_{t}', 'support', x)

# ---- 3. confirmations (X1)
print("\n================ 3. CONFIRMATIONS (X1): enter at the first later 5m close through the level, before the 5m vector flips back ================")
ex_px = S.c * (1 + S.ret_X1)
def confirm(level):
    ent, pk, hold = np.full(len(S), np.nan), np.full(len(S), np.nan), np.full(len(S), np.nan)
    for i, (st, lv) in enumerate(zip(S.stair.values, level)):
        if not np.isfinite(lv): continue
        for k, cl, sm, hd in st:
            if cl >= lv: ent[i], pk[i], hold[i] = cl, sm, hd; break
    return ent, pk, hold
for nm, level in (('ENTRY (flip close + 0.5 x 5m ATR)', (S.c + .5 * S.IATR).values), ('REAL (25% of the expected move)', (S.c * (1 + .25 * S.fc.clip(lower=0))).values)):
    ent, pk, hold = confirm(level); S['cf'] = ~np.isnan(ent); S['ret_cf'] = ex_px / ent - 1; S['peak_cf'] = pk / ent - 1; okb = S.fc.notna() if 'REAL' in nm else pd.Series(True, index=S.index)
    print(f"\n  {nm}: confirms on {S.loc[okb, 'cf'].mean():.0%} of flips")
    ne, tot, halves = 0, 0, []
    for h in ('train', 'test'):
        g = S[okb & (S.half == h)]; cf = g[g.cf]; w1, r1 = (cf.ret_cf > 0).mean(), cf.ret_cf.mean(); w0, r0 = (g.ret_X1 > 0).mean(), g.ret_X1.mean()
        halves.append(w1 > w0 and r1 > r0)
        print(f"    {h}: confirmed n {len(cf)} win {w1:.0%} peak {cf.peak_cf.median():+.2%} ret {r1:+.2%} | all flips at the flip: win {w0:.0%} peak {g.peak_X1.median():+.2%} ret {r0:+.2%}"
              f" | same confirmed flips entered at the flip: ret {cf.ret_X1.mean():+.2%} (given up {cf.ret_X1.mean() - r1:.2%}) | unconfirmed flips at the flip: win {(g[~g.cf].ret_X1 > 0).mean():.0%} ret {g[~g.cf].ret_X1.mean():+.2%}")
    es = []
    for e, g in S[okb].groupby('era', observed=True):
        cf = g[g.cf]
        if len(cf) < 30: continue
        tot += 1; ok = (cf.ret_cf > 0).mean() > (g.ret_X1 > 0).mean() and cf.ret_cf.mean() > g.ret_X1.mean(); ne += ok; es.append(f"{e} {(cf.ret_cf > 0).mean():.0%}/{cf.ret_cf.mean():+.1%} vs {(g.ret_X1 > 0).mean():.0%}/{g.ret_X1.mean():+.1%}")
    print(f"    eras: " + ' ; '.join(es) + f" -> {'PASS' if all(halves) and ne >= 4 else 'fail'} ({ne}/{tot})")
    for tname in ('A pullback', 'B rule'):
        g = S[okb & (S.tier == tname) & (S.half == 'test')]; cf = g[g.cf]
        print(f"    {tname} test: confirmed {len(cf)}/{len(g)} win {(cf.ret_cf > 0).mean():.0%} ret {cf.ret_cf.mean():+.2%} vs at the flip {(g.ret_X1 > 0).mean():.0%} {g.ret_X1.mean():+.2%}")
print("\nPASSING READS: " + (', '.join(f"{k[1]} ({k[0]})" for k, v in res.items() if v) or 'none'))
S.drop(columns=['stair']).to_pickle('/home/claude/data938/s967.pkl')
