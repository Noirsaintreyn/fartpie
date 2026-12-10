"""Report 691 (declared in IDEOLOGY.md 691): gap sign, days-since-event curves, flag overlap + one score, tail target (3 ATR run),
event paths, overnight leg by liquidity, daily context on intraday flips, attention without news. Daily set = 677/687 bull flips, Rey's fills."""
import sys, numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
from report_689_reversal_regime import cl, ERAS, clean, SP
PNG = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/report691_paths.png'

def contrast(Z, ind, col, lab, sgn, split=True):
    ind = pd.Series(ind, index=Z.index).astype(float); tr = Z.y.between(2019, 2021)
    a = cl(Z, ind, col); A, B = Z[ind == 1][col], Z[ind == 0][col]
    line = f"  {lab:30s} [{col}] {A.mean():+.3f} (n {a[2]}) vs {B.mean():+.3f} (n {a[3]}) | diff {a[0]:+.3f} [t {a[1]:+.1f}]"
    if not split:
        line += ' | by year ' + ' '.join(f"{y} {cl(Z[Z.y == y], ind[Z.y == y], col)[0]:+.3f}" for y in sorted(Z.y.unique())); print(line); return None
    x = cl(Z[tr], ind[tr], col); t = cl(Z[~tr], ind[~tr], col); er = [cl(Z[g(Z.y)], ind[g(Z.y)], col)[0] for _, g in ERAS]
    ok = (np.sign(x[0]) == sgn) and (np.sign(t[0]) == sgn) and abs(t[1]) >= 3 and sum(np.sign(e) == sgn for e in er if e == e) >= 3
    print(line + f" | train {x[0]:+.3f} [t {x[1]:+.1f}] | test {t[0]:+.3f} [t {t[1]:+.1f}] | eras " + ' '.join(f'{e:+.3f}' for e in er) + f" | hyp {'+' if sgn > 0 else '-'} -> {'PASS' if ok else 'fail'}")
    return ok

def mean_ci(z, col):
    z = z[z[col].notna()]
    if len(z) < 10: return np.nan, np.nan, len(z)
    m = sm.OLS(z[col].values, np.ones(len(z))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(z.mon)[0]}); return m.params[0], 1.96 * m.bse[0], len(z)

def reactions(E, idx, tk):
    e = E[E.tk == tk].acc
    if not len(e): return np.array([], int)
    day = e.dt.normalize(); late = (e.dt.hour * 60 + e.dt.minute) >= 960
    rx = np.where(late, np.searchsorted(idx.values, day.values, side='right'), np.searchsorted(idx.values, day.values, side='left'))
    return np.unique(rx[rx < len(idx)])

def wilder(o, h, l, c):
    pc = np.r_[np.nan, c[:-1]]; tr_ = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1); return pd.Series(tr_).ewm(alpha=1 / 14, adjust=False).mean().values

if __name__ == '__main__':
    Z = pd.read_pickle(SP + 'e687a.pkl'); RAW = pd.read_pickle(SP + 'daily660.pkl')
    Z = Z.join(pd.read_pickle(SP + 'e689.pkl')[['ABVOL']], how='left').join(pd.read_pickle(SP + 'e690.pkl')[['EARN', 'EGAP']], how='left')
    Z['ELIG'] = Z.EARN.notna()
    E = pd.read_pickle(SP + 'earn690.pkl'); E['acc'] = pd.to_datetime(E.acc, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    elig = set(Z[Z.ELIG].tk.unique())
    rows, paths, chk = [], {}, []
    for tk, z in Z.groupby('tk'):
        q = RAW[tk].dropna(subset=['open', 'high', 'low', 'close']); q = q[(q.close > 0) & (q.high >= q.low)]
        q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index)
        o, h, l, c, v = (q[k].values.astype(float) for k in ('open', 'high', 'low', 'close', 'volume')); n = len(c)
        reg, lv, atr_sm, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); reg, atr_sm = np.asarray(reg), np.asarray(atr_sm)
        aw = wilder(o, h, l, c); g = np.r_[np.nan, (o[1:] - c[:-1]) / aw[:-1]]; pos = {d: k for k, d in enumerate(q.index)}
        rx = reactions(E, q.index, tk) if tk in elig else np.array([], int); rxs = set(rx.tolist())
        dv = pd.Series(c * v).rolling(20).median().values
        for k, t in z.t.items():
            i = pos.get(t)
            if i is None or i < 30 or reg[i] != 1: continue
            x = next((j for j in range(i + 1, n) if reg[j] != 1), None)
            if x is None: continue
            chk.append((Z.at[k, 'R'], float(np.clip((c[x] / c[i] - 1 - 0.0008) / (atr_sm[i] / c[i]), -30, 60))))
            w = g[i - 4:i + 1]; dn_days = [i - 4 + m for m in range(5) if w[m] <= -1.0]
            r = dict(k=k, RUN3=float((h[i + 1:x + 1].max() - c[i]) / atr_sm[i] >= 3), DGAP=float(np.nanmin(w) <= -1.0), UGAP=float(np.nanmax(w) >= 1.0),
                     DGAP_E=(float(any(d in rxs for d in dn_days)) if (dn_days and tk in elig) else np.nan), FMOVE=abs(c[i] - c[i - 1]) / aw[i - 1], DV20=dv[i],
                     ON_SUM=float(np.sum(o[i + 1:x + 1] / c[i:x] - 1)), ID_SUM=float(np.sum(c[i + 1:x + 1] / o[i + 1:x + 1] - 1)), NS=x - i)
            for nm, cond in (('LAG_UP', g >= 1.0), ('LAG_DN', g <= -1.0)):
                hits = np.where(cond[i - 10:i + 1])[0]; r[nm] = float(10 - hits.max()) if len(hits) else np.nan
            rr = rx[(rx >= i - 10) & (rx <= i)]
            if len(rr):
                j = rr.max(); r['LAG_E'] = float(i - j); r['E_SIGN'] = float(o[j] / c[j - 1] - 1 > 0)
            if i >= 10 and i + 10 < n:
                paths[k] = np.r_[(c[i - 10:i + 11] - c[i]) / aw[i], np.sum(o[i + 1:i + 11] - c[i:i + 10]) / aw[i], np.sum(c[i + 1:i + 11] - o[i + 1:i + 11]) / aw[i]]
            rows.append(r)
    Z = Z.join(pd.DataFrame(rows).set_index('k'), how='inner').replace([np.inf, -np.inf], np.nan)
    ck = np.array(chk); print(f"691: {len(Z)} flips matched; R reproduces 677: corr {np.corrcoef(ck[:, 0], ck[:, 1])[0, 1]:.4f}, max abs diff {np.max(np.abs(ck[:, 0] - ck[:, 1])):.3f}")
    tr = Z.y.between(2019, 2021)
    gcut = Z[tr].GAPSHARE.quantile(2 / 3); vcut = Z[tr].RVOL.quantile(2 / 3)
    Z['F_GAP'] = (Z.GAPSHARE >= gcut).astype(float); Z['F_SD'] = Z['SWEEP&DISP'].fillna(0); Z['F_EUP'] = ((Z.EARN == 1) & (Z.EGAP > 0)).astype(float); Z['F_VOL'] = (Z.RVOL >= vcut).astype(float)
    print(f"cuts: GAPSHARE top third >= {gcut:.3f}, RVOL top third >= {vcut:.3f}; base P(RUN3) {Z.RUN3.mean():.1%}, mean R {Z.R.mean():+.2f}")

    print('\nA  GAP SIGN (any cause, +-1 ATR in the 5 sessions to the flip)')
    print(f"  DGAP on {Z.DGAP.mean():.1%} of flips, UGAP on {Z.UGAP.mean():.1%}")
    okA1 = contrast(Z, Z.DGAP, 'R', 'H_A1 DGAP vs rest', -1); okA2 = contrast(Z, Z.UGAP, 'R', 'H_A2 UGAP vs rest', +1)
    D = Z[Z.DGAP_E.notna()]; print(f"  descriptive: down gaps on earnings days {D[D.DGAP_E == 1].R.mean():+.2f}R (n {int((D.DGAP_E == 1).sum())}) vs non-earnings down gaps {D[D.DGAP_E == 0].R.mean():+.2f}R (n {int((D.DGAP_E == 0).sum())}); no DGAP {Z[Z.DGAP == 0].R.mean():+.2f}R")

    print('\nB  DAYS SINCE EVENT: mean R [95% CI] (n), all years | test only')
    for lab, col, sel in (('earnings, gap up', 'LAG_E', Z.E_SIGN == 1), ('earnings, gap down', 'LAG_E', Z.E_SIGN == 0), ('any gap >= +1 ATR', 'LAG_UP', Z.LAG_UP.notna()), ('any gap <= -1 ATR', 'LAG_DN', Z.LAG_DN.notna())):
        print(f"  {lab}:")
        for L in range(11):
            s = Z[sel & (Z[col] == L)]; m, h_, nn = mean_ci(s, 'R'); mt, ht, nt = mean_ci(s[~s.y.between(2019, 2021)], 'R')
            print(f"    lag {L:2d}: {m:+.2f} [{m - h_:+.2f}, {m + h_:+.2f}] (n {nn}) | test {mt:+.2f} [{mt - ht:+.2f}, {mt + ht:+.2f}] (n {nt})")

    print('\nC  OVERLAP between flags: P(column | row) and phi')
    F = ['F_GAP', 'F_SD', 'F_EUP', 'F_VOL']; print('  ' + ' ' * 7 + ' '.join(f'{f:>14s}' for f in F) + '   share of flips')
    for a in F:
        print(f"  {a:7s}" + ' '.join(f"{Z[Z[a] == 1][b].mean():6.0%} phi{np.corrcoef(Z[a], Z[b])[0, 1]:+.2f}" for b in F) + f"   {Z[a].mean():.1%}")
    m = sm.OLS(Z[tr].R.values, sm.add_constant(Z[tr][F].values)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(Z[tr].mon)[0]})
    co = pd.DataFrame(dict(b=m.params[1:], t=m.tvalues[1:]), index=F); print('  train OLS R ~ flags: ' + ', '.join(f"{f} {r.b:+.2f} [t {r.t:+.1f}]" for f, r in co.iterrows()))
    keep = list(co[co.b > 0].sort_values('t', ascending=False).index[:3]); Z['SCORE'] = Z[keep].sum(axis=1)
    print(f"  kept (train): {keep}; score distribution " + ', '.join(f"{s}: {np.mean(Z.SCORE == s):.1%} R {Z[Z.SCORE == s].R.mean():+.2f}" for s in range(len(keep) + 1)))
    okC = contrast(Z, np.where(Z.SCORE >= 2, 1.0, np.where(Z.SCORE == 0, 0.0, np.nan)), 'R', 'C score>=2 vs 0', +1)

    print('\nD  TAIL TARGET P(run >= 3 ATR during the trade)')
    okD = {f: contrast(Z, Z[f], 'RUN3', f'D {f}', s) for f, s in (('F_GAP', 1), ('F_SD', 1), ('F_EUP', 1), ('F_VOL', 1), ('UGAP', 1), ('DGAP', -1))}

    print('\nE  EVENT PATHS: mean (close_k - close_flip) / ATR at k = -10 -5 -1 0 +1 +2 +5 +10 | +1..+10 overnight sum, intraday sum')
    P = pd.DataFrame.from_dict(paths, orient='index'); P.columns = [f'k{k}' for k in range(-10, 11)] + ['ON10', 'ID10']; Zp = Z.join(P, how='inner')
    ks = [-10, -5, -1, 0, 1, 2, 5, 10]
    def pline(s, lab): print(f"  {lab:14s} " + ' '.join(f"{s[f'k{k}'].mean():+.2f}" for k in ks) + f" | ON {s.ON10.mean():+.2f} ID {s.ID10.mean():+.2f} (n {len(s)})")
    pline(Zp, 'all flips'); groups = (('F_GAP', 'gap-built'), ('F_SD', 'sweep+disp'), ('UGAP', 'up gap'), ('DGAP', 'down gap'))
    for f, lab in groups: pline(Zp[Zp[f] == 1], lab + ' on'); pline(Zp[Zp[f] == 0], lab + ' off')
    pline(Zp[~Zp.y.between(2019, 2021)], 'all, test')
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey=True); kk = np.arange(-10, 11)
        for a, (f, lab) in zip(ax.ravel(), groups):
            for val, colr, nm in ((1, '#c2410c', 'flag on'), (0, '#64748b', 'flag off')):
                s = Zp[Zp[f] == val]; a.plot(kk, [s[f'k{k}'].mean() for k in kk], color=colr, lw=2, label=f"{nm} (n {len(s):,})")
            a.axvline(0, color='#94a3b8', lw=1, ls=':'); a.axhline(0, color='#cbd5e1', lw=1); a.set_title(lab, fontsize=11, loc='left'); a.legend(frameon=False, fontsize=9); a.grid(alpha=.25)
        for a in ax[1]: a.set_xlabel('sessions from the flip close')
        for a in ax[:, 0]: a.set_ylabel('mean close move, ATR units')
        fig.suptitle('691E: average path around daily bull flips, by flag (all years, 28k flips)', x=0.01, ha='left', fontsize=12)
        fig.tight_layout(); fig.savefig(PNG, dpi=150); print(f"  chart: {PNG}")
    except Exception as e: print('  chart failed', e)

    print('\nF  OVERNIGHT vs INTRADAY inside trades by 20-session median $vol quintile (train cuts): bp per session, train | test; breakeven per side for nights only')
    qc = Z[tr].DV20.quantile([.2, .4, .6, .8]).values; Z['DVQ'] = np.searchsorted(qc, Z.DV20.values)
    for qq in range(5):
        parts = []
        for lab, s in (('train', Z[tr & (Z.DVQ == qq)]), ('test', Z[~tr & (Z.DVQ == qq)])):
            nights = s.NS.sum(); on = s.ON_SUM.sum() / nights * 1e4; idr = s.ID_SUM.sum() / nights * 1e4; parts.append(f"{lab} night {on:+.1f} day {idr:+.1f} (breakeven {on / 2:.1f}bp/side, {int(nights):,} sessions)")
        print(f"  Q{qq + 1} (${(qc[qq - 1] if qq else 0) / 1e6:,.0f}M+): " + ' | '.join(parts))

    print('\nG  DAILY CONTEXT AT THE PRIOR SESSION CLOSE ON INTRADAY FLIPS')
    okG = {}
    for fn, lab, split in (('e687b.pkl', '15m (5 names, 2018-26)', True), ('e687c.pkl', '1h (53 names, 2024-26)', False)):
        I = pd.read_pickle(SP + fn).copy(); I['mon'] = I.t.dt.to_period('M').astype(str); feats = []
        for tk, z in I.groupby('tk'):
            if tk not in RAW: continue
            q = clean(RAW[tk]); o, c, v = q.open.values.astype(float), q.close.values.astype(float), q.volume.values.astype(float)
            dreg = np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0])
            for k, t in z.t.items():
                p = q.index.searchsorted(t.normalize()) - 1
                if p < 70: continue
                push = np.log(c[p] / c[p - 5]); gs = np.sum(np.log(o[p - 4:p + 1] / c[p - 5:p])) / push if push > 0 else np.nan
                feats.append(dict(k=k, D_GAP=float(push > 0 and gs >= 0.5), D_VOL=float(v[p - 4:p + 1].sum() >= 1.25 * 5 * v[p - 64:p - 4].mean()), D_BULL=float(dreg[p] == 1)))
        I = I.join(pd.DataFrame(feats).set_index('k'), how='inner'); print(f"  {lab}: {len(I)} flips with daily context; on-rates " + ', '.join(f"{f} {I[f].mean():.0%}" for f in ('D_GAP', 'D_VOL', 'D_BULL')))
        for f in ('D_GAP', 'D_VOL', 'D_BULL'): okG[(lab, f)] = contrast(I, I[f], 'R', f'G {f}', +1, split=split)

    print('\nH  ATTENTION WITHOUT NEWS: ABVOL top third & |flip-day move| top third, no earnings reaction in [t-4, t] vs with one (hyp: no-news worse)')
    Ze = Z[Z.ELIG]; ac = Ze[Ze.y.between(2019, 2021)].ABVOL.quantile(2 / 3); mc = Ze[Ze.y.between(2019, 2021)].FMOVE.quantile(2 / 3)
    At = Ze[(Ze.ABVOL >= ac) & (Ze.FMOVE >= mc)]; print(f"  cuts ABVOL >= {ac:.2f}, |move| >= {mc:.2f} ATR: {len(At)} attention flips, {At.EARN.mean():.0%} with earnings")
    okH = contrast(At, (At.EARN == 0).astype(float), 'R', 'H no-news vs news', -1)
    contrast(At, (At.EARN == 0).astype(float), 'RUN3', 'H (tail) no-news vs news', -1)

    print('\nVERDICT 691: ' + ', '.join(f"{k} {'PASS' if v else 'fail'}" for k, v in [('A1 DGAP', okA1), ('A2 UGAP', okA2), ('C score', okC)] + [(f'D {f}', v) for f, v in okD.items()]
                                     + [(f'G {k[0][:3]} {k[1]}', v) for k, v in okG.items() if v is not None] + [('H attention', okH)]))
    Z.to_pickle(SP + 'e691.pkl')
