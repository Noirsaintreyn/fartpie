"""Report 892f (post-hoc re-measure of 892e with the 893b renewal $ per slot-year; options variants dropped). Report 892e: minor (fractional) Kelly sizing on the prop cushion, and QQQ put skew / put-call volume as Kelly edge conditioners. Built on 892c: per-phase sizing (eval FIX/VOL x funded FIX/VOL), each phase tested on its own, then chained. Built on 892b: OLD (fixed points / fixed contracts) vs CORRECT rules (RA bracket x ADR/ref, equal-$-risk sizing except RULES); otherwise = report 892 proper stats for the old 8-model prop chart, rebuilt without FIG-V / UNI / walls (declared in IDEOLOGY.md before results).
Runs the dump_legs892 harness in-process (same Lucid EV / FU code as the old chart), then measures per model, every eval start, every funded account,
one account at a time from every 2018 start day, fixed vs vol-adaptive size, and Topstep / MFFU through the 890 engine.
Run: python3 /home/claude/data888/run_redirect2.py xs/report_892_prop_stats.py"""
import sys, pickle, time
t_0 = time.time()
src = open('/home/claude/fartpie/xs/dump_legs892.py').read(); src = src[:src.index("    def _yzm(T_, yz):")]
NS0 = {'__name__': '__main__', '__file__': 'xs/dump_legs892.py'}; exec(compile(src, 'dump_legs892', 'exec'), NS0)
print(f'harness built in {time.time() - t_0:.0f}s', flush=True)
G = NS0; np, pd = G['np'], G['pd']
_base, NAMES, D_, NS, A, E2, F0 = G['_base'], G['NAMES'], G['D_'], G['NS'], G['A'], G['E2'], G['F0']
EV, FU, lists_cap, ATR = G['EV'], G['FU'], G['lists_cap'], G['_atr']
DY, t3 = G['DY'], G['t3']
FEE, MONTH = 90.0, 100.0
D_ = pd.DatetimeIndex(D_)
LEGS = [(en, T_.copy(), u, yz) for en, (T_, u, yz) in zip(NAMES, _base) if u > 0 and len(T_)]
ATRr = ATR.copy(); ATRr.index = pd.to_datetime(ATRr.index).normalize()
REF = float(ATRr[(ATRr.index >= '2019-01-01') & (ATRr.index <= '2021-12-31')].median())
def atr_on(days): return ATRr.reindex(pd.to_datetime(pd.Series(days)).dt.normalize()).values
_gp = open('/home/claude/fartpie/xs/dte_greeks_prop.py').read(); NSR = {'__name__': 'ra892b'}; exec(compile(_gp[:_gp.rindex("if __name__ == '__main__':")], 'dte_greeks_prop', 'exec'), NSR)
_w0 = NSR['walk2']; ddv = NSR['dd']; ADRS = NSR['DY'].adr; ADR_REF = float(ADRS[(ADRS.index >= '2019-01-01') & (ADRS.index <= '2021-12-31')].median())
def _walk_scaled(ix, j, d_, e, T, S, until_m=955, maxb=None):
    sc = float(ADRS[pd.Timestamp(ddv[ix[0]])]) / ADR_REF
    return _w0(ix, j, d_, e, e + (T - e) * sc, e + (S - e) * sc, until_m, maxb)
RA0 = NSR['ra_full2'](True); NSR['walk2'] = _walk_scaled; RA1 = NSR['ra_full2'](True); NSR['walk2'] = _w0
key = lambda T: list(zip(pd.to_datetime(T.day), T.m.astype(float)))
iRA = [i for i, (en, T_, u, yz) in enumerate(LEGS) if en == 'RA'][0]; Told = LEGS[iRA][1]
m0 = dict(zip(key(RA0), RA0.pts)); chk = np.array([Told.pts.iat[i] - m0.get(k_, np.nan) for i, k_ in enumerate(key(Told))])
print(f'RA rebuild check: old leg vs ra_full2 matched {np.isfinite(chk).mean():.0%}, pts difference median {np.nanmedian(chk):+.2f} (expected +0.50 cost credit), max |dev| {np.nanmax(np.abs(chk - np.nanmedian(chk))):.2f}')
cred = float(np.nanmedian(chk)); mp = dict(zip(key(RA1), zip(RA1.pts, RA1.mae, RA1.ce, RA1.cf)))
Tnew = Told.copy(); vals = [mp.get(k_) for k_ in key(Told)]
Tnew['pts'] = [v[0] + .5 * (sz_ > 0) if v else np.nan for v, sz_ in zip(vals, Told.sz.values)]; Tnew['mae'] = [v[1] if v else np.nan for v in vals]  # _c05 credits +.5 pts on taken trades only, mae untouched
Tnew['ce'] = [v[2] if v else 1.0 for v in vals]; Tnew['cf'] = [v[3] if v else 1.0 for v in vals]; Tnew = Tnew[Tnew.pts.notna()]
print(f'ADR ref (2019-21 median) {ADR_REF:.0f} pts -> RA bracket today = +75 / -50 at ADR {ADR_REF:.0f}; e.g. 2019 ADR {ADRS["2019"].median():.0f} -> +{75 * ADRS["2019"].median() / ADR_REF:.0f} / -{50 * ADRS["2019"].median() / ADR_REF:.0f}, 2025 ADR {ADRS["2025"].median():.0f} -> +{75 * ADRS["2025"].median() / ADR_REF:.0f} / -{50 * ADRS["2025"].median() / ADR_REF:.0f}')
BASE_OLD = list(_base); BASE_NEW = []
for (T_, u, yz), en in zip(_base, NAMES):
    if en == 'RA': T_ = Tnew
    BASE_NEW.append((T_, u, yz))
def era(y): return '2018-19' if y <= 2019 else '2020-21' if y <= 2021 else '2022' if y == 2022 else '2023' if y == 2023 else '2024-26'
ERAS = ['2018-19', '2020-21', '2022', '2023', '2024-26']
def split(y): return 'train' if 2019 <= y <= 2021 else 'test'
def yzm(T_, yz):
    if yz is None: return np.ones(len(T_))
    n, best, worst = yz; out = []
    for d_ in T_.day:
        v = DY[f'yz{n}p'].get(pd.Timestamp(d_), np.nan); b3 = t3(np.array([v]))[0]; out.append(1.5 if b3 == best else (.5 if b3 == worst else 1.0))
    return np.array(out)
OUT = {'REF_ATR': REF}
t0, t1 = pd.Timestamp('2018-02-01'), pd.Timestamp('2026-01-30'); allbd = pd.bdate_range(t0, t1); yrs = (t1 - t0).days / 365.25

starts = [k for k in range(NS) if t0 <= D_[k] <= pd.Timestamp('2025-10-31')]
def scaled(base_, ref):
    sp = []
    for (T_, u, yz), en in zip(base_, NAMES):
        T_ = T_.copy()
        if ref is not None and len(T_) and en != 'RULES': T_['sz'] = T_.sz.values * np.clip(ref / atr_on(T_.day), .25, 4.0)
        sp.append((T_, u, yz))
    return sp
def reset_g(): G['TPCFG'][0] = 'R2'; G['POL'].clear(); G['PAYMIN'][0] = 500.0; G['DLOCK']['e'] = 0; G['DLOCK']['f'] = 0; G['DSTOP'][0] = 1000.0
BASES = {'OLD': BASE_OLD, 'ATR': BASE_NEW}; SIZ = {'FIX': None, 'VOL': REF}
reset_g(); LE = {}; LF = {}
for b in BASES:
    for z in SIZ:
        if b == 'OLD' and z == 'VOL': continue
        sp = scaled(BASES[b], SIZ[z]); LE[(b, z)] = lists_cap(sp, 'e'); LF[(b, z)] = lists_cap(sp, 'f')
pct3 = lambda s: f'P10 {np.percentile(s, 10):,.0f} / median {np.median(s):,.0f} / P90 {np.percentile(s, 90):,.0f}'
OUTe = {}
# ---- QQQ options flags, known the day before
Oq = pd.read_csv('/home/claude/fartpie/options_greeks_daily_QQQ.csv', parse_dates=['date']).set_index('date').sort_index()
pcr = (Oq.put_volume / Oq.call_volume).rolling(5).mean()
def top3(x): return (x >= x.rolling(252, min_periods=126).quantile(2 / 3)).astype(float).where(x.rolling(252, min_periods=126).quantile(2 / 3).notna())
FL = {'SKEW': top3(Oq.skew_25d), 'PCV': top3(pcr)}
def lagged(ser, days):
    days = pd.to_datetime(pd.Series(days)).dt.normalize().values; pos = ser.index.searchsorted(days, side='left') - 1
    v = np.where(pos >= 0, ser.values[np.clip(pos, 0, None)], np.nan); age = (days - ser.index.values[np.clip(pos, 0, None)]) / np.timedelta64(1, 'D')
    return np.where((pos >= 0) & (age <= 7), v, np.nan)
# ---- taken trades per model (ATR bracket), VOL size, pts / ATR
TT = {}
for (T_, u, yz), en in zip(BASE_NEW, NAMES):
    if u <= 0 or not len(T_): continue
    X = T_.copy(); X['day'] = pd.to_datetime(X.day); X['yzm'] = yzm(X, yz); X = X[u * X.sz * X.yzm > 0].sort_values(['day', 'm']).reset_index(drop=True)
    X['atr'] = atr_on(X.day); X['pa'] = X.pts / X.atr; X['dirn'] = np.sign(X['dir']) if 'dir' in X else 1.0
    mult = np.clip(REF / X.atr, .25, 4.0) if en != 'RULES' else 1.0
    X['vol_e'] = np.minimum(u * X.sz * X.ce * X.yzm * mult, 1.75); X['vol_f'] = np.minimum(u * X.sz * X.cf * X.yzm * mult, 1.75)
    for f_, ser in FL.items(): X[f_] = lagged(ser, X.day)
    TT[en] = X
# ---- diagnostic
P = pd.concat([X.assign(model=en) for en, X in TT.items()]); P = P[P.day >= t0]; P['yr'] = P.day.dt.year
print('\nDIAGNOSTIC: pooled mean pts per ATR per trade by QQQ options flag (known the day before) x trade direction')
DIAG = {}
for f_ in ('SKEW', 'PCV'):
    for dn, dl in ((1, 'long'), (-1, 'short')):
        row = []
        for grp, sub in (('all', P), ('train', P[P.yr.between(2019, 2021)]), ('test', P[~P.yr.between(2019, 2021)])):
            q = sub[(sub.dirn == dn) & sub[f_].notna()]; on, off = q[q[f_] == 1].pa, q[q[f_] == 0].pa
            DIAG[(f_, dl, grp)] = on.mean() - off.mean(); row.append(f'{grp} on {on.mean():+.3f} (n {len(on)}) off {off.mean():+.3f} (n {len(off)}) diff {on.mean() - off.mean():+.3f}')
        print(f'  {f_:4s} {dl:5s}: ' + ' | '.join(row))
    for en, X in TT.items():
        q = X[(X.day >= t0) & X[f_].notna()]
        print(f'      {f_} {en:6s} ' + ' '.join(f"{dl} on {q[(q.dirn == dn) & (q[f_] == 1)].pa.mean():+.3f} off {q[(q.dirn == dn) & (q[f_] == 0)].pa.mean():+.3f} (n {((q.dirn == dn) & (q[f_] == 1)).sum()}/{((q.dirn == dn) & (q[f_] == 0)).sum()})" for dn, dl in ((1, 'long'), (-1, 'short'))))
OUTe['diag'] = DIAG
# ---- Kelly sizes
def kelly_sizes(c, cond=None):
    S = {}
    for en, X in TT.items():
        d_ = X.day.values; pa = X.pa.values; atr = X.atr.values; dn = X.dirn.values
        if cond == 'SKEW': bk = np.where(np.isnan(X.SKEW.values), -9, X.SKEW.values) * 1 + 0
        elif cond == 'PCV': bk = np.where(np.isnan(X.PCV.values), -9, X.PCV.values)
        elif cond == 'BOTH': bk = np.where(np.isnan(X.SKEW.values) | np.isnan(X.PCV.values), -9, X.SKEW.values * 2 + X.PCV.values)
        else: bk = None
        out = np.zeros(len(X)); j0 = 0
        for j in range(len(X)):
            while j0 < j and d_[j0] < d_[j]: j0 += 1          # trades 0..j0-1 are on earlier days
            h = slice(max(0, j0 - 60), j0); n = j0 - max(0, j0 - 60)
            if n < 20 or not np.isfinite(atr[j]) or atr[j] <= 0: out[j] = np.nan; continue
            mu0 = np.nanmean(pa[h]); s2 = np.nanvar(pa[h], ddof=1); mu = mu0
            if bk is not None and bk[j] != -9:
                lo = max(0, j0 - 120); same = (bk[lo:j0] == bk[j]) & (dn[lo:j0] == dn[j]); nb = int(same.sum())
                if nb: mu = (nb * np.nanmean(pa[lo:j0][same]) + 20 * mu0) / (nb + 20)
            out[j] = c * 2000.0 * mu / (s2 * atr[j] * 20.0) if mu > 0 else 0.0
        S[en] = out
    return S
def lists_from(S, phase):
    L = [[] for _ in range(NS)]
    for en, X in TT.items():
        s_ = S[en]
        for i, r_ in enumerate(X.itertuples()):
            k = kpos.get(pd.Timestamp(r_.day))
            if k is None: continue
            uu = s_[i]
            if not np.isfinite(uu): uu = r_.vol_e if phase == 'e' else r_.vol_f
            if uu > 0: L[k].append((r_.m if en not in ('ON+', 'ON-') else -1, ((min(uu, 1.75),), r_.pts, r_.mae, (r_.m, END[en]))))
    return [[x for _, x in sorted(z, key=lambda t: t[0])] for z in L]
kpos = G['kpos']; END = G['END']
Kpol = lambda c_, p_: float(max(c_, 0.0))
SZ = {}
SZ['K quarter'] = kelly_sizes(.25); SZ['K half'] = kelly_sizes(.5); SZ['K full'] = kelly_sizes(1.0)
tr_mask = {en: X.day.dt.year.between(2019, 2021).values for en, X in TT.items()}
num = sum(np.nansum(SZ['K full'][en][tr_mask[en]] * TT[en].atr.values[tr_mask[en]]) for en in TT); den = sum(np.nansum(TT[en].vol_e.values[tr_mask[en]] * TT[en].atr.values[tr_mask[en]]) for en in TT)
lam = den / num; SZ['K alloc'] = {en: v * lam for en, v in SZ['K full'].items()}; print(f'\nK alloc leverage factor (2019-21 $ risk matched to VOL/VOL): {lam:.2f} x full Kelly')
pass
print('average NQ per taken trade at full cushion, by year (VOL = deployed volatility-scaled):')
yrs_ = range(2018, 2026)
def avg_by_year(S):
    return {y: np.nanmean(np.concatenate([np.where(np.isfinite(S[en]), S[en], TT[en].vol_e.values)[TT[en].day.dt.year.values == y] for en in TT])) for y in yrs_}
print('  VOL         ' + ' '.join(f'{y} {v:.2f}' for y, v in {y: np.nanmean(np.concatenate([TT[en].vol_e.values[TT[en].day.dt.year.values == y] for en in TT])) for y in yrs_}.items()))
for k_ in SZ:
    zero = np.mean(np.concatenate([(SZ[k_][en] == 0) for en in TT])); print(f'  {k_:12s}' + ' '.join(f'{y} {v:.2f}' for y, v in avg_by_year(SZ[k_]).items()) + f' | skipped (mu <= 0) {zero:.0%}')
# ---- run
VAR = {'VOL/VOL': (LE[('ATR', 'VOL')], LF[('ATR', 'VOL')], E2, F0)}
for k_ in SZ: VAR[k_] = (lists_from(SZ[k_], 'e'), lists_from(SZ[k_], 'f'), E2 if k_ == 'K alloc' else Kpol, F0 if k_ == 'K alloc' else Kpol)
print('\nRESULTS (Lucid 50K; eval from every day 2018-02 .. 2025-10; net per eval = lifetime payouts - $90, starts to Jun 2024; one account at a time from each 2018 start day)')
for vn, (Le, Lf, pe, pf) in VAR.items():
    reset_g(); TRJ = {}
    def traj(k):
        if k not in TRJ:
            r, k2 = EV(Le, A, k, NS, pe, True)
            if r != 'pass': TRJ[k] = (r, k2, None, None, [])
            else: fr, k3, pays = FU(Lf, A, k2 + 1, NS, pf, True); TRJ[k] = (r, k2, fr, k3, pays)
        return TRJ[k]
    R = []
    for k in range(NS):
        if not (t0 <= D_[k] <= pd.Timestamp('2025-10-31')): continue
        r, k2, fr, k3, pays = traj(k); ce = k2 if r != 'pass' else (k3 if fr in ('lost', 'graduated') else NS - 1); mo = max((D_[min(ce, NS - 1)] - D_[k]).days, 1) / 30.44
        R.append(dict(start=D_[k], r=r, end=D_[min(k2, NS - 1)], net=sum(x for _, x in pays) - FEE, blown=(fr == 'lost' and not pays) if r == 'pass' else np.nan, mo=mo, rew=sum(x for _, x in pays) - FEE - MONTH * mo))
    R = pd.DataFrame(R); R['yr'] = R.start.dt.year; R['half'] = np.where(R.yr.between(2019, 2021), 'train', 'test')
    def st(sub, c): return sub.apply(lambda e: e.r if e.r in ('pass', 'fail') and (e.end - e.start).days <= c else 'running', axis=1).value_counts(normalize=True)
    ev = {g_: {c: st(R if g_ == 'all' else R[R.half == g_], c) for c in (30, 60, 90)} for g_ in ('all', 'train', 'test')}
    Q = R[R.start <= '2024-06-30']; tr, te = Q[Q.half == 'train'], Q[Q.half == 'test']
    rate = lambda q: q.rew.sum() / q.mo.sum() * 12
    CH = []
    for s0 in [k for k in range(NS) if t0 <= D_[k] <= pd.Timestamp('2018-12-31')]:
        s = s0; evs = []; pays = []
        while s < NS - 1:
            r, k2, fr, k3, pp = traj(s); evs.append(D_[s]); pays += [(D_[kp], x) for kp, x in pp]
            end = k2 if r != 'pass' else (k3 if fr in ('lost', 'graduated') else NS); s = (end if end is not None else NS) + 1
        yn = {y: sum(x for d, x in pays if d.year == y) - FEE * sum(d.year == y for d in evs) - MONTH * 12 for y in range(2019, 2026)}
        CH.append(dict(net_yr=np.mean(list(yn.values())), lose=sum(v < 0 for v in yn.values()), **{f'y{y}': v for y, v in yn.items()}))
    CH = pd.DataFrame(CH); OUTe[vn] = dict(R=R, CH=CH, ev=ev)
    print(f"  {vn:18s} eval 30/60/90 pass {ev['all'][30].get('pass', 0):.0%}/{ev['all'][60].get('pass', 0):.0%}/{ev['all'][90].get('pass', 0):.0%} fail90 {ev['all'][90].get('fail', 0):.0%} "
          f"(90d pass train {ev['train'][90].get('pass', 0):.0%} test {ev['test'][90].get('pass', 0):.0%}) | net/eval mean ${Q.net.mean():,.0f} (train ${tr.net.mean():,.0f} / test ${te.net.mean():,.0f}) "
          f"positive {(Q.net > 0).mean():.0%} | funded blown unpaid {Q.blown.mean():.0%} | RENEWAL $/slot-yr {rate(Q):,.0f} (train {rate(tr):,.0f} / test {rate(te):,.0f}, cycle {Q.mo.mean():.1f} mo) | one acct net/yr ${CH.net_yr.median():,.0f}, losing yrs {CH.lose.median():.0f}", flush=True)
    print('      one account by year: ' + ' '.join(f"{y} ${CH[f'y{y}'].median():,.0f}" for y in range(2019, 2026)))
pickle.dump(OUTe, open('/home/claude/data833/r892f.pkl', 'wb')); print(f'\nsaved /home/claude/data833/r892f.pkl | total {time.time() - t_0:.0f}s')
