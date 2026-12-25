"""Report 892c: per-phase sizing (eval FIX/VOL x funded FIX/VOL), each phase tested on its own, then chained. Built on 892b: OLD (fixed points / fixed contracts) vs CORRECT rules (RA bracket x ADR/ref, equal-$-risk sizing except RULES); otherwise = report 892 proper stats for the old 8-model prop chart, rebuilt without FIG-V / UNI / walls (declared in IDEOLOGY.md before results).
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
OUTc = {}
# (a) eval on its own
EVR = {}
print('\n(a) EVAL ON ITS OWN: one eval on every trading day 2018-02 .. 2025-10; passed / failed / running')
for key in LE:
    reset_g(); R = []
    for k in range(NS):
        if D_[k] < t0: continue
        r, k2 = EV(LE[key], A, k, NS, E2, True); R.append(dict(k=k, start=D_[k], r=r, k2=k2, end=D_[min(k2, NS - 1)]))
    R = pd.DataFrame(R); EVR[key] = R; S = R[R.start <= '2025-10-31'].copy(); S['yr'] = S.start.dt.year
    def st(sub, c): return sub.apply(lambda e: e.r if e.r in ('pass', 'fail') and (e.end - e.start).days <= c else 'running', axis=1).value_counts(normalize=True)
    lab = f'{key[0]} bracket, {key[1]} contracts'; print(f'  {lab}')
    for grp, sub in [('all', S), ('train', S[S.yr.between(2019, 2021)]), ('test', S[~S.yr.between(2019, 2021)])] + [(e, S[S.yr.map(era) == e]) for e in ERAS]:
        v = {c: st(sub, c) for c in (30, 60, 90)}; OUTc[('ev', key, grp)] = v
        print(f'    {grp:8s} (n {len(sub):4d}) ' + ' | '.join(f"{c}d pass {v[c].get('pass', 0):4.0%} fail {v[c].get('fail', 0):4.0%} run {v[c].get('running', 0):4.0%}" for c in (30, 60, 90)))
# (b) funded on its own: a funded account started on every trading day
FUR = {}
print('\n(b) FUNDED ON ITS OWN: a funded account started on every trading day 2018-02 .. 2025-10 (12-month stats: starts to 2024-12)')
for key in LF:
    reset_g(); R = []
    for k in range(NS):
        if D_[k] < t0: continue
        fr, k3, pays = FU(LF[key], A, k, NS, F0, True); R.append(dict(start=D_[k], fr=fr, end=D_[min(k3, NS - 1)], pays=[(D_[kp], float(x)) for kp, x in pays]))
    R = pd.DataFrame(R); FUR[key] = R; S = R[R.start <= '2025-10-31'].copy(); S['yr'] = S.start.dt.year
    def fst(e, c):
        if any((d - e.start).days <= c for d, _ in e.pays): return 'paid'
        if e.fr == 'lost' and (e.end - e.start).days <= c: return 'blown'
        return 'running'
    lab = f'{key[0]} bracket, {key[1]} contracts'; print(f'  {lab}')
    for grp, sub in [('all', S), ('train', S[S.yr.between(2019, 2021)]), ('test', S[~S.yr.between(2019, 2021)])] + [(e, S[S.yr.map(era) == e]) for e in ERAS]:
        v = {c: sub.apply(lambda e: fst(e, c), axis=1).value_counts(normalize=True) for c in (30, 60, 90)}; OUTc[('fu', key, grp)] = v
        T12 = sub[sub.start <= '2024-12-31']
        n12 = T12.apply(lambda e: sum((d - e.start).days <= 365 for d, _ in e.pays), axis=1); u12 = T12.apply(lambda e: sum(x for d, x in e.pays if (d - e.start).days <= 365), axis=1)
        print(f'    {grp:8s} (n {len(sub):4d}) ' + ' | '.join(f"{c}d paid {v[c].get('paid', 0):4.0%} blown {v[c].get('blown', 0):4.0%} run {v[c].get('running', 0):4.0%}" for c in (30, 60, 90)) +
              (f" | 12m: no payout {(n12 == 0).mean():4.0%}, $ mean {u12.mean():6,.0f} ({pct3(u12)}), graduated {(T12.fr == 'graduated').mean():.0%}" if len(T12) else ''))
        OUTc[('fu12', key, grp)] = (n12, u12)
# (c) chained
VARS = {'OLD (fixed bracket, FIX/FIX)': (('OLD', 'FIX'), ('OLD', 'FIX')), 'FIX/FIX': (('ATR', 'FIX'), ('ATR', 'FIX')), 'VOL/VOL': (('ATR', 'VOL'), ('ATR', 'VOL')),
        'FIX/VOL': (('ATR', 'FIX'), ('ATR', 'VOL')), 'VOL/FIX': (('ATR', 'VOL'), ('ATR', 'FIX'))}
print('\n(c) CHAINED (eval sizing / funded sizing; RA bracket ATR-scaled unless OLD). Net per eval = lifetime payouts - $90, starts to Jun 2024. One account at a time from each 2018 start day.')
for vn, (ke, kf) in VARS.items():
    reset_g(); TRJ = {}
    def traj(k):
        if k not in TRJ:
            r, k2 = EV(LE[ke], A, k, NS, E2, True)
            if r != 'pass': TRJ[k] = (r, k2, None, None, [])
            else: fr, k3, pays = FU(LF[kf], A, k2 + 1, NS, F0, True); TRJ[k] = (r, k2, fr, k3, pays)
        return TRJ[k]
    Q = []
    for k in range(NS):
        if not (t0 <= D_[k] <= pd.Timestamp('2024-06-30')): continue
        r, k2, fr, k3, pays = traj(k); Q.append(dict(start=D_[k], ev=r, net=sum(x for _, x in pays) - FEE, blown=(fr == 'lost' and not pays) if r == 'pass' else np.nan))
    Q = pd.DataFrame(Q); tr = Q[Q.start.dt.year.between(2019, 2021)]; te = Q[~Q.start.dt.year.between(2019, 2021)]
    CH = []
    for s0 in [k for k in range(NS) if t0 <= D_[k] <= pd.Timestamp('2018-12-31')]:
        s = s0; evs = []; pays = []
        while s < NS - 1:
            r, k2, fr, k3, pp = traj(s); evs.append(D_[s]); pays += [(D_[kp], x) for kp, x in pp]
            end = k2 if r != 'pass' else (k3 if fr in ('lost', 'graduated') else NS); s = (end if end is not None else NS) + 1
        yn = {y: sum(x for d, x in pays if d.year == y) - FEE * sum(d.year == y for d in evs) - MONTH * 12 for y in range(2019, 2026)}
        pd_ = sorted(d for d, _ in pays); gaps = np.diff([D_[s0]] + pd_ + [D_[NS - 1]]) / np.timedelta64(1, 'D')
        CH.append(dict(net_yr=np.mean(list(yn.values())), lose=sum(v < 0 for v in yn.values()), gap=gaps.max(), **{f'y{y}': v for y, v in yn.items()}))
    CH = pd.DataFrame(CH); OUTc[('chain', vn)] = (Q, CH)
    print(f'  {vn:30s} net/eval {pct3(Q.net)} mean ${Q.net.mean():6,.0f} positive {(Q.net > 0).mean():4.0%} (train mean ${tr.net.mean():,.0f} / test ${te.net.mean():,.0f}) | '
          f'funded blown unpaid {Q.blown.mean():.0%} | one account net/yr median ${CH.net_yr.median():,.0f} (P10 ${np.percentile(CH.net_yr, 10):,.0f}), losing yrs median {CH.lose.median():.0f}, longest wait median {CH.gap.median():.0f} d')
    print('      by year (median across start days): ' + ' '.join(f"{y} ${CH[f'y{y}'].median():,.0f}" for y in range(2019, 2026)))
pickle.dump(OUTc, open('/home/claude/data833/r892c.pkl', 'wb')); print(f'\nsaved /home/claude/data833/r892c.pkl | total {time.time() - t_0:.0f}s')
