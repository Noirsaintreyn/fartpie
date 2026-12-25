"""Report 892: proper stats for the old 8-model prop chart, rebuilt without FIG-V / UNI / walls (declared in IDEOLOGY.md before results).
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
# ---------------------------------------------------------------- (1) per model, 1 contract after costs
print(f'\n(1) PER MODEL, 1 contract after costs, {t0:%Y-%m} .. {t1:%Y-%m}, trades the deployed algo takes (size > 0). ATR = prior-day RTH ATR(14); ref (2019-21 median) {REF:.0f} pts')
rng = np.random.default_rng(892); rows = []; DLY = {}; TR = {}
for en, T_, u, yz in LEGS:
    X = T_.copy(); X['day'] = pd.to_datetime(X.day); X['yzm'] = yzm(X, yz); X = X[(X.day >= t0) & (X.day <= t1) & (u * X.sz * X.ce > 0)].sort_values(['day', 'm'])
    X['atr'] = atr_on(X.day); X['pa'] = X.pts / X.atr; X['nq'] = np.minimum(u * X.sz * X.ce * X.yzm, 1.75); X['usd'] = X.pts * X.nq * 20; TR[en] = X
    p = X.pts.values; bs = rng.choice(p, (5000, len(p))).mean(1); w, lo = p[p > 0].sum(), -p[p < 0].sum(); top = np.sort(p)[::-1][:max(1, int(round(.1 * len(p))))].sum()
    cum = np.cumsum(p); dd = float((cum - np.maximum.accumulate(cum)).min()); yr = X.day.dt.year
    r = dict(model=en, trades=len(X), per_yr=len(X) / yrs, win=float((p > 0).mean()), mean=float(p.mean()), median=float(np.median(p)), t=float(p.mean() / (p.std(ddof=1) / np.sqrt(len(p)))),
             ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5)), pf=float(w / lo), top10=float(top / p.sum()), maxdd=dd, pa=float(np.nanmean(X.pa)), tot=float(p.sum()),
             usd=float(X.usd.sum()), nq_med=float(X.nq.median()))
    for e in ERAS: m_ = yr.map(era) == e; r[f'm_{e}'] = float(p[m_.values].mean()) if m_.sum() else np.nan; r[f'pa_{e}'] = float(np.nanmean(X.pa.values[m_.values])) if m_.sum() else np.nan; r[f'n_{e}'] = int(m_.sum())
    for s_ in ('train', 'test'): m_ = (yr.map(split) == s_).values; r[f'm_{s_}'] = float(p[m_].mean()); r[f'pa_{s_}'] = float(np.nanmean(X.pa.values[m_])); r[f'n_{s_}'] = int(m_.sum())
    rows.append(r); DLY[en] = X.groupby('day').pts.sum().reindex(allbd).fillna(0.0)
M = pd.DataFrame(rows).sort_values('usd', ascending=False).reset_index(drop=True); OUT['M'] = M
for _, r in M.iterrows():
    print(f"  {r.model:6s} n {r.trades:4d} ({r.per_yr:4.0f}/yr) win {r.win:.0%} mean {r['mean']:+6.1f} median {r['median']:+6.1f} t {r.t:4.1f} CI [{r.ci_lo:+5.1f}, {r.ci_hi:+5.1f}] PF {r.pf:.2f} "
          f"top10% {r.top10:.0%} maxDD {r.maxdd:,.0f} pts | {r.pa:+.3f} ATR | " + ' '.join(f"{e} {r[f'm_{e}']:+.1f}({r[f'pa_{e}']:+.3f})" for e in ERAS) + f" | train {r.m_train:+.1f} test {r.m_test:+.1f}")
C = pd.DataFrame(DLY).corr(); OUT['corr'] = C
iu = np.triu_indices(len(C), 1); print(f'  daily correlation between models: mean {C.values[iu].mean():+.2f}, max {C.values[iu].max():+.2f} ({C.stack()[C.stack() < .999].idxmax()})')
ALL = pd.concat([X.assign(model=en) for en, X in TR.items()]); OUT['ALL'] = ALL
dp = ALL.groupby('day').pts.sum().reindex(allbd).fillna(0.0); dpa = ALL.groupby('day').pa.sum().reindex(allbd).fillna(0.0); du = ALL.groupby('day').usd.sum().reindex(allbd).fillna(0.0)
Yr = pd.DataFrame({'pts_day': dp.groupby(dp.index.year).mean(), 'atr_day': dpa.groupby(dp.index.year).mean(), 'usd_day': du.groupby(du.index.year).mean(),
                   'day_win': du[du != 0].groupby(du[du != 0].index.year).apply(lambda s: (s > 0).mean()), 'worst_day': du.groupby(du.index.year).min(),
                   'atr': ATRr.groupby(ATRr.index.year).median().reindex(range(2018, 2027))}); OUT['Yr'] = Yr
print('  stack by year (1 contract each: pts/day | in ATR units | deployed $/day | winning days | worst day $ | median ATR):')
for y, r in Yr.iterrows(): print(f'    {y}: {r.pts_day:5.1f} pts | {r.atr_day:+.3f} ATR | ${r.usd_day:5.0f} | {r.day_win:.0%} | ${r.worst_day:,.0f} | ATR {r.atr:.0f}')
cu = du.cumsum(); OUT['stream_maxdd'] = float((cu - cu.cummax()).min()); print(f'  deployed $ stream (no prop rules): max drawdown ${OUT["stream_maxdd"]:,.0f}')
# ---------------------------------------------------------------- Lucid harness runs, FIXED vs ADAPT
def spec_of(adapt):
    sp = []
    for (T_, u, yz), en in zip(_base, NAMES):
        T_ = T_.copy()
        if adapt and len(T_): T_['sz'] = T_.sz.values * np.clip(REF / atr_on(T_.day), .25, 4.0)
        sp.append((T_, u, yz))
    return sp
starts = [k for k in range(NS) if t0 <= D_[k] <= pd.Timestamp('2025-10-31')]
def run_variant(adapt):
    sp = spec_of(adapt); G['TPCFG'][0] = 'R2'; G['POL'].clear(); G['PAYMIN'][0] = 500.0; G['DLOCK']['e'] = 0; G['DLOCK']['f'] = 0; G['DSTOP'][0] = 1000.0
    LE_, LF_ = lists_cap(sp, 'e'), lists_cap(sp, 'f'); TRJ = {}
    def traj(k):
        if k not in TRJ:
            r, k2 = EV(LE_, A, k, NS, E2, True)
            if r != 'pass': TRJ[k] = (r, k2, None, None, [])
            else: fr, k3, pays = FU(LF_, A, k2 + 1, NS, F0, True); TRJ[k] = (r, k2, fr, k3, pays)
        return TRJ[k]
    return traj
RES = {}
for lab, adapt in (('FIXED', False), ('ADAPT', True)):
    tt = time.time(); traj = run_variant(adapt); E = []
    for k in range(NS):
        if D_[k] < t0: continue
        r, k2, fr, k3, pays = traj(k)
        E.append(dict(k=k, start=D_[k], ev=r, ev_end=D_[min(k2, NS - 1)], fu=fr, fu_end=None if k3 is None else D_[min(k3, NS - 1)], pays=[(D_[kp], float(x)) for kp, x in pays]))
    RES[lab] = (pd.DataFrame(E), traj); print(f'\n{lab}: {len(E)} eval paths simulated in {time.time() - tt:.0f}s', flush=True)
OUT['RES'] = {k: v[0] for k, v in RES.items()}
def ev_status(e, c):
    if e.ev in ('pass', 'fail') and (e.ev_end - e.start).days <= c: return e.ev
    return 'running'
def fu_status(e, c):
    f0 = e.ev_end + pd.Timedelta(days=1); paid = any((d - f0).days <= c for d, _ in e.pays)
    if paid: return 'paid'
    if e.fu in ('lost',) and (e.fu_end - f0).days <= c: return 'blown'
    return 'running'
for lab in ('FIXED', 'ADAPT'):
    E = RES[lab][0]; S = E[E.start <= '2025-10-31'].copy(); S['yr'] = S.start.dt.year; S['era'] = S.yr.map(era); S['split'] = S.yr.map(split)
    print(f'\n(2) {lab}: one eval bought on every trading day {S.start.min():%Y-%m-%d} .. {S.start.max():%Y-%m-%d} ({len(S)} starts): passed / failed / still running')
    tab = {}
    for grp, sub in [('all', S)] + [(g, S[S.split == g]) for g in ('train', 'test')] + [(g, S[S.era == g]) for g in ERAS]:
        st = {c: sub.apply(lambda e: ev_status(e, c), axis=1).value_counts(normalize=True) for c in (30, 60, 90)}; tab[grp] = st
        print(f'  {grp:8s} (n {len(sub):4d}) ' + ' | '.join(f"{c}d pass {st[c].get('pass', 0):4.0%} fail {st[c].get('fail', 0):4.0%} run {st[c].get('running', 0):4.0%}" for c in (30, 60, 90)) +
              f" | ever {(sub.ev == 'pass').mean():.0%}")
    OUT[f'ev_{lab}'] = tab
    P = E[(E.ev == 'pass')].copy(); P['f0'] = P.ev_end + pd.Timedelta(days=1); P90 = P[P.f0 <= '2025-10-31']; P12 = P[P.f0 <= '2024-12-31'].copy()
    print(f'(3) {lab}: funded accounts (every passed eval): {len(P90)} with 90 days of data, {len(P12)} with 12+ months')
    ft = {}
    for c in (30, 60, 90):
        v = P90.apply(lambda e: fu_status(e, c), axis=1).value_counts(normalize=True); ft[c] = v
    print('  ' + ' | '.join(f"{c}d after funding: paid {ft[c].get('paid', 0):4.0%} blown unpaid {ft[c].get('blown', 0):4.0%} running unpaid {ft[c].get('running', 0):4.0%}" for c in (30, 60, 90)))
    P12['n12'] = P12.apply(lambda e: sum((d - e.f0).days <= 365 for d, _ in e.pays), axis=1); P12['usd12'] = P12.apply(lambda e: sum(x for d, x in e.pays if (d - e.f0).days <= 365), axis=1)
    P12['grad'] = P12.fu == 'graduated'; P12['life_mo'] = P12.apply(lambda e: min(12.0, max(.5, ((e.fu_end if e.fu in ('lost', 'graduated') else e.f0 + pd.Timedelta(days=365)) - e.f0).days / 30.44)), axis=1)
    pct = lambda s: f'P10 {np.percentile(s, 10):,.0f} / median {np.median(s):,.0f} / P90 {np.percentile(s, 90):,.0f}'
    print(f'  first 12 months funded: payouts {pct(P12.n12)} | $ {pct(P12.usd12)} | $ per funded month {pct(P12.usd12 / P12.life_mo)} | no payout {(P12.n12 == 0).mean():.0%} | graduated (5 payouts) {P12.grad.mean():.0%}')
    OUT[f'fu_{lab}'] = dict(ft=ft, P12=P12[['start', 'f0', 'n12', 'usd12', 'life_mo', 'grad']])
    Q = E[E.start <= '2024-06-30'].copy(); Q['net'] = Q.pays.map(lambda p: sum(x for _, x in p)) - FEE
    print(f'  net per eval bought (lifetime payouts - ${FEE:.0f}, starts to Jun 2024, n {len(Q)}): {pct(Q.net)} | mean ${Q.net.mean():,.0f} | positive {(Q.net > 0).mean():.0%}')
    for grp, sub in [(g, Q[Q.start.dt.year.map(split) == g]) for g in ('train', 'test')] + [(g, Q[Q.start.dt.year.map(era) == g]) for g in ERAS]:
        print(f'    {grp:8s} n {len(sub):4d} mean ${sub.net.mean():6,.0f} positive {(sub.net > 0).mean():4.0%} pass-ever {(sub.ev == "pass").mean():4.0%}')
    OUT[f'net_{lab}'] = Q[['start', 'ev', 'net']]
    # (4) one account at a time from every 2018 start day
    traj = RES[lab][1]; CH = []
    for s0 in [k for k in range(NS) if t0 <= D_[k] <= pd.Timestamp('2018-12-31')]:
        s = s0; evs = []; pays = []
        while s < NS - 1:
            r, k2, fr, k3, pp = traj(s); evs.append(D_[s]); pays += [(D_[kp], x) for kp, x in pp]
            end = k2 if r != 'pass' else (k3 if fr in ('lost', 'graduated') else NS); s = (end if end is not None else NS) + 1
        yr_net = {y: sum(x for d, x in pays if d.year == y) - FEE * sum(d.year == y for d in evs) - MONTH * 12 for y in range(2019, 2026)}
        pd_ = sorted(d for d, _ in pays); gaps = np.diff([D_[s0]] + pd_ + [D_[NS - 1]]) / np.timedelta64(1, 'D')
        CH.append(dict(start=D_[s0], evals=len(evs), npay=len(pays), paid=sum(x for _, x in pays), net_yr=np.mean(list(yr_net.values())), lose_yrs=sum(v < 0 for v in yr_net.values()),
                       maxgap=float(gaps.max()), **{f'y{y}': v for y, v in yr_net.items()}))
    CH = pd.DataFrame(CH); OUT[f'chain_{lab}'] = CH
    print(f'(4) {lab}: one account at a time, re-run from each of {len(CH)} start days in 2018 (fees ${FEE:.0f}/eval + ${MONTH:.0f}/month), 2019-25:')
    print(f'  net per year {pct(CH.net_yr)} | losing years (of 7) {pct(CH.lose_yrs)} | longest gap without a payout (days) {pct(CH.maxgap)} | payouts {pct(CH.npay)}')
    print('  net by year, median across start days (P10 .. P90): ' + ' '.join(f"{y} ${CH[f'y{y}'].median():,.0f} ({np.percentile(CH[f'y{y}'], 10):,.0f}..{np.percentile(CH[f'y{y}'], 90):,.0f})" for y in range(2019, 2026)))
    f0r = CH.iloc[0]; print(f"  the old chart's path (start {f0r.start:%Y-%m-%d}): net/yr ${f0r.net_yr:,.0f}, losing years {f0r.lose_yrs}, longest gap {f0r.maxgap:.0f} d, percentile of net/yr {(CH.net_yr < f0r.net_yr).mean():.0%}")
# ---------------------------------------------------------------- (6) Topstep / MFFU through the 890 engine (eval only, deployed sizes, no E2 de-risk)
sys.path.insert(0, '/home/claude/fartpie/xs'); import prop_eval_engine as PE; from prop_rules import RULEBOOK, V, STEP
FO = set(pd.to_datetime(open('/home/claude/fartpie/xs/nq_context_guards.py').read().split("FOMC = pd.to_datetime('''")[1].split("'''")[0].split()))
def trades_890(adapt):
    TD = [[] for _ in range(NS)]; kp = {d: i for i, d in enumerate(D_)}
    for en, T_, u, yz in LEGS:
        X = T_.copy(); X['day'] = pd.to_datetime(X.day).dt.normalize(); X['yzm'] = yzm(X, yz); X = X[u * X.sz * X.ce > 0]
        mult = np.clip(REF / atr_on(X.day), .25, 4.0) if adapt else np.ones(len(X))
        for r_, mu in zip(X.itertuples(), mult):
            k = kp.get(r_.day)
            if k is None or not np.isfinite(mu): continue
            mic = min(u * r_.sz * r_.ce * r_.yzm * mu, 1.75) * 10; TD[k].append((r_.m if en not in ('ON+', 'ON-') else -1, dict(pts=r_.pts * mic, path=np.array([[max(r_.pts, 0.0), r_.mae, r_.pts]]) * mic, pts_fomc=None, path_fomc=None)))
    return [[t for _, t in sorted(z, key=lambda q: q[0])] for z in TD]
LUCID = V(firm='LucidFlex', plan='Flex (890 reference)', eff_from='2018-01-01', steps=[STEP(dd='EOD_TRAIL_RT', lock=1e9, dll=1000.0, dll_mode='soft', consistency=.5, min_days=0)])
VERS = [LUCID, [v for v in RULEBOOK if v['plan'] == 'Combine 1-step, TopstepX (no DLL)'][0], [v for v in RULEBOOK if v['plan'] == 'Rapid'][0]]
print('\n(6) 890 engine, eval only, deployed sizes (no E2 de-risk), one eval on every trading day to Oct 2025: pass / fail / running at 30 / 60 / 90 days')
O6 = {}
for lab, adapt in (('FIXED', False), ('ADAPT', True)):
    TD = trades_890(adapt)
    for v in VERS:
        R = []
        for k in starts:
            rr = PE.run_eval(v, TD, D_, k, 1, FO, horizon_days=90, resets=False); R.append(dict(yr=D_[k].year, **{f's{c}': PE.status_at(rr, D_, k, c) for c in (30, 60, 90)}))
        R = pd.DataFrame(R); O6[(lab, v['firm'] + ' ' + v['plan'])] = R
        f = lambda s, x: (s == x).mean(); tr, te = R[R.yr.between(2019, 2021)], R[~R.yr.between(2019, 2021)]
        print(f"  {lab:5s} {v['firm'] + ' ' + v['plan']:42s} " + ' | '.join(f"{c}d {f(R[f's{c}'], 'pass'):4.0%}/{f(R[f's{c}'], 'fail'):4.0%}/{f(R[f's{c}'], 'running'):4.0%}" for c in (30, 60, 90)) +
              f" | 90d pass train {f(tr.s90, 'pass'):.0%} test {f(te.s90, 'pass'):.0%}", flush=True)
OUT['O6'] = O6
pickle.dump(OUT, open('/home/claude/data833/r892.pkl', 'wb')); print(f'\nsaved /home/claude/data833/r892.pkl | total {time.time() - t_0:.0f}s')
