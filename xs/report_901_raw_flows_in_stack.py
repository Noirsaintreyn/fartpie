"""Report 901: Russell fade / OPEX Friday PM / post-crash rebound as raw legs in the NOW prop stack. Built on 898: Bucket 2 / 1h ORB+VWAP (897) added to the NOW prop stack. Built on 896: fixed points vs volatility-scaled (both with the 15m-vector flow models), Lucid today + rules in force at the time (890 rulebook). Built on 895: chart stats for OLD / VOL-VOL / NOW (VOL-VOL + 15m-vector flow legs, 894 P15 base .5). Built on 894: forced-flow days paired with the 5m / 15m NQ vector vs raw window legs. Built on 893b (post-hoc measure): renewal $ per account slot per year added; V1 x.5 and V2 x.5 added. Report 893: forced-flow legs (month-end fix PM / AM, turn of month) and flow gates inside the volatility-scaled prop stack. Built on 892e: minor (fractional) Kelly sizing on the prop cushion, and QQQ put skew / put-call volume as Kelly edge conditioners. Built on 892c: per-phase sizing (eval FIX/VOL x funded FIX/VOL), each phase tested on its own, then chained. Built on 892b: OLD (fixed points / fixed contracts) vs CORRECT rules (RA bracket x ADR/ref, equal-$-risk sizing except RULES); otherwise = report 892 proper stats for the old 8-model prop chart, rebuilt without FIG-V / UNI / walls (declared in IDEOLOGY.md before results).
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
OUT3 = {}; kpos = G['kpos']; END = G['END']
Nq = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet'); Nq = Nq[Nq.rth].copy(); Nq['day'] = pd.to_datetime(Nq.day); Nq = Nq.sort_values('dt')
GB = {d: g for d, g in Nq.groupby('day')}
def leg_trade(day, a, b, dr, cost=1.0):
    g = GB.get(pd.Timestamp(day))
    if g is None or not dr: return None
    x = g[(g.m >= a) & (g.m < b)]
    if len(x) < 3 or x.roll.any(): return None
    e = x.open.iat[0]; xx = x.close.iat[-1]
    adv = (x.low.min() - e) if dr > 0 else (e - x.high.max())
    return dict(day=pd.Timestamp(day), m=int(a), dir=int(dr), pts=dr * (xx - e) - cost, mae=min(adv, dr * (xx - e)) - cost)
EVm = pd.read_pickle('/home/claude/data883/events883.pkl'); EVm = EVm[(EVm.ld >= '2017-11-01') & (EVm.ld <= '2026-01-31')]
def fixmin(r): return int(r.fix.hour * 60 + r.fix.minute)
LEGS3 = {'MEPM': [], 'MEAM': [], 'TOM': []}
for r in EVm.itertuples():
    t_ = leg_trade(r.ld, fixmin(r), 960, -int(np.sign(r.rel))); t_ and LEGS3['MEPM'].append(t_)
    t_ = leg_trade(r.ld, 570, fixmin(r), -int(np.sign(r.spym))); t_ and LEGS3['MEAM'].append(t_)
days_ = pd.DatetimeIndex(sorted(GB)); first3 = pd.Series(days_, index=days_).groupby(days_.to_period('M')).apply(lambda s: list(s.iloc[:3]))
for lst in first3:
    for d in lst: t_ = leg_trade(d, 570, 960, 1); t_ and LEGS3['TOM'].append(t_)
sys.path.insert(0, '/home/claude/wt_main'); import expmove as EMV
Nb = Nq.set_index('dt').sort_index()
def vec_trades(tf):
    if tf == 5: q = Nb[['open', 'high', 'low', 'close', 'roll']].copy()
    else:
        g = Nb.groupby([Nb.index.normalize(), pd.Grouper(freq=f'{tf}min', origin='start_day', offset='9h30min')])
        q = g.agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), roll=('roll', 'max')).dropna(subset=['close']); q.index = q.index.get_level_values(1)
    reg, lv, at_, _ = EMV.run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q)))); reg = np.asarray(reg)
    c, hi, lo = q.close.values, q.high.values, q.low.values; day = q.index.normalize().values; last = np.r_[day[1:] != day[:-1], True]; rows = []
    for i in range(201, len(q)):
        sd = 1 if (reg[i] == 1 and reg[i - 1] != 1) else -1 if (reg[i] == -1 and reg[i - 1] != -1) else 0
        if not sd or last[i] or q.roll.iat[i]: continue
        j = i + 1
        while j < len(q) and reg[j] == reg[i] and not last[j] and day[j] == day[i]: j += 1
        if j >= len(q) or day[j] != day[i]: continue
        gross = sd * (c[j] - c[i]); adv = (lo[i + 1:j + 1].min() - c[i]) if sd > 0 else (c[i] - hi[i + 1:j + 1].max())
        en = q.index[i] + pd.Timedelta(f'{tf}min')
        rows.append(dict(t=q.index[i], day=pd.Timestamp(day[i]), endm=en.hour * 60 + en.minute, side=sd, pts=gross - 1.0, mae=min(adv, gross) - 1.0))
    return pd.DataFrame(rows)
LDm = {pd.Timestamp(r.ld): (fixmin(r), -int(np.sign(r.rel)), -int(np.sign(r.spym))) for r in EVm.itertuples()}
TOMs = set(pd.Timestamp(d) for lst in first3 for d in lst)
for tf in (15, 5):
    VT = vec_trades(tf); VT = VT[VT.day >= t0 - pd.Timedelta('5D')]
    fm = VT.day.map(lambda d: LDm.get(d, (None,))[0]); pmd = VT.day.map(lambda d: LDm.get(d, (0, 0, 0))[1]); amd = VT.day.map(lambda d: LDm.get(d, (0, 0, 0))[2])
    isld = VT.day.isin(list(LDm)); fixd = np.where(isld, fm.fillna(660), 660).astype(float)
    pmw = (VT.endm > fixd) & (VT.endm <= 945); amw = (VT.endm >= 585) & (VT.endm <= fixd); allw = (VT.endm >= 585) & (VT.endm <= 945)
    sel = {f'MEPM-V{tf}': isld & pmw & (VT.side == pmd), f'MEAM-V{tf}': isld & amw & (VT.side == amd), f'TOM-V{tf}': VT.day.isin(list(TOMs)) & allw & (VT.side == 1)}
    other = {f'MEPM-V{tf}': ~isld & pmw, f'MEAM-V{tf}': ~isld & amw, f'TOM-V{tf}': ~VT.day.isin(list(TOMs)) & allw & (VT.side == 1)}
    for k_, msk in sel.items():
        X = VT[msk].copy(); X['m'] = X.endm; X['dir'] = X.side; LEGS3[k_] = X[['day', 'm', 'dir', 'pts', 'mae']].to_dict('records'); OTH = VT[other[k_] & (VT.day >= t0)]
        LEGS3[k_ + '_other'] = OTH
BASEK = {'MEPM': 1.0, 'MEAM': 1.0, 'TOM': .5}; BASEK.update({k_: 1.0 for k_ in LEGS3 if '-V' in k_ and not k_.endswith('_other')})
print('\nLEGS ALONE (1 NQ contract, 1.0 pt cost), Feb 2018 .. Jan 2026; for paired legs: same-window flips on other days alongside')
for k_ in [k for k in list(LEGS3) if not k.endswith('_other')]:
    X = pd.DataFrame(LEGS3[k_]); X['atr'] = atr_on(X.day); X['size'] = BASEK[k_] * np.clip(REF / X.atr, .25, 4.0); X = X[X.day >= t0]; LEGS3[k_] = X
    p = X.pts.values; yr = X.day.dt.year; tr = yr.between(2019, 2021)
    oth = LEGS3.get(k_ + '_other'); ot = f" | other days n {len(oth)} {oth.pts.mean():+.1f}" if oth is not None else ''
    print(f"  {k_:9s} n {len(p):3d} mean {p.mean():+6.1f} median {np.median(p):+6.1f} t {p.mean() / p.std(ddof=1) * np.sqrt(len(p)):4.1f} win {(p > 0).mean():.0%} | per ATR {np.mean(X.pts / X.atr):+.3f} | "
          f"train {p[tr.values].mean():+.1f} (n {tr.sum()}) test {p[~tr.values].mean():+.1f} | " + ' '.join(f"{e} {p[(yr.map(era) == e).values].mean():+.1f}" for e in ERAS) + f" | worst mae {X.mae.min():.0f}" + ot)
def add_legs(L, names, mult):
    out = []
    for k in range(NS):
        z = [((-1 if p[1] == 'N' else p[0]), (th, net, mae, p)) for th, net, mae, p in L[k]]; out.append(z)
    for n_ in names:
        for r in LEGS3[n_].itertuples():
            k = kpos.get(pd.Timestamp(r.day))
            if k is None or not np.isfinite(r.size): continue
            out[k].append((r.m, ((min(r.size * mult, 1.75),), r.pts, r.mae, (r.m, 960))))
    return [[x for _, x in sorted(z, key=lambda t: t[0])] for z in out]
LE0, LF0 = LE[('ATR', 'VOL')], LF[('ATR', 'VOL')]
def V_(names, mult): return (add_legs(LE0, names, mult), add_legs(LF0, names, mult))
NEWL = ['MEPM-V15', 'MEAM-V15', 'TOM-V15']
def add_legs2(L, names, mult, fixed):
    out = []
    for k in range(NS): out.append([((-1 if p[1] == 'N' else p[0]), (th, net, mae, p)) for th, net, mae, p in L[k]])
    for n_ in names:
        for r in LEGS3[n_].itertuples():
            k = kpos.get(pd.Timestamp(r.day)); sz_ = 1.0 if fixed else r.size
            if k is None or not np.isfinite(sz_): continue
            out[k].append((r.m, ((min(sz_ * mult, 1.75),), r.pts, r.mae, (r.m, 960))))
    return [[x for _, x in sorted(z, key=lambda t: t[0])] for z in out]
DAYS5 = pd.DatetimeIndex(sorted(GB)); P5 = pd.Series(np.arange(len(DAYS5)), index=DAYS5)
def px_at(d, m, field='open'):
    g = GB.get(pd.Timestamp(d)); x = g[g.m == m] if g is not None else None
    return float(x[field].iat[0]) if x is not None and len(x) else np.nan
NEW = {'RUSF': [], 'OPEXPM': [], 'CRASHPM': []}
for y in range(2014, 2027):
    lf = pd.date_range(f'{y}-06-01', f'{y}-06-30', freq='W-FRI')[-1]; cand = DAYS5[DAYS5 <= lf]
    if not len(cand) or cand[-1].year != y or P5[cand[-1]] + 1 >= len(DAYS5): continue
    rd = cand[-1]; nd = DAYS5[P5[rd] + 1]; mv = px_at(rd, 955, 'close') - px_at(rd, 930, 'open')
    if np.isfinite(mv) and mv != 0: t_ = leg_trade(nd, 570, 630, -int(np.sign(mv))); t_ and NEW['RUSF'].append(t_)
for per, grp in pd.Series(DAYS5, index=DAYS5).groupby(DAYS5.to_period('M')):
    fr = pd.date_range(per.start_time, per.end_time, freq='W-FRI')
    if len(fr) < 3: continue
    c_ = grp[grp <= fr[2]]
    if not len(c_): continue
    od = c_.iloc[-1]; mv = px_at(od, 715, 'close') - px_at(od, 570, 'open')
    if np.isfinite(mv) and mv != 0: t_ = leg_trade(od, 720, 960, int(np.sign(mv))); t_ and NEW['OPEXPM'].append(t_)
Yq = pd.read_pickle('/home/claude/data883/yf883_daily.pkl')['QQQ'].Close.copy(); Yq.index = pd.to_datetime(Yq.index).tz_localize(None).normalize(); rq = Yq.pct_change()
for d in rq[rq <= -.03].index:
    nxt = DAYS5[DAYS5 > d]
    if len(nxt): t_ = leg_trade(nxt[0], 630, 960, 1); t_ and NEW['CRASHPM'].append(t_)
CAND = {}
for k_, L in NEW.items():
    X = pd.DataFrame(L); X['day'] = pd.to_datetime(X.day); X['atr'] = atr_on(X.day); X['size'] = .5 * np.clip(REF / X.atr, .25, 4.0); X['mae_c'] = X.mae
    X = X[(X.day >= t0) & (X.day <= t1)]; CAND[k_] = X[['day', 'm', 'pts', 'mae_c', 'size']].dropna()
    p = CAND[k_].pts; yr = CAND[k_].day.dt.year; tr = yr.between(2019, 2021)
    print(f"  {k_:8s} n {len(p):3d} mean {p.mean():+6.1f} pts (t {p.mean() / p.std(ddof=1) * np.sqrt(len(p)):.2f}, win {(p > 0).mean():.0%}) | train {p[tr].mean():+.1f} (n {tr.sum()}) test {p[~tr].mean():+.1f} | worst mae {CAND[k_].mae_c.min():.0f} | size NQ median {CAND[k_]['size'].median():.2f}")
def add_df(L, X):
    out = []
    for k in range(NS): out.append([((-1 if p[1] == 'N' else p[0]), (th, net, mae, p)) for th, net, mae, p in L[k]])
    for r in X.itertuples():
        k = kpos.get(pd.Timestamp(r.day))
        if k is None or not np.isfinite(r.size): continue
        out[k].append((r.m, ((min(r.size, 1.75),), r.pts, r.mae_c, (r.m, 960))))
    return [[x for _, x in sorted(z, key=lambda t: t[0])] for z in out]
NEWL = ['MEPM-V15', 'MEAM-V15', 'TOM-V15']
LEn, LFn = add_legs2(LE0, NEWL, .5, False), add_legs2(LF0, NEWL, .5, False)
ALL3 = pd.concat(list(CAND.values()))
VAR = {'N0 NOW': (LEn, LFn), 'N + RUSF': (add_df(LEn, CAND['RUSF']), add_df(LFn, CAND['RUSF'])), 'N + OPEXPM': (add_df(LEn, CAND['OPEXPM']), add_df(LFn, CAND['OPEXPM'])),
       'N + CRASHPM': (add_df(LEn, CAND['CRASHPM']), add_df(LFn, CAND['CRASHPM'])), 'N + all three': (add_df(LEn, ALL3), add_df(LFn, ALL3))}
def evst(e, c): return e.ev if e.ev in ('pass', 'fail') and (e.ev_end - e.start).days <= c else 'running'
OUT = {}
print('\nLUCID 50K, eval on every day 2018-02 .. 2025-10; renewal = long-run $ per account slot per year (starts to Jun 2024)')
for vn, (Le, Lf) in VAR.items():
    reset_g(); TRJ = {}
    def traj(k):
        if k not in TRJ:
            r, k2 = EV(Le, A, k, NS, E2, True)
            if r != 'pass': TRJ[k] = (r, k2, None, None, [])
            else: fr, k3, pays = FU(Lf, A, k2 + 1, NS, F0, True); TRJ[k] = (r, k2, fr, k3, pays)
        return TRJ[k]
    R = []
    for k in range(NS):
        if D_[k] < t0: continue
        r, k2, fr, k3, pays = traj(k); ce = k2 if r != 'pass' else (k3 if fr in ('lost', 'graduated') else NS - 1)
        R.append(dict(start=D_[k], ev=r, ev_end=D_[min(k2, NS - 1)], net=sum(x for _, x in pays) - FEE, blown=(fr == 'lost' and not pays) if r == 'pass' else np.nan, mo=max((D_[min(ce, NS - 1)] - D_[k]).days, 1) / 30.44))
    R = pd.DataFrame(R); R['rew'] = R.net - MONTH * R.mo; E = R[R.start <= '2025-10-31'].copy(); E['yr'] = E.start.dt.year
    v90 = E.apply(lambda e: evst(e, 90), axis=1); v30 = E.apply(lambda e: evst(e, 30), axis=1); v60 = E.apply(lambda e: evst(e, 60), axis=1)
    Q = R[R.start <= '2024-06-30']; qt = Q.start.dt.year.between(2019, 2021); rate = lambda q: q.rew.sum() / q.mo.sum() * 12; OUT[vn] = R
    print(f"  {vn:14s} eval pass 30/60/90 {(v30 == 'pass').mean():.0%}/{(v60 == 'pass').mean():.0%}/{(v90 == 'pass').mean():.0%} fail90 {(v90 == 'fail').mean():.0%} | funded blown unpaid {Q.blown.mean():.0%} | "
          f"net/eval train ${Q[qt].net.mean():,.0f} / test ${Q[~qt].net.mean():,.0f} | RENEWAL ${rate(Q):,.0f}/slot-yr (train ${rate(Q[qt]):,.0f} / test ${rate(Q[~qt]):,.0f})", flush=True)
pickle.dump(dict(OUT=OUT, CAND=CAND), open('/home/claude/data833/r901.pkl', 'wb')); print(f'saved | total {time.time() - t_0:.0f}s')
