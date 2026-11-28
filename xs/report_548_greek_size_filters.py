"""Report 548 (Nov 28 2026): Rey: use the Greeks as SIZE filters on the saved best prop model (variant J), not new legs. DECLARED BEFORE RESULTS. Mechanism: trend/flip legs (RA, V15a) work when dealers amplify moves (prior-day QQQ net gamma NEGATIVE) and fight dealer pinning (gamma POSITIVE). Schemes: (1) x0.5 on RA/V15a when gamma>0, (2) x1.25 when gamma<0, (3) both, (4) x0.5 on all five daytime legs when gamma>0, (5) the single worst Greek third on the 2018-21 leg diagnostic (data-chosen: selection risk) x0.5. Adopt only if net/eval rises in BOTH eras and pass and paid-once do not fall in either. Same 50K one-account Lucid sim as reports 39/547 (J reproduces). Prior-day flags (shift 1)."""
"""NOV 14 2026 ADD-ON TEST (declared before results): the add-ons from the model book (chain strong-inv funded .25, VA-B eval .5/.25, INV-F[HIGH] funded .25, gap sizing already in I), an ALIGN BOOST (RA/V15a x1.25/1.5 on days an add-on signal points the same way) and a WIN-RATE LEVERAGE rule (x1.5 on any add-on leg whose win rate beats the base daytime legs in BOTH eras), vs variant I; same sim as report_36; metrics: days start->pass, funded->1st payout, start->1st payout. Earlier: CHAIN (ICT/ICC sweep->MSS+FVG->limit, xs/report_17_icc_chain.py) ADDED AS AN 8TH LEG at 0.5 contract (5 MNQ) to the current best (variant I), vs variant I alone. 50K one account, Lucid caps, eval and funded, same sim as report_gap. Declared before results.
NZ ROLE ACCOUNT with a tight stop and a daily loss limit (STOP / LDL env vars, defaults 25 / 40; Nov 10 2026, declared before results). Same sim as report_noise_only.
NOISE-AREA MOMENTUM ALONE ON A 50K ACCOUNT (NZ only, no S6): NOISE-AREA MOMENTUM AS A NEW ENGINE (ET clock fixed - the CSV is Central time) ADDED TO S6 + ROOM RULE, 50K one-account stats, Lucid caps. Declared before results: engine NZ = noise-area momentum (rules in xs/nq_noise_onwide.py: sigma from 14 prior sessions, decisions at HH:00/HH:30 10:00-15:30, exit when the close crosses max(UB, VWAP) / min(LB, VWAP), reverse on the opposite band, hard stop 40, flat 15:55, cost 0.5 pt), size u = 0.5 (5 MNQ at sz 1), no filters. Earlier: DELAYED ENTRY ON BAND CONFIRMATION (RA) + ONE-ACCOUNT STATS. Rule (declared before results): bad states skipped (RA, V15a); RA flips that start INSIDE the noise area are not taken at the flip but at the open after the first 5m close beyond the band in the trade direction, up to the 11:30 bar, then the normal RA exit (stop 50 / target 75 / flat 12:00); none by 11:30 = no trade. V15a unchanged (its exit rules are not reproduced here). ORB / NOISE-BAND STATE SIZING ON THE VECTOR ENGINES (RA, V15a) - declared before results, rule fixed from the early period (RA 2018-21, V15a 2014-21): skip flips that enter with price already beyond the opposite OR (15m) or the opposite noise band (both were worse in the early period too); good = beyond the noise band or beyond the OR in the trade direction. Lucid contract caps applied. CAPPED SIM - Lucid contract limits applied. FLEET OF 10 EVALS / 5 FUNDED WITH A HELD RESERVE (Nov 10 2026, declared before results): up to 10 accounts held (evals + passed-but-waiting), at most 5 trading funded at once, passed accounts beyond 5 wait in a reserve queue and go funded when a slot opens (ASSUMES Lucid lets a passed account wait unactivated - check). Buy 2 evals per payout up to 10 total, then replace whenever an account fails or goes funded-dead. Compare with the 5-slot plan. RAMP-UP POLICY (Nov 10 2026, declared before results): start with ONE Lucid 50K eval, after each payout buy 2 more (up to 5 slots), once 5 are full buy a replacement whenever one falls out. Room rule, cost 0.5 pt. Copied setup from report_room_cost05.py. Earlier: Nov 10 2026: COST 0.5 PT INSTEAD OF 1.0 (+0.5 pt added back on every trade taken) and a gentler overnight-range variant (wide x1.25 only), same report as xs/report_t4_e2.py. Earlier: SAME REPORT AS xs/report_t4_e2.py, with the Rule A trail variant replaced by OVERNIGHT-RANGE SIZING (xs/nq_edge_hunt.py flag, applied to the daytime engines RA / M1 / R1 / RULES / V15a; the overnight legs untouched). Original docstring: FULL LUCID FLEX 50K REPORT - current system vs + room rule (eval E2) vs + room rule + Rule A 3x-ATR trail (T4). Funded sizing as now (F0).
Per eval (started every 2nd trading day; 2018-21 and 2022-25 starts), timing (start -> pass, PASS -> FIRST PAYOUT on the funded account, between payouts),
one account at a time from 2018, the 5-account fleet from 2018 (payouts a month, months with 0 / >= 2, $ a month, losing, worst, by year) and 24 starts 2022-23."""
_t = open('/home/claude/fartpie/xs/trail_tiers.py').read(); exec(_t[:_t.rindex("if __name__ == '__main__':")])
import os; STOP = float(os.environ.get('STOP', 25)); LDL = float(os.environ.get('LDL', 40))
if __name__ == '__main__':
    V = run_sig2('s_vector'); Vg = V[~hig(V)].copy(); RA_ = RAs[(RAs.sz > 0)].copy()
    REF = V[V.day >= '2018-02-01'].join(feats(V[V.day >= '2018-02-01'])); q_ = REF[pd.to_datetime(REF.day).dt.year < 2022].mv30; cut = q_.quantile(1 / 3); SL = {}
    for key, T_ in (('V15a', Vg), ('RA', RA_)):
        F = T_.join(feats(T_)); SL[key] = set(zip(pd.to_datetime(F[F.mv30 < cut].day), F[F.mv30 < cut].m))
    base = []
    for en, (T_, u, yz) in zip(NAMES, variant(True, relm)):
        T_ = T_.copy()
        if en in SL: T_.loc[np.array([(pd.Timestamp(d), mm_) in SL[en] for d, mm_ in zip(T_.day, T_.m)]), 'sz'] = 0.0
        base.append((T_, u, yz))
    import pandas as _pd
    _Dn = _pd.read_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/nq_days.pkl'); _on = _Dn.OH - _Dn.OL; _WD = (_on > _on.shift(1).rolling(20).quantile(2 / 3))
    def _ow(T_, en):
        T_ = T_.copy()
        if en in ('RA', 'M1', 'R1', 'RULES', 'V15a'):
            d = _pd.to_datetime(T_.day); w = _WD.reindex(d).values; ok = np.asarray(d <= _pd.Timestamp('2026-01-30'))
            T_['sz'] = T_.sz.values * np.where(ok, np.where(w == True, 1.5, 0.5), 1.0)
        return T_
    def _c05(T_): T_ = T_.copy(); T_['pts'] = T_.pts.values + .5 * (T_.sz.values > 0); return T_
    base_c = [(_c05(T_), u, yz) for T_, u, yz in base]
    def _w125(T_, en):
        T_ = _c05(T_)
        if en in ('RA', 'M1', 'R1', 'RULES', 'V15a'):
            d = _pd.to_datetime(T_.day); w = _WD.reindex(d).values; ok = np.asarray(d <= _pd.Timestamp('2026-01-30')); T_['sz'] = T_.sz.values * np.where(ok & (w == True), 1.25, 1.0)
        return T_
    base_w = [(_w125(T_, en), u, yz) for en, (T_, u, yz) in zip(NAMES, base)]
    LOCK['on'] = False; import os; TIER = os.environ.get('TIER', '50K'); A = ACCX[TIER]; fee = A['fee']; E2, F0 = EP['E2 harder de-risk'], FP['F0 x1']
    END = {'RA': 720, 'V15a': 720, 'M1': 960, 'R1': 960, 'RULES': 960, 'ON+': 'N', 'ON-': 'N'}
    def lists_cap(spec, phase):
        L = [[] for _ in range(NS)]
        for (T_, u, yzrule), en in zip(spec, NAMES):
            if u <= 0: continue
            for r_ in T_.itertuples():
                k = kpos.get(pd.Timestamp(r_.day))
                if k is None: continue
                uu = u * r_.sz * (r_.ce if phase == 'e' else r_.cf)
                if yzrule is not None:
                    n, best, worst = yzrule; v = DY[f'yz{n}p'].get(pd.Timestamp(r_.day), np.nan); b3 = t3(np.array([v]))[0]; uu *= 1.5 if b3 == best else (.5 if b3 == worst else 1.0)
                if uu > 0: L[k].append((r_.m if en not in ('ON+', 'ON-') else -1, ((min(uu, 1.75),), r_.pts, r_.mae, (r_.m, END[en]))))
        return [[x for _, x in sorted(z, key=lambda t: t[0])] for z in L]
    def cap_eval(A): return 40 if TIER == '50K' else 100
    def cap_fund(A, prof):
        if TIER == '50K': return 20 if prof < 1000 else 30 if prof < 2000 else 40
        return 40 if prof < 1000 else 50 if prof < 2000 else 60 if prof < 3000 else 80 if prof < 4500 else 100
    def run_day_c(L, k, st, mll, scale, mult, cap):
        cum = 0.0; bal = st['bal']; opn = []                                   # (window end, contracts) of trades still open
        for th, net, mae, p in L[k]:
            if cum <= -1000 * scale: break
            n = max(1, int(round(10 * th[0] * scale * mult)))
            if cap is not None:
                m0, we = p; night = (we == 'N')
                opn = [(w, c) for w, c in opn if (w == 'N') == night and (night or w > m0)]
                room = cap - sum(c for _, c in opn)
                if room <= 0: continue
                n = min(n, room); opn.append((we, n))
            mm = 2.0 * n
            if bal + cum + mae * mm <= st['floor']: return st['floor'] - bal, True
            cum += net * mm
        return cum, False
    def EV(L, A, s, end, pol, capped):
        st = dict(bal=0.0, floor=-A['mll'], peak=0.0); best = 0.0
        for k in range(s, end):
            cu = (st['bal'] - st['floor']) / A['mll']; pr = st['bal'] / A['target']
            pnl, br = run_day_c(L, k, st, A['mll'], A['scale'], pol(cu, pr), cap_eval(A) if capped else None)
            if br: return 'fail', k
            st['bal'] += pnl; best = max(best, pnl)
            if st['bal'] >= A['target'] and best <= .5 * st['bal']: return 'pass', k
            if st['floor'] < 100: st['peak'] = max(st['peak'], st['bal']); st['floor'] = min(max(st['floor'], st['peak'] - A['mll']), 100.0)
        return 'open', end
    def FU(L, A, s, end, pol, capped):
        st = dict(bal=0.0, floor=-A['mll'], peak=0.0); fixed = False; pays = []; wins = 0; since = 0.0
        for k in range(s, end):
            cu = (st['bal'] - st['floor']) / A['mll']
            pnl, br = run_day_c(L, k, st, A['mll'], A['scale'], pol(cu, len(pays)), cap_fund(A, st['bal']) if capped else None)
            if br: return 'lost', k, pays
            st['bal'] += pnl; since += pnl; wins += pnl >= A['qday']; b = st['bal']
            if not fixed: st['peak'] = max(st['peak'], b); st['floor'] = min(max(st['floor'], st['peak'] - A['mll']), 100.0)
            if wins >= 5 and b > 0 and (not pays or since > 0):
                amt = min(.5 * b, A['cap'])
                if amt >= 500:
                    pays.append((k, .9 * amt)); st['bal'] -= amt; st['floor'] = 100.0; fixed = True; wins = 0; since = 0.0
                    if len(pays) >= 5: return 'graduated', k, pays
        return 'open', end, pays
    def sim(k0, per_payout=2, max_acc=10, max_fund=5, stagger=0):
        global CAP
        cash = 0.0; oop = 0.0; ev = []; res = []; fu = []; pq = []; P = {}; Fe = {}; NP = {}; full_k = None; resc = 0; full = False; pend = []
        def buy(k):
            nonlocal cash, oop
            if cash >= fee: cash -= fee
            else: oop += fee - cash; cash = 0.0
            r, k2 = EV(LE_, A, k, NS, E2, CAP); ev.append((k2 if r in ('pass', 'fail') else NS, r)); mo = D_[k].to_period('M'); Fe[mo] = Fe.get(mo, 0) + fee
        def go_funded(k, st):
            fr, k3, pays = FU(LF_, A, st, NS, F0, CAP); fu.append(NS if fr == 'open' else k3)
            for kk_, x in pays: heapq.heappush(pq, (kk_, x))
        buy(k0)
        for k in range(k0 + 1, NS):
            mo = D_[k].to_period('M'); got = 0
            while pq and pq[0][0] == k:
                kk_, x = heapq.heappop(pq); cash += x; got += 1; P[mo] = P.get(mo, 0) + x; NP[mo] = NP.get(mo, 0) + 1
            fu = [e for e in fu if e >= k]
            done = [e for e in ev if e[0] <= k]; ev = [e for e in ev if e[0] > k]
            for _, r in done:
                if r == 'pass': res.append(1)
            while res and len(fu) < max_fund: res.pop(0); go_funded(k, k + 1)
            nacc = len(ev) + len(res) + len(fu)
            if full:
                while len(ev) + len(res) + len(fu) < max_acc and cash >= fee: buy(k)
            else:
                for _ in range(got * per_payout):
                    if len(ev) + len(res) + len(fu) < max_acc and cash >= fee: buy(k)
                if not (ev or res or fu) and not pq: buy(k); resc += 1
                if len(ev) + len(res) + len(fu) >= max_acc: full = True; full_k = k
        months = pd.period_range(D_[k0].to_period('M'), D_[NS - 2].to_period('M'), freq='M')
        N_ = pd.Series({m: P.get(m, 0.0) - Fe.get(m, 0.0) for m in months}); C_ = pd.Series({m: NP.get(m, 0) for m in months})
        return N_, C_, oop, full_k, resc, P
    _o = open('xs/orb_noise_vector.py').read(); NS_ = {}; exec(_o[:_o.index("OUT, NAMES = pickle.load")], NS_); Gd, SIGd, Od, PCd = NS_['G'], NS_['SIG'], NS_['O'], NS_['PC']
    def noise_day(day, cost=0.5, stop=40.0):
        g = Gd[day]; sg = SIGd.loc[day]; o = Od[day]; pc = PCd[day] if np.isfinite(PCd[day]) else o; rows = []; pos = 0; e = None; em = None; worst = 0.0; pend = None
        idx = list(g.index)
        for j, t in enumerate(idx):
            b = g.loc[t]
            if pend is not None: pos, e, em, worst = pend, b.o, t, 0.0; pend = None
            if pos != 0:
                lo = (b.l - e) * pos if pos > 0 else (e - b.h); worst = min(worst, lo)
                if lo <= -stop: rows.append((day, em, pos, -stop - cost, worst - cost)); pos = 0; continue
            if j == len(idx) - 1:
                if pos != 0: rows.append((day, em, pos, (b.c - e) * pos - cost, worst - cost)); pos = 0
                break
            if (t + 5) % 30 != 0 or t + 5 < 600 or t + 5 > 930 or not np.isfinite(sg.get(t, np.nan)): continue
            ub, lb = max(o, pc) * (1 + sg[t]), min(o, pc) * (1 - sg[t]); c_ = b.c; vw = b.vw; nxt = g.o[idx[j + 1]]
            if pos == 1 and c_ < max(ub, vw): rows.append((day, em, 1, nxt - e - cost, worst - cost)); pos = 0
            elif pos == -1 and c_ > min(lb, vw): rows.append((day, em, -1, e - nxt - cost, worst - cost)); pos = 0
            if pos == 0 and c_ > ub: pend = 1
            elif pos == 0 and c_ < lb: pend = -1
        return rows
    allr = []
    for dd in sorted(Gd):
        if dd < pd.Timestamp('2014-02-01') or dd > pd.Timestamp('2026-01-30'): continue
        run_ = 0.0
        for r_ in sorted(noise_day(dd, stop=STOP), key=lambda r: r[1]):
            if run_ <= -LDL: break
            run_ += r_[3]; allr.append(r_)
    NZ = pd.DataFrame(allr, columns=['day', 'm', 'dir', 'pts', 'mae']); NZ['sz'] = 1.0; NZ['ce'] = 1.0; NZ['cf'] = 1.0
    pdp = NZ.groupby('day').pts.sum().reindex(sorted(d_ for d_ in Gd if pd.Timestamp('2014-02-01') <= d_ <= pd.Timestamp('2026-01-30'))).fillna(0)
    print(f'  NZ engine: {len(NZ)} trades; pts/day (1 contract) 2014-21 {pdp[pdp.index < "2022-01-01"].mean():+.2f} | 2022-26 {pdp[pdp.index >= "2022-01-01"].mean():+.2f}', flush=True)
    for sd, nm in ((1, 'long'), (-1, 'short')):
        z = NZ[NZ.dir == sd]; print(f'    {nm}: {len(z)} trades, avg {z.pts.mean():+.2f} pts | 2014-21 {z.pts[z.day < "2022-01-01"].mean():+.2f} | 2022-26 {z.pts[z.day >= "2022-01-01"].mean():+.2f}')
    NAMES = list(NAMES) + ['NZ', 'CH', 'KH']; END['NZ'] = 960; END['CH'] = 955; END['KH'] = 955
    S6 = list(base_c); Z0 = [(T_, 0.0, yz) for T_, u, yz in S6]; NZl = NZ[NZ.dir > 0].copy()
    NZl = NZ[NZ.dir > 0].copy()
    import sys as _s; _s.path.insert(0, '/home/claude/fartpie/xs'); import nz_core as _Z
    def _state(d, m):
        d = pd.Timestamp(d)
        if d not in _Z.A or d not in _Z.SI: return 0
        jb = int((m - 570) // 5) - 1; o, h, l, c, v, vw = _Z.A[d][0]
        if jb < 1 or jb >= len(c) or np.isnan(c[jb]): return 0
        sg = _Z.SIG[_Z.SI[d]]
        if not np.isfinite(sg[jb]): return 0
        op = _Z.OPEN[d]; pc = _Z.PC[d] if np.isfinite(_Z.PC[d]) else op; ub, lb = max(op, pc) * (1 + sg[jb]), min(op, pc) * (1 - sg[jb])
        return 1 if c[jb] > ub else -1 if c[jb] < lb else 0
    def band_boost(spec, f_with, f_in):
        out = []
        for (T_, u, yz), en in zip(spec, NAMES[:-1]):
            if en in ('RA', 'V15a') and 'dir' in T_.columns:
                T_ = T_.copy(); b = np.array([_state(d, m) for d, m in zip(T_.day, T_.m)]); w = (b * T_.dir.values > 0)
                T_['sz'] = T_.sz.values * np.where(w, f_with, np.where(b == 0, f_in, 1.0))
            out.append((T_, u, yz))
        return out
    NZf = NZ.copy(); NZf['ce'] = 0.0; NZfl = NZf[NZf.dir > 0].copy()
    _gp = (_Dn.gap.abs() / _Dn.rng20.shift(1)); _gr = _gp.rolling(252, min_periods=120).rank(pct=True)
    def gapmul(spec, lo, hi):
        out = []
        for (T_, u, yz), en in zip(spec, NAMES[:-1]):
            if en in ('RA', 'M1', 'R1', 'RULES', 'V15a'):
                T_ = T_.copy(); r = _gr.reindex(_pd.to_datetime(T_.day)).values
                T_['sz'] = T_.sz.values * np.where(r <= .33, lo, np.where(r >= .67, hi, 1.0))
            out.append((T_, u, yz))
        return out
    _C = _pd.read_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/amt_models_T.pkl'); _C = _C[_C.model == 'VA-B']; CH = pd.DataFrame(dict(day=pd.to_datetime(_C.d), m=_C.m.astype(float), dir=_C.dr, pts=_C.pts, mae=_C.mae)); CH['sz'] = 1.0; CH['ce'] = 1.0; CH['cf'] = 1.0
    def _mk(f):
        _K = pd.read_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'+f); H = pd.DataFrame(dict(day=pd.to_datetime(_K.d), m=_K.m.astype(float), dir=_K.dr, pts=_K.pts, mae=_K.mae)); H['sz']=1.0; H['ce']=1.0; H['cf']=1.0; return H
    KH = _mk('ibb_high.pkl'); KW = _mk('invf_high.pkl')
    def _v(H,e,f): X=H.copy(); X['ce']=e; X['cf']=f; return X
    KHe = KH.copy(); KHe['cf']=0.0; KHf = KH.copy(); KHf['ce']=0.0
    CHe = CH.copy(); CHe['cf'] = 0.0; CHf = CH.copy(); CHf['ce'] = 0.0
    _I = gapmul(S6, 0.5, 1.0) + [(NZ, 0.0, None)]
    CHs = _mk('icc_strong.pkl'); CHs = CHs[CHs.day <= pd.Timestamp('2026-01-30')]
    def _wr(H):
        e = H[H.day < '2022-01-01']; l = H[H.day >= '2022-01-01']; return (e.pts > 0).mean(), (l.pts > 0).mean(), e.pts.mean(), l.pts.mean(), len(e), len(l)
    bt = pd.concat([T_[T_.sz > 0][['day', 'pts']] for (T_, u, yz), en in zip(S6, NAMES[:-1]) if en in ('RA', 'M1', 'R1', 'RULES', 'V15a')]); bt['day'] = pd.to_datetime(bt.day)
    bw = ((bt[bt.day < '2022-01-01'].pts > 0).mean(), (bt[bt.day >= '2022-01-01'].pts > 0).mean())
    print(f'  WIN RATES (pts>0): base daytime legs 2018-21 {bw[0]:.0%} | 2022+ {bw[1]:.0%}')
    LEGS = {'chain strong-inv': CHs, 'VA-B': CH, 'INV-F[HIGH]': KW, 'IB-B[HIGH]': KH}; HI = {}
    for nm_, H_ in LEGS.items():
        w = _wr(H_); HI[nm_] = (w[0] > bw[0]) and (w[1] > bw[1])
        print(f'    {nm_:18s} n {w[4]}/{w[5]} | win {w[0]:.0%}/{w[1]:.0%} | avg pts {w[2]:+.1f}/{w[3]:+.1f} | win rate above base in both eras: {HI[nm_]}')
    DIRS = {}
    for H_ in (CHs, CH, KW):
        for d_, r_ in zip(H_.day, H_.dir): DIRS.setdefault(pd.Timestamp(d_), set()).add(int(r_))
    def align_boost(spec, f):
        out = []
        for (T_, u, yz), en in zip(spec, NAMES[:-1]):
            if en in ('RA', 'V15a') and 'dir' in T_.columns:
                T_ = T_.copy(); al = np.array([int(dd) in DIRS.get(pd.Timestamp(d), set()) for d, dd in zip(T_.day, T_.dir.values)])
                T_['sz'] = T_.sz.values * np.where(al, f, 1.0)
            out.append((T_, u, yz))
        return out
    _I = gapmul(S6, 0.5, 1.0) + [(NZ, 0.0, None)]
    lev = lambda nm_, base_: base_ * (1.5 if HI[nm_] else 1.0)
    STK = [(_v(CHs, 0, 1), .25, None), (_v(CH, 1, 0), .25, None), (_v(KW, 0, 1), .25, None)]
    STKL = [(_v(CHs, 0, 1), lev('chain strong-inv', .25), None), (_v(CH, 1, 0), lev('VA-B', .25), None), (_v(KW, 0, 1), lev('INV-F[HIGH]', .25), None)]
    Q=pd.read_csv("/mnt/user-data/uploads/fartpie/data/theta_feat2/QQQ.csv",parse_dates=["date"]).set_index("date").sort_index(); Q.index=Q.index.normalize()
    GX=pd.read_csv("xs/ext/gex/QQQ.csv",parse_dates=["date"]).set_index("date").net_gex.sort_index(); GX.index=GX.index.normalize()
    FL=pd.DataFrame({"gexv":GX.shift(1),"R_gex":GX.rolling(252,min_periods=120).rank(pct=True).shift(1)})
    for c_ in ("charm","vanna","pc_vol","skew","dex"): FL["R_"+c_]=Q[c_].rolling(252,min_periods=120).rank(pct=True).shift(1).reindex(FL.index)
    END["KWx"]=955; Jb=align_boost(_I,1.25); K0=STKL[2]; J_spec=Jb+[STKL[0],STKL[1],(K0[0],0.0,None)]; NAMES=list(NAMES)+["KWx"]
    TREND=("RA","V15a"); DAYL=("RA","M1","R1","RULES","V15a")
    def legflag(T_,col): return FL[col].reindex(pd.to_datetime(T_.day).dt.normalize().values).values
    # ---- leg-level diagnostic (declared): pts per trade of RA+V15a by flag third; cuts from 2018-21 ----
    P=pd.concat([T_[T_.sz>0][["day","pts"]].assign(**{c:legflag(T_[T_.sz>0],c) for c in ("gexv","R_gex","R_charm","R_vanna","R_pc_vol","R_skew","R_dex")}) for i,(T_,u,yz) in enumerate(J_spec) if i<len(NAMES) and NAMES[i] in TREND]); P["day"]=pd.to_datetime(P.day); P=P[P.day>=pd.Timestamp("2018-02-01")].dropna(subset=["gexv"]); trm=P.day<pd.Timestamp("2022-01-01")
    def tt_(x): x=x.dropna(); return x.mean()/(x.std()/np.sqrt(len(x))) if len(x)>2 and x.std()>0 else float("nan")
    def cl(m): return " | ".join(f"n{int((m&mk).sum()):4d} {P[m&mk].pts.mean():+6.1f}(t{tt_(P[m&mk].pts):+.1f})" for mk in (trm,~trm))
    print("\nLEG DIAGNOSTIC RA+V15a pts/trade (1 contract, net of 0.5) by prior-day flag, 2018-21 | 2022-26")
    print("  ALL           ",cl(P.pts>-1e9)); print("  gamma POS     ",cl(P.gexv>0)); print("  gamma NEG     ",cl(P.gexv<0))
    worst=None
    for c_ in ("R_gex","R_charm","R_vanna","R_pc_vol","R_skew","R_dex"):
        lo_,hi_=P.loc[trm,c_].quantile([1/3,2/3]); print(f"  {c_:9} TOP {cl(P[c_]>hi_)}   BOT {cl(P[c_]<=lo_)}")
        for side,mm_ in (("TOP",P[c_]>hi_),("BOT",P[c_]<=lo_)):
            v=P[mm_&trm].pts.mean()
            if mm_.sum()>0 and (worst is None or v<worst[0]): worst=(v,c_,side,lo_,hi_)
    print("  worst third on TRAIN (data-chosen, selection risk):",worst[1:3],round(worst[0],1))
    wc,ws,wlo,whi=worst[1],worst[2],worst[3],worst[4]
    def mul(spec,fn,legs=TREND):
        out=[]
        for i,(T_,u,yz) in enumerate(spec):
            en=NAMES[i] if i<len(NAMES) else None
            if en in legs and "dir" in T_.columns:
                T_=T_.copy(); T_["sz"]=T_.sz.values*fn(T_)
            out.append((T_,u,yz))
        return out
    g_pos=lambda f: (lambda T_: np.where(legflag(T_,"gexv")>0,f,1.0)); g_neg=lambda f: (lambda T_: np.where(legflag(T_,"gexv")<0,f,1.0))
    g_both=lambda a,b: (lambda T_: np.where(legflag(T_,"gexv")>0,a,np.where(legflag(T_,"gexv")<0,b,1.0)))
    def wfn(T_):
        x=legflag(T_,wc); m=(x>whi) if ws=="TOP" else (x<=wlo); return np.where(m,0.5,1.0)
    SPS={"J (saved best)":J_spec,
     "J + RA/V15a x0.5 when prior-day gamma POSITIVE":mul(J_spec,g_pos(.5)),
     "J + RA/V15a x1.25 when gamma NEGATIVE":mul(J_spec,g_neg(1.25)),
     "J + RA/V15a x0.5 gamma POS and x1.25 gamma NEG":mul(J_spec,g_both(.5,1.25)),
     "J + all 5 daytime legs x0.5 when gamma POSITIVE":mul(J_spec,g_pos(.5),DAYL),
     f"J + RA/V15a x0.5 on worst train third ({wc} {ws})":mul(J_spec,wfn)}
    k22, k25 = int(np.searchsorted(D_, pd.Timestamp("2022-01-01"))), int(np.searchsorted(D_, pd.Timestamp("2025-07-01")))
    def one_acct(LE_, LF_):
        TRJ = {}
        def traj(k):
            if k not in TRJ:
                r, k2 = EV(LE_, A, k, NS, E2, True)
                if r != 'pass': TRJ[k] = (r, k2 if r == 'fail' else NS, [], None)
                else: fr, k3, pays = FU(LF_, A, k2 + 1, NS, F0, True); TRJ[k] = (r, NS if fr == 'open' else k3, pays, k2)
            return TRJ[k]
        res = []
        for pl, S_ in (('2018-21 starts', range(0, k22, 2)), ('2022-25 starts', range(k22, k25, 2))):
            tr_ = [(s, traj(s)) for s in S_]; pas = np.mean([t[0] == 'pass' for _, t in tr_]); paid = np.mean([len(t[2]) > 0 for _, t in tr_]); ppe = np.mean([len(t[2]) for _, t in tr_])
            allp = [x for _, t in tr_ for _, x in t[2]]; net = np.mean([sum(x for _, x in t[2]) for _, t in tr_]) - fee
            dp = np.median([t[3] - s + 1 for s, t in tr_ if t[0] == 'pass']); dfp = np.median([t[2][0][0] - t[3] for s, t in tr_ if t[2]]); dfirst = np.median([t[2][0][0] - s + 1 for s, t in tr_ if t[2]])
            gaps = [b[0] - a[0] for _, t in tr_ for a, b in zip(t[2][:-1], t[2][1:])]
            res.append(f'    {pl}: pass {pas:.0%} | paid once {paid:.0%} | payouts/eval {ppe:.2f} ({1 / ppe:.2f} evals per payout) | avg payout ${np.mean(allp):,.0f} | net ${net:,.0f}/eval | days: start->pass {dp:.0f}, funded->1st payout {dfp:.0f}, start->1st payout {dfirst:.0f}, between {np.median(gaps):.0f}')
        s = 0; chain = []
        while s < NS - 1:
            r, end, pays, _ = traj(s); chain.append(pays); s = end + 1
        run_ = mx = 0
        for p_ in chain: run_ = run_ + 1 if not p_ else 0; mx = max(mx, run_)
        res.append(f'    one account at a time 2018-26: {len(chain)} evals, {sum(len(p_) for p_ in chain)} payouts, longest run without a payout {mx} evals')
        return res
    print(f'\n=== 50K, ONE ACCOUNT (per eval started every 2nd trading day), Lucid caps, room rule, cost 0.5 pt ===', flush=True)
    for nm, sp in SPS.items():
        LE_, LF_ = lists_cap(sp, 'e'), lists_cap(sp, 'f'); print(f'  {nm}'); print('\n'.join(one_acct(LE_, LF_)), flush=True)
