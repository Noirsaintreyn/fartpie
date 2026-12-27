"""Report 904: LucidFlex purchase options (DLL on / off x 40% / 50% consistency, Oct 2026 reset prices) and fast-pass ideas from Rey's PDF (S. Reaboi, 'LucidFlex New Prices: The Math').
Built on 896 (NOW-VOL lists, same harness). No monthly fee (LucidFlex is one-time). Run: python3 /home/claude/data888/run_redirect2.py xs/report_904_lucid_options.py"""
import sys, pickle, time, math
src896 = open('/home/claude/fartpie/xs/report_896_fixed_vs_vol.py').read(); src896 = src896[:src896.index('VAR = {')]
NS896 = {'__name__': '__main__', '__file__': 'xs/report_896_fixed_vs_vol.py'}; exec(compile(src896, 'r896', 'exec'), NS896)
globals().update({k: NS896[k] for k in ('G', 'np', 'pd', 'NS', 'D_', 'A', 'E2', 'F0', 'add_legs2', 'LE0', 'LF0', 'NEWL', 'GB', 'Nb', 'EMV', 'era', 'ERAS', 't0', 'kpos')})
t_0 = time.time()
LeN, LfN = add_legs2(LE0, NEWL, .5, False), add_legs2(LF0, NEWL, .5, False)
GS, TPM, DLOCK, DSTOP = G['GS'], G['TPM'], G['DLOCK'], G['DSTOP']; NS896['reset_g']()
MLL, TGT, SCALE, QDAY, PCAP = A['mll'], A['target'], A['scale'], A['qday'], A['cap']
print(f"50K: target {TGT}, MLL {MLL}, scale {SCALE}, qualifying day {QDAY}, payout cap {PCAP}", flush=True)
def cap_eval(): return 40
def cap_fund(prof): return 20 if prof < 1000 else 30 if prof < 2000 else 40
def run_day2(L, k, st, mult, cap, dll, lock):
    cum = 0.0; bal = st['bal']; opn = []
    for th, net, mae, p in L[k]:
        if cum <= -DSTOP[0] * SCALE: break
        if lock and cum >= lock: break
        n = max(1, int(round(10 * th[0] * SCALE * mult)))
        if cap is not None:
            m0, we = p; night = (we == 'N')
            opn = [(w, c) for w, c in opn if (w == 'N') == night and (night or w > m0)]
            room = cap - sum(c for _, c in opn)
            if room <= 0: continue
            n = min(n, room); opn.append((we, n))
        if len(th) > 2: md = TPM(); net = th[1] if md == 1 else th[2] if md == 3 else net
        mm = 2.0 * n; worst = cum + mae * mm
        if bal + worst <= st['floor']:
            if dll and -dll > st['floor'] - bal: return -dll, False, True          # the DLL level is closer than the floor: Lucid flattens there, account survives
            return st['floor'] - bal, True, False
        if dll and worst <= -dll: return -dll, False, True
        cum += net * mm
    return cum, False, False
def EV2(L, s, cons, dll, xm=1.0, lock=0):
    st = dict(bal=0.0, floor=-MLL, peak=0.0); best = 0.0
    for k in range(s, NS):
        cu = (st['bal'] - st['floor']) / MLL; pr = st['bal'] / TGT; GS.update(cu=cu, pr=pr, ph='e', wins=0)
        pnl, br, _ = run_day2(L, k, st, E2(cu, pr) * xm, cap_eval(), dll, lock)
        if br: return 'fail', k
        st['bal'] += pnl; best = max(best, pnl)
        if st['bal'] >= TGT and best <= cons * st['bal']: return 'pass', k
        if st['floor'] < 100: st['peak'] = max(st['peak'], st['bal']); st['floor'] = min(max(st['floor'], st['peak'] - MLL), 100.0)
    return 'open', NS
def FU2(L, s, dll):
    st = dict(bal=0.0, floor=-MLL, peak=0.0); fixed = False; pays = []; wins = 0; since = 0.0
    for k in range(s, NS):
        cu = (st['bal'] - st['floor']) / MLL; GS.update(cu=cu, pr=0, ph='f', wins=wins, bal=st['bal'], npay=len(pays))
        pnl, br, _ = run_day2(L, k, st, F0(cu, len(pays)), cap_fund(st['bal']), dll, 0)
        if br: return 'lost', k, pays
        st['bal'] += pnl; since += pnl; wins += pnl >= QDAY; b = st['bal']
        if not fixed: st['peak'] = max(st['peak'], b); st['floor'] = min(max(st['floor'], st['peak'] - MLL), 100.0)
        if wins >= 5 and b > 0 and (not pays or since > 0):
            amt = min(.5 * b, PCAP)
            if amt >= 500:
                pays.append((k, .9 * amt)); st['bal'] -= amt; st['floor'] = 100.0; fixed = True; wins = 0; since = 0.0
                if len(pays) >= 5: return 'graduated', k, pays
    return 'open', NS, pays
# ---------------------------------------------------------------- the PDF's bracket eval on real NQ 5m bars (4 minis, $80 / pt, $14 round trip)
DAYB = {}
for k in range(NS):
    g = GB.get(pd.Timestamp(D_[k]))
    DAYB[k] = None if g is None or g.roll.any() or len(g) < 70 else (g.open.iat[0], g.high.values, g.low.values, g.close.iat[-1], g.open.values)
BR = {}; FILL = ['stop']
def bracket(k, d, tpT, slT):
    key = (k, d, tpT, slT, FILL[0])
    if key in BR: return BR[key]
    x = DAYB[k]
    if x is None: BR[key] = None; return None
    e, hi, lo, c, op = x; tp = e + d * tpT * .25; sl = e - d * slT * .25; out = None
    for h, l, o_ in zip(hi, lo, op):
        ht = h >= tp if d > 0 else l <= tp; hs = l <= sl if d > 0 else h >= sl
        if hs and ht and FILL[0] != 'stop':
            tp_first = FILL[0] == 'target' or abs(o_ - tp) < abs(o_ - sl)          # TradingView path: open -> nearer extreme -> other
            out = (tpT * 20 - 14, 'tp', True) if tp_first else (-(slT * 20 + 14), 'sl', True); break
        if hs: out = (-(slT * 20 + 14), 'sl', ht); break                          # both in one 5m bar: stop first (conservative)
        if ht: out = (tpT * 20 - 14, 'tp', False); break
    if out is None: out = (d * (c - e) * 80 - 14, 'close', False)
    BR[key] = out; return out
def BEV(s, cons, dll, dirf):
    bal, floor, peak, best = 0.0, -MLL, 0.0, 0.0
    for k in range(s, NS):
        if DAYB[k] is None: continue
        dist = bal - floor; sl_d = min(dll, dist) if dll else dist; floor_sl = (not dll) or dist <= dll
        need = max(TGT, best / cons) - bal; tp_d = min(cons * TGT, need)
        tpT = math.ceil((tp_d + 14) / 20); slT = math.floor((sl_d - 14) / 20)
        if slT < 1: return 'fail', k
        pnl, how, _ = bracket(k, dirf(k), tpT, slT)
        if how == 'sl' and floor_sl: return 'fail', k
        bal += pnl; best = max(best, pnl)
        if bal <= floor: return 'fail', k
        if bal >= TGT and best <= cons * bal: return 'pass', k
        if floor < 100: peak = max(peak, bal); floor = min(max(floor, peak - MLL), 100.0)
    return 'open', NS
import os
FILL[0] = os.environ.get('FILL', 'stop')
rng = np.random.default_rng(904); COIN = {k: int(rng.choice([-1, 1])) for k in range(NS)}
q = Nb[['open', 'high', 'low', 'close', 'roll']]
g15 = q.groupby([q.index.normalize(), pd.Grouper(freq='15min', origin='start_day', offset='9h30min')])
B15 = g15.agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last')).dropna(subset=['close']); B15.index = B15.index.get_level_values(1)
reg15 = np.asarray(EMV.run_state_machine(B15[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(B15))))[0])
lastreg = pd.Series(reg15, index=B15.index).groupby(B15.index.normalize()).last()
VECD = {}
for k in range(NS):
    prev = lastreg[lastreg.index < pd.Timestamp(D_[k]).normalize()]
    VECD[k] = int(prev.iat[-1]) if len(prev) and prev.iat[-1] in (1, -1) else COIN[k]
print('\nPDF CHECK - bracket p on real NQ 5m RTH bars 2018-02 .. 2026-01 (entry 09:30 open, both directions averaged; stop first when both hit in one 5m bar):')
ks = [k for k in range(NS) if D_[k] >= t0 and DAYB[k] is not None]
for nm, tpT, slT, pdf in (('OFF-40 day 1: TP 61 / SL 99 ticks', 61, 99, .6206), ('OFF-50: TP 76 / SL 99', 76, 99, .5674), ('ON-40: TP 61 / SL 59', 61, 59, .4942), ('ON-50: TP 76 / SL 59', 76, 59, .4393), ('OFF-40 day 3: TP 31 / SL 114', 31, 114, .7883)):
    res = [bracket(k, d, tpT, slT) for k in ks for d in (1, -1)]; how = pd.Series([r[1] for r in res]); amb = np.mean([r[2] for r in res])
    pl = np.mean([bracket(k, 1, tpT, slT)[1] == 'tp' for k in ks]); ps = np.mean([bracket(k, -1, tpT, slT)[1] == 'tp' for k in ks])
    pv = np.mean([bracket(k, VECD[k], tpT, slT)[1] == 'tp' for k in ks]); yrs_ = pd.Series([D_[k].year for k in ks])
    pvy = ' '.join(f"{y} {np.mean([bracket(k, VECD[k], tpT, slT)[1] == 'tp' for k in ks if D_[k].year == y]):.0%}" for y in sorted(yrs_.unique()))
    print(f"  {nm:32s} PDF fair p {pdf:.1%} | real: TP first {(how == 'tp').mean():.1%} (long {pl:.1%} / short {ps:.1%}), stop {(how == 'sl').mean():.1%}, unresolved at 16:00 {(how == 'close').mean():.1%}, "
          f"both in one bar {amb:.1%} | prior-close 15m vector side {pv:.1%} | by year (vector side): {pvy}", flush=True)
# ---------------------------------------------------------------- lifecycles
PRICE = {'OFF-40': 115, 'OFF-50': 130, 'ON-40': 80, 'ON-50': 90}; OPT = {'OFF-40': (.4, 0), 'OFF-50': (.5, 0), 'ON-40': (.4, 1200), 'ON-50': (.5, 1200)}
VARS = [(f'NOW {o}', o, 'now', 1.0, 0) for o in PRICE]
ONLY = os.environ.get('ONLY', '')
VARS += [(f'NOW {o} lock x1', o, 'now', 1.0, int(OPT[o][0] * TGT)) for o in ('OFF-40', 'ON-40')] + [(f'NOW {o} lock x2', o, 'now', 2.0, int(OPT[o][0] * TGT)) for o in ('OFF-40', 'ON-40')]
VARS += [(f'BRACKET-{dn} {o}', o, dn, 1.0, 0) for dn in ('coin', 'vec') for o in ('OFF-40', 'ON-40', 'ON-50')]
VARS += [(f'NOW {o} lock x2', o, 'now', 2.0, int(OPT[o][0] * TGT)) for o in ('OFF-50', 'ON-50')] + [(f'NOW {o} lock x1.5', o, 'now', 1.5, int(OPT[o][0] * TGT)) for o in ('OFF-40', 'OFF-50', 'ON-50')]
VARS += [(f'BRACKET-{dn} OFF-50', 'OFF-50', dn, 1.0, 0) for dn in ('coin', 'vec')]
if ONLY == 'bracket': VARS = [v for v in VARS if v[2] != 'now']
if ONLY == 'chart': VARS = [v for v in VARS if v[0] in ('NOW OFF-40', 'NOW OFF-50 lock x1.5', 'BRACKET-coin OFF-40')]
if ONLY == 'nowx': VARS = [v for v in VARS if v[2] == 'now' and ('x2' in v[0] or 'x1.5' in v[0]) and v[0] not in ('NOW OFF-40 lock x2', 'NOW ON-40 lock x2')]
print('fill rule for bracket bars holding both levels:', FILL[0], '| variants:', len(VARS), flush=True)
starts = [k for k in range(NS) if t0 <= D_[k] <= (D_[NS - 1] if ONLY == 'chart' else pd.Timestamp('2025-10-31'))]
DPNL = np.array([sum(net * 2.0 * max(1, int(round(10 * th[0] * SCALE))) for th, net, mae, p in LfN[k]) for k in range(NS)])
TR20 = pd.Series(DPNL).rolling(20, min_periods=20).sum().shift(1).values; GATE = {k: bool(TR20[k] > 0) for k in range(NS)}
GN = int(os.environ.get('GATE', '0'))
if GN: VARS = [(f'BRACKET-coin {o} GATED', o, 'coin', 1.0, 0) for o in ('OFF-40', 'ON-40')]; print(f'gate on {np.mean([GATE[k] for k in starts]):.0%} of start days', flush=True)
OUT = {}
print('\nLIFECYCLES: buy on every start day 2018-02 .. 2025-10, reset at the option price after each failed eval (up to 365 days), funded = NOW with the option\'s DLL; NO monthly fee')
for vn, o, kind, xm, lock in VARS:
    cons, dll = OPT[o]; price = PRICE[o]; EVM, FUM = {}, {}
    def ev(k):
        if k not in EVM:
            EVM[k] = EV2(LeN, k, cons, dll, xm, lock) if kind == 'now' else BEV(k, cons, dll, COIN.get if kind == 'coin' else VECD.get)
        return EVM[k]
    def fu(k):
        if k not in FUM: FUM[k] = FU2(LfN, k, dll)
        return FUM[k]
    R = []
    for k in starts:
        kk, tries, funded, kp = k, 0, False, None; tdays = []
        while kk < NS and (D_[kk] - D_[k]).days <= 365:
            if GN and kind != 'now':
                while kk < NS - 1 and not GATE[kk]: kk += 1
            tries += 1; tdays.append(kk); r, k2 = ev(kk)
            if r == 'pass': funded, kp = True, k2; break
            if r == 'open': break
            kk = k2 + 1
        if funded:
            fr, k3, pays = fu(kp + 1) if kp + 1 < NS else ('open', NS, [])
            endk = k3 if fr in ('lost', 'graduated') else NS - 1
        else: fr, pays, endk = None, [], min(kk, NS - 1)
        mo = max((D_[min(endk, NS - 1)] - D_[k]).days, 1) / 30.44; paid = sum(x for _, x in pays)
        R.append(dict(start=D_[k], yr=D_[k].year, funded=funded, dtf=(D_[kp] - D_[k]).days if funded else np.nan, tries=tries, fees=tries * price, fr=fr, npay=len(pays), paid=paid,
                      blown=(fr == 'lost' and not pays) if funded else np.nan, net=paid - tries * price, mo=mo, first_pay=(D_[pays[0][0]] - D_[k]).days if pays else np.nan, tdays=[D_[x] for x in tdays], pays=[(D_[a], b) for a, b in pays], end=D_[min(endk, NS - 1)], 
                      kp=D_[kp] if funded else pd.NaT, fend=D_[min(k3, NS - 1)] if funded and fr in ('lost', 'graduated') else pd.NaT))
    R = pd.DataFrame(R); OUT[vn] = R
    Q = R[R.start <= '2024-06-30']; tr = Q.yr.between(2019, 2021); rate = lambda q: q.net.sum() / q.mo.sum() * 12; rate_old = lambda q: (q.net - 100 * q.mo).sum() / q.mo.sum() * 12
    fb = lambda d: (R.dtf <= d).mean()
    print(f"  {vn:22s} ${price:3d} | funded by 14/30/60/90 d {fb(14):.0%}/{fb(30):.0%}/{fb(60):.0%}/{fb(90):.0%} | tries {R.tries.mean():.1f}, fees until funded ${R[R.funded].fees.mean():,.0f} | "
          f"funded blown unpaid {Q.blown.mean():.0%} | payouts {Q.npay.mean():.2f} ${Q.paid.mean():,.0f} | net/start ${Q.net.mean():,.0f} | first payout median {R.first_pay.median():.0f} d | "
          f"$/SLOT-YR ${rate(Q):,.0f} (train ${rate(Q[tr]):,.0f} / test ${rate(Q[~tr]):,.0f}) [old $100/mo measure ${rate_old(Q):,.0f}]", flush=True)
    print('      $/slot-yr by era: ' + ' '.join(f"{e} ${rate(Q[Q.yr.map(era) == e]):,.0f}" for e in ERAS) + ' | funded by 30 d by start year: ' + ' '.join(f"{y} {(g.dtf <= 30).mean():.0%}" for y, g in R.groupby('yr')))
pickle.dump(OUT, open(f"/home/claude/data833/r904_{os.environ.get('FILL', 'stop')}_{ONLY or 'all'}{'_gate' if GN else ''}.pkl", 'wb')); print(f'saved /home/claude/data833/r904.pkl | {time.time() - t_0:.0f}s')
