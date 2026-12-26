"""Report 897b: higher timeframes (15m / 30m / 1h on the half hour) and since-2020 stats for the two Pine strategies. Report 897: backtest of two user-supplied Pine strategies on MNQ, replicating TradingView strategy semantics (IDEOLOGY 897).
 B2  = "Bucket 2 - Micro Futures Flow" (xs/pine_bucket2_micro_flow.pine): 09:30-09:45 OR breakout (close crosses the OR), stop = other side of the OR -/+ 2 ticks,
       contracts = floor($200 / stop $), min 1, max 6, trailing 4/4 swing-pivot stop, flat 15:45, 2 losses / day lockout, $0.85 / contract / fill, 1 tick slippage.
 ORB = "MNQ/MES 15m ORB + VWAP (Final Locked Prop Strategy)" (xs/pine_orb_vwap_prop.pine): 15m bars, OR = 09:30 bar, entry 09:45-10:59 on close beyond the OR and the session VWAP,
       daily EMA20 trend filter, 2 MNQ: 1 at +25 / -25, runner +75 / -25 then breakeven after TP1, soft daily locks -$200 / +$400, 1 trade a day, $0.625 / contract / fill, 1 tick slippage."""
import sys, pickle, time, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/fartpie/xs')
t_0 = time.time(); TICK, PV = .25, 2.0
N = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet'); N['dt'] = pd.to_datetime(N.dt); N = N.sort_values('dt').drop_duplicates('dt').reset_index(drop=True)
ROLLD = set(N[N.rth & N.roll].dt.dt.normalize())
def bars(tf, offset=None):
    if tf == 5: B = N[['dt', 'open', 'high', 'low', 'close', 'volume']].copy()
    else:
        g = N.set_index('dt').resample(f'{tf}min', label='left', closed='left', offset=offset)
        B = g.agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}).dropna(subset=['close']).reset_index()
    B['day'] = B.dt.dt.normalize(); B['hhmm'] = B.dt.dt.hour * 100 + B.dt.dt.minute; B['nymin'] = B.dt.dt.hour * 60 + B.dt.dt.minute
    return B.reset_index(drop=True)
def atr_rma(B, n=14):
    pc = B.close.shift(1); tr = np.maximum(B.high - B.low, np.maximum((B.high - pc).abs(), (B.low - pc).abs())); tr.iloc[0] = B.high.iat[0] - B.low.iat[0]
    return tr.ewm(alpha=1 / n, adjust=False).mean().values
def pivots(x, n, low=True):
    out = np.full(len(x), np.nan)
    for t in range(2 * n, len(x)):
        p = x[t - n]; left = x[t - 2 * n:t - n]; right = x[t - n + 1:t + 1]
        if low and p < left.min() and p <= right.min(): out[t] = p
        if not low and p > left.max() and p >= right.max(): out[t] = p
    return out
# ------------------------------------------------------------------ Bucket 2
def sim_b2(tf, risk=200.0, maxc=6, maxloss=2, offset=None):
    B = bars(tf, offset); o, h, l, c = (B[k].values for k in ('open', 'high', 'low', 'close')); hh = B.hhmm.values; day = B.day.values
    atr = atr_rma(B); pl, ph = pivots(l, 4, True), pivots(h, 4, False)
    T = []; pos = 0; ep = 0.0; act = np.nan; live = None; orH = orL = np.nan; orR = False; consec = 0; orH_prev = orL_prev = np.nan; cur = None
    def close_trade(px, t, why):
        nonlocal pos, live, consec, cur
        pnl = (px - ep) * np.sign(pos) * abs(pos) * PV - .85 * abs(pos) * 2
        cur.update(exit_t=B.dt.iat[t], exit=px, pnl=pnl, why=why); T.append(cur); consec = consec + 1 if pnl < 0 else (0 if pnl > 0 else consec); pos = 0; live = None; cur = None
    for t in range(1, len(B)):
        if day[t] != day[t - 1]: orH = orL = np.nan; orR = False; consec = 0
        if pos != 0 and live is not None:                                    # intrabar stop
            if pos > 0 and (o[t] <= live or l[t] <= live): close_trade(min(o[t], live) - TICK, t, 'stop')
            elif pos < 0 and (o[t] >= live or h[t] >= live): close_trade(max(o[t], live) + TICK, t, 'stop')
        if cur is not None:
            sd = np.sign(pos); cur['mfe'] = max(cur['mfe'], ((h[t] if sd > 0 else l[t]) - ep) * sd * abs(pos) * PV); cur['mae'] = min(cur['mae'], ((l[t] if sd > 0 else h[t]) - ep) * sd * abs(pos) * PV)
        inOr = 930 <= hh[t] < 945; inEntry = 945 <= hh[t] < 1500; past = hh[t] >= 1545
        orH_prev, orL_prev = orH, orL
        if inOr: orH = h[t] if np.isnan(orH) else max(orH, h[t]); orL = l[t] if np.isnan(orL) else min(orL, l[t])
        elif not orR and not np.isnan(orH): orR = True
        valid = orR and atr[t] > 0 and (orH - orL) >= .2 * atr[t] and (orH - orL) <= 8 * atr[t]
        cu = (not np.isnan(orH_prev)) and c[t] > orH and c[t - 1] <= orH_prev; cd = (not np.isnan(orL_prev)) and c[t] < orL and c[t - 1] >= orL_prev
        held = pos; entered = False
        if valid and inEntry and not past and consec < maxloss and held == 0 and pd.Timestamp(day[t]) not in ROLLD and (cu or cd):
            sd = 1 if cu else -1; init = (orL - 2 * TICK) if sd > 0 else (orH + 2 * TICK); dist = max((c[t] - init) * sd, TICK)
            q = min(max(1, int(np.floor(risk / (dist * PV)))), maxc); pos = sd * q; ep = c[t] + sd * TICK; act = init; live = None; entered = True
            cur = dict(day=pd.Timestamp(day[t]), entry_t=B.dt.iat[t], side=sd, qty=q, entry=ep, mfe=0.0, mae=0.0)
        if held != 0 and pos != 0 and not entered:                            # trailing stop update + order placed at this close
            if held > 0:
                if not np.isnan(pl[t]): act = max(act, pl[t] - 2 * TICK)
                live = act
                if c[t] <= act: close_trade(c[t] - TICK, t, 'stop@close')
            else:
                if not np.isnan(ph[t]): act = min(act, ph[t] + 2 * TICK)
                live = act
                if c[t] >= act: close_trade(c[t] + TICK, t, 'stop@close')
        if past and held != 0 and pos != 0: close_trade(c[t] - np.sign(pos) * TICK, t, 'flat 15:45')
    X = pd.DataFrame(T); X['pts_c'] = X.pnl / (X.qty * PV); return X
# ------------------------------------------------------------------ ORB + VWAP
def walk(o, h, l, c, sd, orders):
    """orders: list of dict(name, qty, stop, limit or None); returns fills [(name, qty, price, kind)] along the broker-emulator path."""
    fills = []; act = [dict(x) for x in orders]
    def hit(x, px, kind): fills.append((x['name'], x['qty'], px, kind)); act.remove(x)
    for x in list(act):
        if (sd > 0 and o <= x['stop']) or (sd < 0 and o >= x['stop']): hit(x, o, 'stop')
        elif x['limit'] is not None and ((sd > 0 and o >= x['limit']) or (sd < 0 and o <= x['limit'])): hit(x, o, 'limit')
    path = [o, h, l, c] if abs(h - o) < abs(l - o) else [o, l, h, c]
    for a, b in zip(path[:-1], path[1:]):
        if not act: break
        ev = []
        for x in act:
            for kind, px in (('stop', x['stop']), ('limit', x['limit'])):
                if px is None: continue
                up_trig = (kind == 'limit' and sd > 0) or (kind == 'stop' and sd < 0)
                if b > a and up_trig and a < px <= b: ev.append((px, x, kind))
                if b < a and not up_trig and b <= px < a: ev.append((px, x, kind))
        ev.sort(key=lambda e: e[0], reverse=(b < a))
        for px, x, kind in ev:
            if x in act: hit(x, px, kind)
    return fills
def sim_orb(tf=15, qty=2, stop=25.0, dloss=-200.0, dprof=400.0, maxtr=1, ema_len=20, offset=None):
    B = bars(tf, offset); o, h, l, c, v = (B[k].values for k in ('open', 'high', 'low', 'close', 'volume')); nm = B.nymin.values; day = B.day.values
    S = N.copy(); S['sess'] = (S.dt + pd.Timedelta(hours=6)).dt.normalize()            # 18:00 starts the next session
    dc = S[S.dt.dt.hour < 17].groupby('sess').close.last(); ema = dc.ewm(span=ema_len, adjust=False).mean()
    prev_c = dc.shift(1); prev_e = ema.shift(1)
    T = []; pos = 0; ep = 0.0; real = 0.0; dayStart = 0.0; tp1 = False; trd = 0; orH = orL = np.nan; cpv = cv = 0.0; cur = None; half = qty // 2
    def fill(px, q, kind, t, name):
        nonlocal pos, real, cur
        sd = np.sign(pos); slip = TICK if kind in ('stop', 'market') else 0.0; px2 = px - sd * slip
        pnl = (px2 - ep) * sd * q * PV - .625 * q; real += pnl; cur['pnl'] += pnl; cur['legs'].append((name, kind, px2)); pos -= int(sd * q)
        if pos == 0: cur.update(exit_t=B.dt.iat[t]); T.append(cur); cur = None
    for t in range(1, len(B)):
        if day[t] != day[t - 1]:
            orH = orL = np.nan; cpv = cv = 0.0; trd = 0; tp1 = False
            dayStart = real + ((c[t] - ep) * np.sign(pos) * abs(pos) * PV if pos else 0.0)   # equity at this bar's close (flat by then in practice)
        if pos != 0 and cur is not None and cur.get('orders'):
            for name, q, px, kind in walk(o[t], h[t], l[t], c[t], np.sign(pos), cur['orders']): fill(px, q, kind, t, name)
        if cur is not None:
            sd = np.sign(pos); opn = lambda p: cur['pnl'] + (p - ep) * sd * abs(pos) * PV
            cur['mfe'] = max(cur['mfe'], opn(h[t] if sd > 0 else l[t])); cur['mae'] = min(cur['mae'], opn(l[t] if sd > 0 else h[t]))
        bv = max(v[t] if v[t] == v[t] else 1.0, 1.0); cpv += (h[t] + l[t] + c[t]) / 3 * bv; cv += bv; vw = cpv / cv
        inOR = 570 <= nm[t] < 585; inEntry = 585 <= nm[t] < 660; flat = 955 <= nm[t] < 1080
        if inOR: orH = h[t] if np.isnan(orH) else max(orH, h[t]); orL = l[t] if np.isnan(orL) else min(orL, l[t])
        if pos == 0: tp1 = False
        elif abs(pos) <= qty - half: tp1 = True
        eq_now = real + ((c[t] - ep) * np.sign(pos) * abs(pos) * PV if pos else 0.0); dpnl = eq_now - dayStart
        locked = dpnl <= dloss or dpnl >= dprof or trd >= maxtr
        d0 = pd.Timestamp(day[t]); pcv, pev = prev_c.get(d0, np.nan), prev_e.get(d0, np.nan)
        aL = np.isnan(pev) or pcv > pev; aS = np.isnan(pev) or pcv < pev
        lb = not np.isnan(orH) and c[t] > orH and c[t] > vw and aL; sb = not np.isnan(orL) and c[t] < orL and c[t] < vw and aS
        held = pos; entered = False
        if not inOR and inEntry and held == 0 and not locked and d0 not in ROLLD and (lb or sb):
            sd = 1 if lb else -1; pos = sd * qty; ep = c[t] + sd * TICK; real -= .625 * qty; trd += 1; entered = True
            cur = dict(day=d0, entry_t=B.dt.iat[t], side=sd, entry=ep, pnl=-.625 * qty, mfe=-.625 * qty, mae=-.625 * qty, legs=[], orders=None)
        if held != 0 and pos != 0 and not entered:
            sd = np.sign(pos); rs = (ep + sd * TICK) if tp1 else (ep - sd * stop); od = []
            if not tp1: od.append(dict(name='TP1', qty=half, stop=ep - sd * stop, limit=ep + sd * stop))
            od.append(dict(name='Runner', qty=abs(pos) if tp1 else qty - half, stop=rs, limit=ep + sd * 3 * stop)); cur['orders'] = od
            for x in list(od):                                                   # attempt at this close
                if pos == 0: break
                if (sd > 0 and c[t] <= x['stop']) or (sd < 0 and c[t] >= x['stop']): fill(c[t], x['qty'], 'stop', t, x['name']); od.remove(x)
                elif (sd > 0 and c[t] >= x['limit']) or (sd < 0 and c[t] <= x['limit']): fill(c[t], x['qty'], 'limit', t, x['name']); od.remove(x)
            if cur is not None: cur['orders'] = od
        if held != 0 and pos != 0 and (flat or dpnl <= dloss or dpnl >= dprof): fill(c[t], abs(pos), 'market', t, 'lock/flat')
    X = pd.DataFrame(T); X['pts_c'] = X.pnl / (qty * PV); return X
# ------------------------------------------------------------------ report
def era(y): return '2014-17' if y <= 2017 else '2018-19' if y <= 2019 else '2020-21' if y <= 2021 else '2022' if y == 2022 else '2023' if y == 2023 else '2024-26'
def report(name, X, since=None):
    X = X.copy()
    if since: X = X[pd.to_datetime(X.day) >= since]
    if not len(X): print(f'\n{name}: no trades'); return X
    X['yr'] = pd.to_datetime(X.day).dt.year; p = X.pts_c.values; u = X.pnl.values
    w, lo = u[u > 0].sum(), -u[u < 0].sum(); cum = np.cumsum(u); dd = (cum - np.maximum.accumulate(cum)).min(); yrs = (pd.to_datetime(X.day).max() - pd.to_datetime(X.day).min()).days / 365.25
    tr = X.yr.between(2019, 2021); te = (X.yr >= 2022) | (X.yr == 2018)
    print(f"\n{name}: {len(X)} trades ({len(X) / yrs:.0f}/yr) {X.day.min():%Y-%m} .. {X.day.max():%Y-%m} | win {(u > 0).mean():.0%} | per contract mean {p.mean():+.2f} pts, median {np.median(p):+.2f}, "
          f"t {p.mean() / p.std(ddof=1) * np.sqrt(len(p)):.2f} | net ${u.sum():,.0f} (${u.sum() / yrs:,.0f}/yr) | PF {w / lo:.2f} | max DD ${dd:,.0f}")
    print(f"  train 2019-21 {X[tr].pts_c.mean():+.2f} pts/contract (n {tr.sum()}, ${X[tr].pnl.sum():,.0f}) | test 2018 + 2022+ {X[te].pts_c.mean():+.2f} (n {te.sum()}, ${X[te].pnl.sum():,.0f})")
    print('  by era (pts/contract, $): ' + ' | '.join(f"{e} {g.pts_c.mean():+.2f} ${g.pnl.sum():,.0f}" for e, g in X.groupby(X.yr.map(era))))
    print('  by year $: ' + ' '.join(f"{y} {g.pnl.sum():+,.0f}" for y, g in X.groupby('yr')))
    if 'why' in X: print('  exits: ' + ', '.join(f"{k} {v:.0%}" for k, v in X.why.value_counts(normalize=True).items()) + f" | contracts: median {X.qty.median():.0f}, 6-lot {(X.qty == 6).mean():.0%}, 1-lot {(X.qty == 1).mean():.0%}")
    if 'legs' in X: print('  exit legs: ' + ', '.join(f"{k} {v:.0%}" for k, v in pd.Series([f"{a}:{b}" for L in X.legs for a, b, _ in L]).value_counts(normalize=True).head(8).items()))
    return X
R = {}; RAW = {}
for tf, off, lab in ((15, None, '15m'), (30, None, '30m'), (60, '30min', '1h')):
    RAW[f'B2 {lab}'] = sim_b2(tf, offset=off); RAW[f'ORB {lab}'] = sim_orb(tf, offset=off)
print('=' * 30 + ' FULL 2014-26 ' + '=' * 30)
for k_, X in RAW.items(): report(k_ + ' (2014-26)', X)
print('\n' + '=' * 30 + ' SINCE 2020 ' + '=' * 30)
for k_, X in RAW.items(): R[k_] = report(k_ + ' (since 2020)', X, since='2020-01-01')
print(f'\nbacktests done in {time.time() - t_0:.0f}s', flush=True)
# ------------------------------------------------------------------ prop evals (890 engine)
import prop_eval_engine as PE; from prop_rules import RULEBOOK, V, STEP
DAYS = pd.DatetimeIndex(sorted(N[N.rth].dt.dt.normalize().unique())); KP = {d: i for i, d in enumerate(DAYS)}
LUCID = V(firm='LucidFlex', plan='Flex 50K (890 reference)', eff_from='2014-01-01', steps=[STEP(dd='EOD_TRAIL_RT', lock=1e9, dll=1000.0, dll_mode='soft', consistency=.5, min_days=0)])
VERS = [LUCID, [v for v in RULEBOOK if v['plan'] == 'Combine 1-step, TopstepX (no DLL)'][0], [v for v in RULEBOOK if v['plan'] == 'Rapid'][0]]
starts = [k for k, d in enumerate(DAYS) if pd.Timestamp('2020-01-01') <= d <= pd.Timestamp('2025-10-31')]
print('\nPROP EVALS (890 engine, rules as of now, one eval on every trading day 2020-01 .. 2025-10): passed / failed / still running')
O = {}
for nm_, X in R.items():
    if not len(X): continue
    TD = [[] for _ in DAYS]
    for r in X.sort_values('entry_t').itertuples():
        k = KP.get(pd.Timestamp(r.day))
        if k is not None: TD[k].append(dict(pts=r.pnl / PV, path=np.array([[max(r.mfe, r.pnl), min(r.mae, r.pnl), r.pnl]]) / PV, pts_fomc=None, path_fomc=None))
    for v in VERS:
        rows = [dict(yr=DAYS[k].year, **{f's{c}': PE.status_at(PE.run_eval(v, TD, DAYS, k, 1, set(), horizon_days=90, resets=False), DAYS, k, c) for c in (30, 60, 90)}) for k in starts]
        Z = pd.DataFrame(rows); O[(nm_, v['firm'])] = Z; f = lambda s, x: (s == x).mean(); tr = Z.yr.between(2019, 2021)
        print(f"  {nm_:8s} {v['firm'] + ' ' + v['plan']:40s} " + ' | '.join(f"{c}d {f(Z[f's{c}'], 'pass'):4.0%}/{f(Z[f's{c}'], 'fail'):4.0%}/{f(Z[f's{c}'], 'running'):4.0%}" for c in (30, 60, 90)) +
              f" | 90d by year " + ' '.join(f"{y} {f(g.s90, 'pass'):.0%}" for y, g in Z.groupby('yr')), flush=True)
pickle.dump(dict(R=R, O=O), open('/home/claude/data833/r897b.pkl', 'wb')); print(f'saved | total {time.time() - t_0:.0f}s')
