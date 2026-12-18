"""794: maximum prop convexity (fast pass + high payout rate) for the noise-band family on REAL NQ 5m bars, eval and funded optimised separately. Declared in IDEOLOGY.md before results."""
import sys, itertools, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
COST, PT = 0.75, 2.0                                  # NQ pts per round trip per contract; $ per point per MNQ
X = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet'); X = X[X.rth & (X.day >= '2017-11-01')].sort_values('dt').reset_index(drop=True)
X['end'] = X.dt + pd.Timedelta('5min'); X['slot'] = X.end.dt.hour * 60 + X.end.dt.minute
X['q'] = X.dt.dt.floor('15min'); B = X.groupby('q').agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last')).reset_index()
B['reg'] = np.asarray(run_state_machine(B[['open', 'high', 'low', 'close']].assign(datetime=B.q))[0]); B['end'] = B.q + pd.Timedelta('15min')
k = np.searchsorted(B.end.values, X.end.values, side='right') - 1; X['vec'] = np.where(k >= 0, B.reg.values[np.clip(k, 0, None)], 0)
days = sorted(X.day.unique()); G = {kk: g for kk, g in X.groupby('day')}; ROLL = set(X[X.roll].day.unique())
def strat(exit_mode, entry_vec, long_only):
    """{day: [(net pts, MAE pts <= 0), ...]} at 1 contract"""
    mv, out, pc = {}, {}, None
    for di, day in enumerate(days):
        g = G[day]; o = g.open.iloc[0]; c = g.close.values; hi = g.high.values; lo = g.low.values; slots = g.slot.values; vec = g.vec.values
        tp = (g.high + g.low + g.close).values / 3; v = g.volume.values.astype(float); vw = np.cumsum(tp * v) / np.maximum(np.cumsum(v), 1)
        if len(g) < 60: pc = c[-1]; continue
        mv[day] = dict(zip(slots, np.abs(c / o - 1))); hist = [mv[x] for x in days[max(0, di - 14):di] if x in mv]
        if len(hist) < 14 or pc is None or day in ROLL: pc = c[-1]; continue
        sig = {s: np.mean([h[s] for h in hist if s in h]) for s in slots}; ub_b, lb_b = max(o, pc), min(o, pc)
        pos, ent, ei, tr = 0, None, None, []
        def close_tr(i, px):
            seg = slice(ei + 1, i + 1); mae = (lo[seg].min() - ent) if pos == 1 else (ent - hi[seg].max())
            tr.append((pos * (px - ent) - COST, min(0.0, mae) - COST))
        for i, s in enumerate(slots):
            ub, lb = ub_b * (1 + sig[s]), lb_b * (1 - sig[s]); px = c[i]; dec = 600 <= s <= 930 and s % 30 == 0
            if pos and exit_mode == 'vx' and s % 15 == 0 and vec[i] == -pos: close_tr(i, px); pos = 0
            if pos and exit_mode == 'vwap' and dec and ((pos == 1 and px < max(ub, vw[i])) or (pos == -1 and px > min(lb, vw[i]))): close_tr(i, px); pos = 0
            if not pos and dec:
                if px > ub and (not entry_vec or vec[i] == 1): pos, ent, ei = 1, px, i
                elif px < lb and not long_only and (not entry_vec or vec[i] == -1): pos, ent, ei = -1, px, i
        if pos: close_tr(len(c) - 1, c[-1])
        if tr: out[day] = tr
        pc = c[-1]
    return out
DAYS = [pd.Timestamp(x) for x in days]; STARTS = [i for i in range(len(DAYS)) if DAYS[i] >= pd.Timestamp('2018-02-01')][::2]
def run_day(T, j, n, bal, floor, dstop, cap):
    """trade day j at n MNQ: returns (day $, busted?)"""
    day = 0.0
    for p, mae in T.get(DAYS[j], []):
        if day <= -dstop or (cap and day >= cap): break
        if bal + day + mae * PT * n <= floor: return day + mae * PT * n, True
        day += p * PT * n
    return day, bal + day <= floor
def eval_one(T, st, size, rule, dstop, cap):
    bal, peak, floor, best = 50000.0, 50000.0, 48000.0, 0.0
    for j in range(st, len(DAYS)):
        prof = bal - 50000; c_ = max(0.0, (bal - floor) / 2000.0)
        m = {'FLAT': 1.0, 'E2': min(1.0, max(0.3, c_ * c_)), 'PRESS': 1.5 if prof >= 1000 else 1.0, 'FINISH': 0.5 if prof >= 2000 else 1.0}[rule]
        n = max(1, int(round(size * m))); day, dead = run_day(T, j, n, bal, floor, dstop, cap)
        bal += day; best = max(best, day)
        if dead: return 'bust', j
        prof = bal - 50000
        if prof >= 3000 and best <= 0.5 * prof: return 'pass', j
        peak = max(peak, bal); floor = max(floor, peak - 2000)
    return None, None
def fund_one(T, st, size, pre, lock, pmin):
    bal, peak, floor, locked, ok, pays = 50000.0, 50000.0, 48000.0, False, 0, []
    for j in range(st, len(DAYS)):
        n = max(1, int(round(size * (0.5 if pre == 'HALF-PRE' and not pays else 1.0)))); day, dead = run_day(T, j, n, bal, floor, 1000.0, lock or 0)
        bal += day; ok += day >= 150
        if dead: return pays, 'bust', j
        if not locked: peak = max(peak, bal); floor = max(floor, peak - 2000)
        amt = min(0.5 * (bal - 50000), 2000.0)
        if ok >= 5 and amt >= pmin:
            bal -= amt; pays.append((j, amt)); ok = 0
            if not locked: locked, floor = True, 50100.0
            if len(pays) >= 5: return pays, 'done', j
    return pays, None, None
def era(s): y = DAYS[s].year; return 'train 19-21' if 2019 <= y <= 2021 else 'test 2018' if y == 2018 else 'test 22-25' if 2022 <= y <= 2025 else '2026'
def eval_rep(R):
    out = {}
    for e in ('train 19-21', 'test 2018', 'test 22-25', '2026'):
        Z = [(s, r) for s, r in R if era(s) == e]
        if not Z: continue
        n = len(Z); row = {}
        for dd in (30, 60, 90):
            p = sum(1 for s, (o, j) in Z if o == 'pass' and (DAYS[j] - DAYS[s]).days <= dd); b = sum(1 for s, (o, j) in Z if o == 'bust' and (DAYS[j] - DAYS[s]).days <= dd)
            row[dd] = (p / n, b / n, 1 - (p + b) / n)
        dp = [(DAYS[j] - DAYS[s]).days for s, (o, j) in Z if o == 'pass']; ever = len(dp) / n
        out[e] = dict(row=row, ever=ever, med=np.median(dp) if dp else np.nan, fees=89 / ever if ever else np.inf, n=n)
    return out
STR = {'NB+V-VX long': strat('vx', True, True), 'NB-VX long': strat('vx', False, True), 'NB-VX': strat('vx', False, False)}
for nm, T in STR.items():
    s = pd.Series({d: sum(p for p, _ in v) for d, v in T.items()}).reindex(DAYS).fillna(0); y = s.index.year; cum = s.cumsum()
    print(f"794 {nm:13s} real NQ, 1 contract: pts/day 2018 {s[y == 2018].mean():+.1f} | 19-21 {s[(y >= 2019) & (y <= 2021)].mean():+.1f} | 22-23 {s[(y >= 2022) & (y <= 2023)].mean():+.1f} | 24-26 {s[y >= 2024].mean():+.1f} | Sharpe {s.mean() / s.std() * np.sqrt(252):.2f} | max DD {(cum - cum.cummax()).min():,.0f} | trades {sum(len(v) for v in T.values())}")
ES = {}
for nm, size, rule, dstop, cap in itertools.product(STR, (3, 5, 10), ('FLAT', 'E2', 'PRESS', 'FINISH'), (500.0, 1000.0), (0, 1500.0)):
    R = [(st, eval_one(STR[nm], st, size, rule, dstop, cap)) for st in STARTS]; ES[(nm, size, rule, dstop, cap)] = eval_rep(R)
key = lambda k_: (ES[k_]['train 19-21']['row'][60][0], -ES[k_]['train 19-21']['row'][60][1])
print('\nEVAL top 8 by passed-within-60-days on 2019-21 starts (train):')
for k_ in sorted(ES, key=key, reverse=True)[:8]:
    r = ES[k_]; print(f"  {k_[0]:13s} {k_[1]:2d} MNQ {k_[2]:6s} stop ${k_[3]:.0f} cap {'$' + str(int(k_[4])) if k_[4] else 'none':5s} | " + ' | '.join(f"{e} 30/60/90d pass {r[e]['row'][30][0]:.0%}/{r[e]['row'][60][0]:.0%}/{r[e]['row'][90][0]:.0%} bust90 {r[e]['row'][90][1]:.0%} ever {r[e]['ever']:.0%} med {r[e]['med']:.0f}d" for e in ('train 19-21', 'test 22-25')))
BE = max(ES, key=key); print(f"\n  PICKED EVAL: {BE}")
for e, r in ES[BE].items(): print(f"   {e:12s} n {r['n']:3d} | " + ' | '.join(f"{dd}d passed {r['row'][dd][0]:.0%} busted {r['row'][dd][1]:.0%} running {r['row'][dd][2]:.0%}" for dd in (30, 60, 90)) + f" | ever {r['ever']:.0%} | median {r['med']:.0f} days | fees per pass ${r['fees']:,.0f}")
FS = {}
def fund_rep(R):
    out = {}
    for e in ('train 19-21', 'test 2018', 'test 22-25', '2026'):
        Z = [(s, r) for s, r in R if era(s) == e]
        if not Z: continue
        n = len(Z); alive = {dd: sum(1 for s, (pays, o, j) in Z if not (o == 'bust' and (DAYS[j] - DAYS[s]).days <= dd)) / n for dd in (30, 60, 90)}
        d90 = np.mean([sum(a for jj, a in pays if (DAYS[jj] - DAYS[s]).days <= 90) for s, (pays, o, j) in Z]); d180 = np.mean([sum(a for jj, a in pays if (DAYS[jj] - DAYS[s]).days <= 180) for s, (pays, o, j) in Z])
        out[e] = dict(alive=alive, paid=sum(1 for s, (pays, o, j) in Z if pays) / n, npay=np.mean([len(r[0]) for s, r in Z]), d90=d90, d180=d180, dall=np.mean([sum(a for _, a in r[0]) for s, r in Z]), n=n)
    return out
for nm, size, pre, lock, pmin in itertools.product(STR, (3, 5, 10), ('FLAT', 'HALF-PRE'), (0, 150.0, 300.0), (500.0, 1000.0)):
    R = [(st, fund_one(STR[nm], st, size, pre, lock, pmin)) for st in STARTS]; FS[(nm, size, pre, lock, pmin)] = fund_rep(R)
fkey = lambda k_: FS[k_]['train 19-21']['d180']
print('\nFUNDED top 8 by $ paid within 180 days of funding, 2019-21 starts (train):')
for k_ in sorted(FS, key=fkey, reverse=True)[:8]:
    r = FS[k_]; print(f"  {k_[0]:13s} {k_[1]:2d} MNQ {k_[2]:8s} lock {'$' + str(int(k_[3])) if k_[3] else 'none':5s} payout>=${k_[4]:.0f} | " + ' | '.join(f"{e} alive90 {r[e]['alive'][90]:.0%} paid once {r[e]['paid']:.0%} payouts {r[e]['npay']:.2f} $180d {r[e]['d180']:,.0f}" for e in ('train 19-21', 'test 22-25')))
BF = max(FS, key=fkey); print(f"\n  PICKED FUNDED: {BF}")
for e, r in FS[BF].items(): print(f"   {e:12s} n {r['n']:3d} | alive 30/60/90d {r['alive'][30]:.0%}/{r['alive'][60]:.0%}/{r['alive'][90]:.0%} | paid once {r['paid']:.0%} | payouts {r['npay']:.2f} | $ in 90/180d {r['d90']:,.0f}/{r['d180']:,.0f} | $ all {r['dall']:,.0f}")
# combined: eval (picked) -> funded (picked) from the next day; $ within 180 days of the eval start, net of one $89 fee per eval bought
print('\nCOMBINED (picked eval -> picked funded): $ per eval bought, received within 180 / 365 days of the eval start, net of $89')
CB = {}
for st in STARTS:
    o, j = eval_one(STR[BE[0]], st, *BE[1:])
    got = []
    if o == 'pass' and j + 1 < len(DAYS):
        pays, _, _ = fund_one(STR[BF[0]], j + 1, *BF[1:]); got = [((DAYS[jj] - DAYS[st]).days, a) for jj, a in pays]
    CB[st] = got
for e in ('train 19-21', 'test 2018', 'test 22-25', '2026'):
    Z = [s for s in STARTS if era(s) == e]
    if not Z: continue
    a180 = np.mean([sum(a for d_, a in CB[s] if d_ <= 180) for s in Z]) - 89; a365 = np.mean([sum(a for d_, a in CB[s] if d_ <= 365) for s in Z]) - 89
    first = [min(d_ for d_, a in CB[s]) for s in Z if CB[s]]
    print(f"   {e:12s} n {len(Z):3d} | paid within 180d {np.mean([any(d_ <= 180 for d_, a in CB[s]) for s in Z]):.0%} | $ per eval within 180d {a180:,.0f} | within 365d {a365:,.0f} | median days to 1st payout {np.median(first) if first else float('nan'):.0f}")
