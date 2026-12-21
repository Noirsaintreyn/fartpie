"""810: the seven 808 ideas as SKIP filters and as PRIORITY (rate flips higher) on the live-rules large-cap book and the 772 sub-$5 book. Declared + amended in IDEOLOGY.md before results."""
import sys, json, numpy as np, pandas as pd, pickle, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
import lib808 as L
from vector_pine import run_state_machine
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
PX = L.load_px805(); SPY = PX['SPY'].close
FN = {'F1 ADX(14)': L.s_adx, 'F2 Turtle 55/20': L.s_turtle, 'F3 Gann swing up': L.s_gann_swing, 'F4 Gann angle': L.s_gann_angle}

def in_out(idx, enter, exit_):
    st = 0; o = []
    for e, x in zip(enter, exit_):
        if st == 0 and e: st = 1
        elif st == 1 and x: st = 0
        o.append(st)
    return pd.Series(o, index=idx, dtype=float)
def bull_df(data, names, cal):
    B = {}
    for t in names:
        q = data[t]
        if len(q) < 60: continue
        reg, _, _, _ = run_state_machine(q.assign(datetime=q.index)[['open', 'high', 'low', 'close', 'volume', 'datetime']])
        B[t] = pd.Series((np.asarray(reg) == 1).astype(float), index=q.index)
    return pd.DataFrame(B).reindex(cal).ffill(limit=3)
# AAII contrarian state (market), data to Jun 2024
A = pd.read_csv('/home/claude/data808/src/aaii_b/AAII_SENTIMENT_CSV.csv'); A['d'] = pd.to_datetime(A.Date, format='%m-%d-%y', errors='coerce')
A = A.dropna(subset=['d']).sort_values('d'); A['sp'] = pd.to_numeric(A.Bullish, errors='coerce') - pd.to_numeric(A.Bearish, errors='coerce'); A = A.dropna(subset=['sp']).reset_index(drop=True)
AAII = in_out(A.d, (A.sp <= A.sp.shift(1).rolling(52, min_periods=40).quantile(.1)).values, (A.sp >= A.sp.shift(1).rolling(52, min_periods=40).quantile(.9)).values)
AAII_END = A.d.max()
SI = pd.read_pickle('/home/claude/data808/si.pkl'); SI['avail'] = pd.to_datetime(SI.settlementDate) + pd.offsets.BDay(8); SI = SI[SI.daysToCoverQuantity.notna()]

def conditions(data, names, cal, elig, lag, flips, when, tk_col, d4=None):
    """flips: DataFrame with tk + timestamp column `when`. lag=1 -> read daily states at the prior close (intraday flips), 0 -> at that close."""
    day = flips[when].dt.normalize(); pos = cal.searchsorted(day.values, 'left') - lag   # index of the close we may use
    pos = np.clip(pos, 0, len(cal) - 1); out = pd.DataFrame(index=flips.index)
    cols = {t: i for i, t in enumerate(names)}
    for nm, fn in FN.items():
        S = pd.DataFrame({t: L.state(data[t], fn) for t in names}).reindex(cal).fillna(0).values
        out[nm] = [S[p, cols[t]] if t in cols else np.nan for t, p in zip(flips[tk_col], pos)]
    if d4 is not None:   # F5: 4h fake-breakdown trade open at the flip time
        on = []
        iv = {t: [(g.index[e], g.index[min(x, len(g) - 1)] if x < len(g) else pd.Timestamp.max) for e, x, _ in L.s_fake4h(g, open_end=True)] for t, g in d4.items() if g is not None}
        for t, w in zip(flips[tk_col], flips[when]):
            on.append(float(any(a <= w < b for a, b in iv.get(t, []))))
        out['F5 4h fake breakdown'] = on
    a_pos = AAII.reindex(cal, method='ffill'); dcal = cal[pos]
    out['F6a AAII contrarian'] = np.where(dcal <= AAII_END, a_pos.values[pos], np.nan)
    # F6c: top decile days-to-cover among the universe (eligible names for SC), latest published at the usable close
    top = {}
    for av, g in SI.groupby('avail'):
        p = cal.searchsorted(av)
        if p >= len(cal): continue
        g = g[g.symbolCode.isin(names)]
        if elig is not None: g = g[[bool(elig.iloc[p][t]) for t in g.symbolCode]]
        if len(g) < 5: continue
        k = max(5 if elig is None else 3, int(round(len(g) * .1))); top[p] = set(g.nlargest(k, 'daysToCoverQuantity').symbolCode)
    tp = np.array(sorted(top)); sets = [top[k] for k in tp]
    out['F6c most shorted'] = [float(t in sets[np.searchsorted(tp, p, 'right') - 1]) if len(tp) and np.searchsorted(tp, p, 'right') > 0 else np.nan for t, p in zip(flips[tk_col], pos)]
    # F6d breadth contrarian (universe of the book)
    B = bull_df(data, names, cal); br = (B.where(elig.reindex(columns=B.columns).fillna(False)) if elig is not None else B).mean(1)
    out['F6d breadth contrarian'] = in_out(cal, (br < .2).values, (br > .8).values).values[pos]
    # F7 momentum top third at the last month-end (among the universe / eligible names)
    CL = pd.DataFrame({t: data[t].close for t in names}).reindex(cal); mom = CL.shift(21) / CL.shift(252) - 1
    me = np.where(cal.to_series().dt.month.values != np.r_[cal.to_series().dt.month.values[1:], 0])[0]
    M = {}
    for p in me:
        m = mom.iloc[p].dropna()
        if elig is not None: m = m[elig.iloc[p].reindex(m.index).fillna(False)]
        if len(m) >= 6: M[p] = set(m[m >= m.quantile(2 / 3)].index)
    mp = np.array(sorted(M)); ms = [M[k] for k in mp]
    out['F7 momentum top third'] = [float(t in ms[np.searchsorted(mp, p, 'right') - 1]) if np.searchsorted(mp, p, 'right') > 0 else np.nan for t, p in zip(flips[tk_col], pos)]
    return out

def per_flip(F, ret, yr, eras):
    for c in F.columns:
        on, off = F[c] == 1, F[c] == 0
        cells = ' | '.join(f"{e} {ret[on & yr.between(a, b)].mean()*100:+.2f} vs {ret[off & yr.between(a, b)].mean()*100:+.2f}" for e, a, b in eras)
        print(f"    {c:24s} ON {on.mean():4.0%} | ON {ret[on].mean()*100:+.2f}% vs OFF {ret[off].mean()*100:+.2f}% | {cells}")
def fmt(nm, r, n):
    c = mstats(r); return f"  {nm:40s} trades {n:5d} | CAGR {c[1]:+6.1%} Sh {c[0]:.2f} DD {c[2]:6.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
ERAS = (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))

# ===================================================================== LC
print('=' * 25, 'LARGE-CAP BOOK (live rules: 6 slots, ratio order, 8% breaker, one per name)', '=' * 25, flush=True)
C = pd.read_pickle('/home/claude/data772/f782.pkl').reset_index(drop=True)
LCd = L.load_lc(); calL = SPY.index[SPY.index >= '2017-01-03']; nL = sorted(LCd)
d4 = {t: L.bars4h(t) for t in nL}
FL = conditions(LCd, nL, calL, None, 1, C, 'entry', 'tk', d4)
FL['COUNT'] = FL.fillna(0).sum(1); print('  conditions ON share: ' + ', '.join(f"{c.split()[0]} {FL[c].mean():.0%}" for c in FL.columns if c != 'COUNT'), flush=True)
per_flip(FL.drop(columns='COUNT'), C.ret, C.entry.dt.year, ERAS)
bdL = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def bookL(skip=None, prio=None):
    Y = C if skip is None else C[~skip]
    Y = Y.assign(pr=0.0 if prio is None else -prio.loc[Y.index].fillna(0).values).sort_values(['entry', 'pr', 'RATIO', 'h1', 'tk'], ascending=[True, True, False, True, True], kind='stable')
    op = []; pend = []; real = [0.0]; hist = []; pnl = {}; n = 0
    for e, x, r, tk in zip(Y.entry.values, Y.exit.values, Y.ret.values, Y.tk.values):
        for xt, rr in sorted([q for q in pend if q[0] <= e], key=lambda z: z[0]): real[0] += np.log1p(rr / 6); hist.append((xt, real[0]))
        pend = [q for q in pend if q[0] > e]; op = [o for o in op if o[0] > e]
        if hist:
            t0 = e - np.timedelta64(28, 'D'); pre = [h for t, h in hist if t < t0]; win = [h for t, h in hist if t >= t0]
            if real[0] - max([pre[-1] if pre else 0.0] + win) < np.log1p(-.08): continue
        if len(op) >= 6 or any(k == tk for _, k in op): continue
        op.append((x, tk)); pend.append((x, r)); n += 1; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + r / 6
    return pd.Series(pnl).reindex(bdL).fillna(0.0), n
base, nb = bookL(); print(fmt('BASE', base, nb)); RES = []
for c in [c for c in FL.columns if c != 'COUNT']:
    for mode in ('skip', 'prio'):
        r, n = bookL(skip=(FL[c] == 0).values) if mode == 'skip' else bookL(prio=FL[c])
        ok, ne, p = verdict(r, base, bdL); RES.append(('LC', c, mode, ok)); print(fmt(f"{c} [{mode}]", r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}", flush=True)
r, n = bookL(prio=FL['COUNT']); ok, ne, p = verdict(r, base, bdL); RES.append(('LC', 'COUNT', 'rank', ok)); print(fmt('COUNT rank (more conditions first)', r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")

# ===================================================================== SC
print('\n' + '=' * 25, 'SUB-$5 BOOK (772 group: score >= cut, 8 slots, score order)', '=' * 25, flush=True)
A_ = pd.read_pickle('/home/claude/data772/flips772.pkl').reset_index(drop=True); REF = json.load(open('daily_base5_ref.json'))
SCd = L.load_sc(); calS = SPY.index[SPY.index >= '2017-06-01']; nS = sorted(SCd)
CLS = pd.DataFrame({t: SCd[t].close for t in nS}).reindex(calS); DVS = pd.DataFrame({t: SCd[t].dv for t in nS}).reindex(calS); ELS = (CLS < 5) & (DVS >= 5e5)
A_ = A_[A_.tk.isin(nS)].reset_index(drop=True)
FS = conditions(SCd, nS, calS, ELS, 0, A_, 'd', 'tk'); FS['COUNT'] = FS.fillna(0).sum(1)
print('  conditions ON share: ' + ', '.join(f"{c.split()[0]} {FS[c].mean():.0%}" for c in FS.columns if c != 'COUNT'))
print('  per flip (all gated sub-$5 flips):'); per_flip(FS.drop(columns='COUNT'), A_.ret, A_.d.dt.year, ERAS)
G = A_[A_.sc >= REF['cut']].copy(); lo, hi = G.ret.quantile([.01, .99]); G['rw'] = G.ret.clip(lo, hi); bdS = pd.bdate_range('2019-01-01', A_.x.max())
def bookS(skip=None, prio=None):
    T = G if skip is None else G[~skip.loc[G.index]]
    T = T.assign(pr=0.0 if prio is None else -prio.loc[T.index].fillna(0).values).sort_values(['d', 'pr', 'sc'], ascending=[True, True, False])
    op = []; pnl = {}; n = 0
    for d, x, r in zip(T.d, T.x, T.rw):
        op = [o for o in op if o > d]
        if len(op) >= 8: continue
        op.append(x); n += 1; pnl[x] = pnl.get(x, 0) + r / 8
    return pd.Series(pnl).reindex(bdS).fillna(0.0), n
base, nb = bookS(); print(fmt('BASE', base, nb))
for c in [c for c in FS.columns if c != 'COUNT']:
    for mode in ('skip', 'prio'):
        r, n = bookS(skip=(FS[c] == 0)) if mode == 'skip' else bookS(prio=FS[c])
        ok, ne, p = verdict(r, base, bdS); RES.append(('SC', c, mode, ok)); print(fmt(f"{c} [{mode}]", r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}", flush=True)
r, n = bookS(prio=FS['COUNT']); ok, ne, p = verdict(r, base, bdS); RES.append(('SC', 'COUNT', 'rank', ok)); print(fmt('COUNT rank (more conditions first)', r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
print('\nPASSES:', [x for x in RES if x[3]] or 'none', f'of {len(RES)} looks')
pickle.dump(dict(FL=FL, FS=FS, RES=RES), open('/home/claude/data808/r810.pkl', 'wb'))
