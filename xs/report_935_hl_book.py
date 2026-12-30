"""935 (declared in IDEOLOGY before results): HH -> HL entries inside the live large-cap book (t713A candidates, 6 slots, RATIO order, vector exit). Run from repo root."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
from vector_pine import run_state_machine
import report_933_hh_hl as M
T = pd.read_pickle(SP + 't713A.pkl')['T']; C = T[T.entry >= '2019-08-13'].reset_index(drop=True)
AGG = M.AGG; VARS = ('E2p5', 'S5', 'S3', 'E4')
def bars15(tk):
    fs = sorted(glob.glob(f'{M.LSE}{tk}_15m_*.parquet'))
    if not fs: return None
    x = pd.read_parquet(fs[-1]); x['t'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    x = x.drop_duplicates('t').set_index('t').sort_index()[['open', 'high', 'low', 'close', 'volume']]; x['volume'] = x.volume.fillna(0)
    m = x.index.hour * 60 + x.index.minute; return x[(m >= 240) & (m < 960)]
def to1h(x):
    mm = x.index.hour * 60 + x.index.minute; k = x.index.normalize() + pd.to_timedelta((mm - 30) // 60 * 60 + 30, unit='m')
    X = x.groupby(k).agg(AGG); return X
def signals(X, i, j, p0):
    """bar indices of the first E2p5 / S5 / S3 / E4 entries inside (i, j] for a long that flipped at i; same rules as 933d / 934."""
    o, h, l, c, v = (X[k].values for k in ('open', 'high', 'low', 'close', 'volume'))
    B = l[max(p0, 0):i + 1].min(); lo_ = max(0, i - 200); ph = M.pivots(h[lo_:j + 1], 5, True); pl = M.pivots(l[lo_:j + 1], 5, False)
    off = lo_; prior = np.where(np.isfinite(ph[:i - off + 1]))[0]
    if not len(prior): return {}
    RH = ph[prior[-1]]; hh = next((t for t in range(i + 1, j + 1) if c[t] > RH), None)
    if hh is None: return {}
    out = {}
    e2 = next((t for t in range(hh + 1, j + 1) if np.isfinite(pl[t - off]) and pl[t - off] > B), None)
    if e2 is not None: out['E2p5'] = e2
    va = pd.Series(v[max(0, i - 40):j + 1]).rolling(20, min_periods=10).mean().shift(1).values; vb = max(0, i - 40)
    st = next((t for t in range(hh + 1, j + 1) if c[t] < c[t - 1]), None)
    if st is None: return out
    plo = np.inf; pv = []
    for t in range(st, j + 1):
        plo = min(plo, l[t])
        if plo <= B: break
        a = va[t - vb]; vr = v[t] / a if a and a > 0 else np.nan; pv.append(vr)
        if 'E4' not in out and t > st and c[t] > h[t - 1]: out['E4'] = t
        if 'S3' not in out and t > st and c[t - 1] < o[t - 1] and c[t] > o[t] and c[t] >= o[t - 1] and o[t] <= c[t - 1]: out['S3'] = t
        if 'S5' not in out and t > st and len(pv) > 1 and np.nanmean(pv[:-1]) < .8 and c[t] > o[t] and vr >= 1.2: out['S5'] = t
        if len(out) == 4: break
    return out
rows = []; chk = []
for tk, g in C.groupby('tk'):
    x = bars15(tk)
    if x is None: continue
    for track, X in (('15m', x), ('1h', to1h(x))):
        gg = g[g.h1 == (track == '1h')]
        if not len(gg): continue
        step = pd.Timedelta('15min') if track == '15m' else pd.Timedelta('1h')
        ends = X.index + step; ends = ends.where(~((X.index.hour == 15) & (X.index.minute == 30) & (track == '1h')), X.index + pd.Timedelta('30min'))
        rg, lv, at, fl = run_state_machine(X); flips = [(i, s) for i, s in fl]; fidx = {i: k for k, (i, s) in enumerate(flips)}
        endpos = pd.Series(np.arange(len(X)), index=ends); endpos = endpos[~endpos.index.duplicated(keep='last')]
        c15 = x.close; c15e = pd.Series(c15.values, index=x.index + pd.Timedelta('15min'))
        for ridx, r in gg.iterrows():
            ex_px = c15e.asof(r.exit); en_px = c15e.asof(r.entry)
            if not np.isfinite(ex_px) or not np.isfinite(en_px): continue
            chk.append((r.ret, ex_px / en_px - 1))
            # flip bar = the bar of this track whose close is at or just before the entry (premarket flips enter at 09:30)
            ep = endpos[endpos.index <= r.entry]; xp = endpos[endpos.index <= r.exit]
            if not len(ep) or not len(xp): continue
            i, j = int(ep.iloc[-1]), int(xp.iloc[-1])
            if j <= i + 2: continue
            prior_flips = [k for k, s in flips if k < i and s == -1]; p0 = prior_flips[-1] if prior_flips else i - 40
            sig = signals(X, i, j, p0)
            for vname in VARS:
                if vname not in sig: continue
                e = sig[vname]; et = ends[e]
                if et.hour * 60 + et.minute < 570: et = et.normalize() + pd.Timedelta('9h30min')
                if et >= r.exit: continue
                npx = c15e.asof(et)
                if np.isfinite(npx): rows.append(dict(cid=ridx, var=vname, entry=et, ret=ex_px / npx - 1))
chk = np.array(chk); print(f'935: {len(C):,} candidates; bar-rebuilt baseline return vs candidate return: corr {np.corrcoef(chk[:, 0], chk[:, 1])[0, 1]:.3f}, '
                          f'median abs diff {np.median(np.abs(chk[:, 0] - chk[:, 1])):.4f} (n {len(chk)})')
S = pd.DataFrame(rows)
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(D):
    Y = D.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; pnl = {}; n = 0; w = 0
    for e, x, r in zip(Y.entry.values, Y.exit.values, Y.ret.values):
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(x); n += 1; w += r > 0; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + r / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), n, w / max(n, 1)
def fmt(nm, r, n, w):
    c = mstats(r); return f"  {nm:22s} trades {n:5d} win {w:5.1%} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
base, nb, wb = book(C); print(fmt('LIVE (flip entry)', base, nb, wb))
for vname in VARS:
    s = S[S['var'] == vname].set_index('cid'); D = C.loc[C.index.isin(s.index)].copy(); D['entry'] = s.loc[D.index, 'entry'].values; D['ret'] = s.loc[D.index, 'ret'].values
    r, n, w = book(D); ok, ne, p = verdict(r, base, bd)
    print(fmt(f'{vname} entry', r, n, w) + f" | covers {len(D) / len(C):.0%} of candidates | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
    for tr in ('15m', '1h'):
        m = D.h1 == (tr == '1h'); m0 = C.h1 == (tr == '1h')
        print(f"      {tr} track: candidates with the signal {m.sum():,} of {m0.sum():,} | mean ret {D[m].ret.mean():+.3%} (same candidates at flip entry {C.loc[D[m].index].ret.mean():+.3%}) | win {(D[m].ret > 0).mean():.1%} vs {(C.loc[D[m].index].ret > 0).mean():.1%}")
S.to_pickle('/home/claude/data928/hlbook935.pkl')
