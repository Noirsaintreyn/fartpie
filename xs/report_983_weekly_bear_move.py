"""983 (declared): expected move of weekly bear flips on QQQ / NDX, pooled indexes. Run with python -I."""
import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M
RAW = '/home/claude/data983/raw/'
def load(f):
    r = json.load(open(f'{RAW}{f}_1d.json'))['chart']['result'][0]; q = r['indicators']['quote'][0]
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize())
    d = d.dropna(subset=['open', 'high', 'low', 'close']); d = d[(d[['open', 'high', 'low', 'close']] > 0).all(axis=1)]; d['volume'] = d.volume.fillna(0); return d[~d.index.duplicated(keep='last')]
def weekly(d): return d.groupby(d.index - pd.to_timedelta(d.index.weekday, unit='D')).agg(M.AGG)
def events(sym, last_complete):
    d = load(sym); W = weekly(d); W = W[W.index <= last_complete]; rg, lv, at, fl = M.vec(W)
    c, h, l = W.close.values, W.high.values, W.low.values; pc = np.r_[np.nan, c[:-1]]
    atr = pd.Series(np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1)).ewm(alpha=1 / 14, adjust=False).mean().values
    D = d; drg, *_ = M.vec(D); dreg = pd.Series(drg, index=D.index)
    out = []
    for k, s in fl:
        if s != -1 or k < 30: continue
        nx = np.where(rg[k + 1:] != -1)[0]; e = k + 1 + nx[0] if len(nx) else None; end = e if e is not None else len(W) - 1
        seg = l[k + 1:end + 1]
        if not len(seg): continue
        j = int(np.argmin(seg)); lo = seg[j]; wk_low = j + 1; pre = h[k + 1:k + 1 + wk_low]
        out.append(dict(sym=sym, t=W.index[k], entry=c[k], atr=atr[k], run=1 - lo / c[k], run_atr=(c[k] - lo) / atr[k], wk_low=wk_low, wk_exit=(e - k) if e is not None else np.nan,
                        ret_exit=(c[e] / c[k] - 1) if e is not None else np.nan, dd26=1 - c[k] / h[max(0, k - 25):k + 1].max(), rally=(pre.max() / c[k] - 1) if len(pre) else 0.0, open=e is None, k=k, W=W, rg=rg, dreg=dreg))
    return out, W, rg, atr
LAST = pd.Timestamp('2026-12-28')                  # last completed week (Jan 1 2027 holiday: the week of Dec 28 closed Dec 31)
E = {}; cur = {}
for sym in ('IDX_NDX', 'QQQ', 'IDX_GSPC', 'IDX_DJI', 'IDX_RUT'):
    ev, W, rg, atr = events(sym, LAST); E[sym] = ev; cur[sym] = (W, rg, atr)
def tab(ev, lab):
    X = pd.DataFrame([{k: v for k, v in e.items() if k not in ('W', 'rg', 'dreg')} for e in ev]); C = X[~X.open]
    print(f"\n  {lab}: {len(X)} weekly bear flips ({len(C)} closed)")
    print(f"    downside run to the low (before the weekly flips back bull): median {C.run.median():.1%} (mean {C.run.mean():.1%}); in weekly ATRs median {C.run_atr.median():.2f} (mean {C.run_atr.mean():.2f})")
    print(f"    quartiles: 25% {C.run.quantile(.25):.1%} | 50% {C.run.median():.1%} | 75% {C.run.quantile(.75):.1%} | 90% {C.run.quantile(.9):.1%}")
    print(f"    reach: 1 ATR {(C.run_atr >= 1).mean():.0%}, 2 ATR {(C.run_atr >= 2).mean():.0%}, 3 ATR {(C.run_atr >= 3).mean():.0%} | -5% {(C.run >= .05).mean():.0%}, -10% {(C.run >= .10).mean():.0%}, -20% {(C.run >= .20).mean():.0%}")
    print(f"    weeks to the low: median {C.wk_low.median():.0f} | weeks until the weekly flips back bull: median {C.wk_exit.median():.0f} (25% {C.wk_exit.quantile(.25):.0f}, 75% {C.wk_exit.quantile(.75):.0f})")
    print(f"    return at the bull-flip exit close: median {C.ret_exit.median():+.1%} (share below the flip close {(C.ret_exit < 0).mean():.0%}); biggest counter-rally before the low: median {C.rally.median():+.1%}")
    C = C.assign(era=pd.cut(C.t.dt.year, [1900, 1999, 2009, 2019, 2030], labels=['pre-2000', '2000-09', '2010-19', '2020+']))
    print("    by era (n / median run / median ATRs / reach 2 ATR): " + ' ; '.join(f"{e} {len(g)} / {g.run.median():.1%} / {g.run_atr.median():.2f} / {(g.run_atr >= 2).mean():.0%}" for e, g in C.groupby('era', observed=True)))
    return X
print("983 EXPECTED MOVE OF WEEKLY BEAR FLIPS (weekly bars from daily; the same vector; completed weeks through the week of Dec 28 2026 (closed Dec 31))")
NDX = tab(E['IDX_NDX'], 'NASDAQ-100 (^NDX, 1985+)'); QQQ = tab(E['QQQ'], 'QQQ (1999+)')
POOL = tab(E['IDX_NDX'] + E['IDX_GSPC'] + E['IDX_DJI'] + E['IDX_RUT'], 'POOLED indexes (NDX, S&P 500, Dow, Russell 2000)')
print("\n  every NDX weekly bear flip since 2008 (flip week, run, ATRs, weeks to low, weeks to exit, return at exit):")
for r in NDX[NDX.t >= '2008-01-01'].itertuples():
    print(f"    {r.t:%Y-%m-%d} run {r.run:5.1%} ({r.run_atr:4.1f} ATR) low after {r.wk_low:2d} wk, exit after {('open' if r.open else f'{r.wk_exit:.0f} wk'):>6s}, at exit {('n/a' if r.open else f'{r.ret_exit:+.1%}'):>7s}")
# the current leg
for sym in ('QQQ', 'IDX_NDX'):
    W, rg, atr = cur[sym]; op = [e for e in E[sym] if e['open']]
    if not op: print(f"\n  {sym}: no open weekly bear leg as of the week of Dec 21 (weekly regime {'bull' if rg[-1] == 1 else 'bear'})"); continue
    e = op[-1]; k = e['k']; n_el = len(W) - 1 - k; low_so_far = W.low.values[k + 1:].min(); last = W.close.values[-1]
    print(f"\n  CURRENT {sym} weekly bear leg: flipped the week of {e['t']:%Y-%m-%d} at {e['entry']:.2f}; {n_el} weeks completed; low so far {low_so_far:.2f} ({1 - low_so_far / e['entry']:.1%}, {(e['entry'] - low_so_far) / e['atr']:.2f} ATR); last weekly close {last:.2f} ({last / e['entry'] - 1:+.1%}); weekly ATR at the flip {e['atr']:.2f}")
    dnow = e['dreg']; dstate = dnow.iloc[-1]
    print(f"    daily vector now: {'BULL' if dstate == 1 else 'bear'}")
    # conditional: past legs still bear after n_el weeks
    for ev_list, lab in ((E['IDX_NDX'], 'NDX'), (E['IDX_NDX'] + E['IDX_GSPC'] + E['IDX_DJI'] + E['IDX_RUT'], 'pooled')):
        rows = []
        for x in ev_list:
            if x['open']: continue
            kk = x['k']; ee = kk + int(x['wk_exit'])
            if ee - kk <= n_el: continue                                             # leg had already ended by this stage
            Wx = x['W']; cc = Wx.close.values[kk + n_el]; futlow = Wx.low.values[kk + n_el + 1:ee + 1].min() if ee > kk + n_el else cc
            dd = x['dreg']; dstate_x = dd.asof(Wx.index[kk + n_el] + pd.Timedelta(days=4))
            rows.append(dict(rem=1 - futlow / cc, rem_atr=(cc - futlow) / x['atr'], more_wk=ee - (kk + n_el), ret=Wx.close.values[ee] / cc - 1, dbull=dstate_x == 1,
                             sofar=1 - Wx.low.values[kk + 1:kk + n_el + 1].min() / x['entry']))
        R = pd.DataFrame(rows)
        if not len(R): continue
        alive = len(R) / len([x for x in ev_list if not x['open']])
        print(f"    [{lab}] legs still bear after {n_el} weeks: {len(R)} ({alive:.0%} of closed legs). From that week's close: remaining downside median {R.rem.median():.1%} (75% {R.rem.quantile(.75):.1%}), {R.rem_atr.median():.2f} ATR; "
              f"weeks left median {R.more_wk.median():.0f}; return to the exit median {R.ret.median():+.1%}")
        for b, g in R.groupby('dbull'):
            print(f"      daily vector {'BULL' if b else 'bear (like now)'} at that stage: n {len(g)}, remaining downside median {g.rem.median():.1%} (75% {g.rem.quantile(.75):.1%}), more than 5% further: {(g.rem > .05).mean():.0%}, weeks left median {g.more_wk.median():.0f}, return to exit {g.ret.median():+.1%}")

print("\n983b: split by the drawdown from the prior 26-week high at the flip close (this flip: QQQ about 20% off the 762.86 high)")
for ev_list, lab in ((E['IDX_NDX'], 'NDX'), (E['IDX_NDX'] + E['IDX_GSPC'] + E['IDX_DJI'] + E['IDX_RUT'], 'pooled')):
    X = pd.DataFrame([{k: v for k, v in e.items() if k not in ('W', 'rg', 'dreg')} for e in ev_list]); C = X[~X.open]
    for b, g in C.groupby(C.dd26 >= .15):
        print(f"  [{lab}] drawdown at flip {'>=15%' if b else '<15%'}: n {len(g)}, further downside median {g.run.median():.1%} (75% {g.run.quantile(.75):.1%}), {g.run_atr.median():.2f} ATR, reach -10% {(g.run >= .10).mean():.0%}, -20% {(g.run >= .20).mean():.0%}, weeks to exit {g.wk_exit.median():.0f}, return at exit {g.ret_exit.median():+.1%}")
    for r in C[C.dd26 >= .15].itertuples(): print(f"      {r.sym:9s} {r.t:%Y-%m-%d} off high {r.dd26:.0%} -> further {r.run:.1%}, exit {r.wk_exit:.0f} wk, {r.ret_exit:+.1%}")
