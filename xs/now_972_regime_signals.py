"""972: what to look for in the current SPY regime (4h bear, daily bear, weekly bull since Nov 2 2026), what fired since, and which names are armed now.
Filters are the 971 survivors: skip WEAK, heavy overhead volume, close below the 4h-regime AVWAP; tag high ATR %. Run: python -I xs/now_972_regime_signals.py"""
import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M, report_957_stock_5m as SM
RAW = '/home/claude/data968/raw/'; NAMES = [x.strip() for x in open('/home/claude/data968/names.txt') if x.strip() and x.strip() != 'SPY']
def yb(tk, iv):
    r = json.load(open(f'{RAW}{tk}_{iv}.json'))['chart']['result'][0]; q = r['indicators']['quote'][0]
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)).dropna(subset=['close'])
    d = d[~d.index.duplicated(keep='last')].sort_index(); d['volume'] = d.volume.fillna(0).astype(float)
    if iv in ('5m', '60m'): mm = d.index.hour * 60 + d.index.minute; d = d[(mm >= 570) & (mm < 960)]
    else: d.index = d.index.normalize()
    return d
def frames(tk):
    L5 = yb(tk, '5m'); H1 = yb(tk, '60m'); D = yb(tk, '1d'); Wk = yb(tk, '1wk'); mm = H1.index.hour * 60 + H1.index.minute
    H4 = H1.groupby(H1.index.normalize() + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')).agg(M.AGG)
    Wd = D.groupby(D.index - pd.to_timedelta(D.index.weekday, unit='D')).agg(M.AGG); Wo = Wk[(Wk.index < Wd.index[0]) & (Wk.index.weekday == 0)]
    return L5, {'1h': H1, '4h': H4, 'D': D, 'W': pd.concat([Wo, Wd])}
R = pd.read_pickle('/home/claude/data968/flips968.pkl'); T = pd.read_pickle('/home/claude/data968/trades968.pkl')
for X in (R, T):
    X['F_ovh'] = X.ovh > .312; X['F_av4h'] = X.avwap_4h < 0; X['CLEAN'] = ~X.WEAK & ~X.F_ovh & ~X.F_av4h
    X['why'] = X.apply(lambda r: ', '.join([k for k, v in (('WEAK', r.WEAK), ('heavy overhead', r.F_ovh), ('below 4h-regime AVWAP', r.F_av4h)) if v]) or 'clean', axis=1)
since = pd.Timestamp('2026-11-02'); Z = T[(T.t >= since) & (T.tier != '')].sort_values('t')
print(f"972 SIGNALS IN THE CURRENT SPY REGIME (4h bear + daily bear + weekly bull, since {since:%b %d}); 57 stocks; data through Dec 31 2026 close")
for tier in ('A', 'B'):
    g = Z[Z.tier == tier]; c = g[g.CLEAN]; f = g[~g.CLEAN]
    print(f"\nTIER {tier}: {len(g)} trades (one position per stock). CLEAN {len(c)}: win {(c.ret_X1 > 0).mean():.0%} avg {c.ret_X1.mean():+.2%} | filtered out {len(f)}: win {(f.ret_X1 > 0).mean():.0%} avg {f.ret_X1.mean():+.2%}")
    print(g.assign(entry=g.t.dt.strftime('%b %d %H:%M'), status=np.where(g.open_X1, 'OPEN', g.exit_X1.dt.strftime('exit %b %d')), ret=(g.ret_X1 * 100).round(1), peak=(g.peak_X1 * 100).round(1),
                   hivol=np.where(g.HIVOL, 'HIGH VOL', ''))[['tk', 'entry', 'c', 'status', 'ret', 'peak', 'why', 'hivol']].to_string(index=False))
# armed now: states that a 5m long flip on the next session (Jan 2) would see
S7 = pd.read_pickle('/home/claude/data938/s967.pkl'); T7 = S7[S7.half == 'train']; atrp_cut, rvm_cut = T7.ATRP.quantile(.8), T7.RVm.quantile(.8)
held = set(T[T.open_X1].tk); rows = []
for tk in NAMES:
    L5, HT = frames(tk); c = float(L5.close.iat[-1]); st = {}
    for tf in ('1h', '4h', 'D', 'W'):
        X = HT[tf]; rg, lv, at, fl = M.vec(X); k = len(X) - (2 if tf == 'W' else 1)      # the current week (Dec 28 - Jan 2) is incomplete
        fidx = [i for i, _ in fl if i <= k]; st[tf] = dict(rg=rg[k], lv=lv[k], at=at[k], since=k - fidx[-1] if fidx else np.nan, rstart=X.index[fidx[-1]] if fidx else None)
    dl4 = (c - (st['4h']['lv'] - st['4h']['rg'] * .35 * st['4h']['at'])) / st['4h']['at']; sd = st['D']['since']
    A = st['W']['rg'] == 1 and st['D']['rg'] == -1 and st['4h']['rg'] == 1 and st['1h']['rg'] == 1; Bt = dl4 > .34 and 28.4 < sd <= 87.2
    if not (A or Bt): continue
    rg5, lv5, at5, fl5 = M.vec(L5); D = HT['D']; pc = D.close.shift(); tr = pd.concat([D.high - D.low, (D.high - pc).abs(), (D.low - pc).abs()], axis=1).max(axis=1)
    atrp = float(tr.ewm(alpha=1 / 14, adjust=False).mean().iat[-1] / D.close.iat[-1]); rvm = float((np.log(D.close / pc) ** 2).rolling(22).mean().iat[-1])
    z = D.tail(60); lo, hi, vv = z.low.values, z.high.values, z.volume.values; e = np.linspace(lo.min(), hi.max(), 41); p = np.zeros(40); i0 = np.clip(np.searchsorted(e, lo) - 1, 0, 39); i1 = np.clip(np.searchsorted(e, hi) - 1, 0, 39)
    for a_, b_, w in zip(i0, i1, vv): p[a_:b_ + 1] += w / (b_ - a_ + 1)
    ovh = p[(e[:-1] + e[1:]) / 2 > c].sum() / p.sum()
    a4 = st['4h']['rstart']; xx = L5[L5.index >= a4] if a4 is not None else L5.iloc[:0]
    av4 = (((xx.high + xx.low + xx.close) / 3 * xx.volume).sum() / xx.volume.sum()) if len(xx) and xx.volume.sum() > 0 and a4 >= L5.index[0] else np.nan
    rows.append(dict(tk=tk, tier='A' if A else 'B', close=c, held='HELD (open trade)' if tk in held else '', m5=('bull' if rg5[-1] == 1 else f"bear (flips bull above {lv5[-1] + .35 * at5[-1]:.2f})"),
                     heavy_overhead=bool(ovh > .312), below_4h_avwap=(bool(c < av4) if np.isfinite(av4) else 'n/a (4h regime older than the 5m history)'), high_vol=bool(atrp > atrp_cut or rvm > rvm_cut),
                     d_flip=f"{int(sd)} sessions ago", w_state='bull' if st['W']['rg'] == 1 else 'bear', h4_room=round(dl4, 2)))
N = pd.DataFrame(rows).sort_values(['tier', 'held', 'tk']); pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
print(f"\nARMED NOW (a 5m long flip on Jan 2 would be a signal); pre-checks known at the Dec 31 close (WEAK is only known at the flip bar):")
print(N.to_string(index=False)); N.to_pickle('/home/claude/data968/armed972.pkl')
