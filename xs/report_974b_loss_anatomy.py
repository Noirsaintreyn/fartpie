"""974 B (declared): anatomy of the tree's biggest losses (X1)."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M, report_957_stock_5m as SM
B = pd.read_pickle('/home/claude/data938/b967.pkl'); S7 = pd.read_pickle('/home/claude/data938/s967.pkl')[['tk', 't', 'WEAK', 'F_ovh', 'F_avwap4h', 'V_ATRP_hi']]
PB = (B.rg_W == 1) & (B.rg_D == -1) & (B.rg_4h == 1) & (B.rg_1h == 1); RU = (B.dl_4h > .34) & (B.since_D > 3.38) & (B.since_D <= 4.48)
T = B[PB | RU].copy(); T['tier'] = np.where(PB[T.index], 'A', 'B'); T = T.merge(S7, on=['tk', 't'], how='left')
ed = pd.read_pickle('/home/claude/data902/earn.pkl'); sys.path.insert(0, 'xs'); from report_689_reversal_regime import SP
e690 = pd.read_pickle(SP + 'earn690.pkl'); e690['acc'] = pd.to_datetime(e690.acc, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
spy = SM.load(glob.glob(SM.LSE + 'SPY_15m_*.parquet')[0]); spyd = spy.groupby(spy.index.normalize()).close.last()
out = []
for tk, g in T.groupby('tk'):
    L = SM.load(glob.glob(f'{SM.LSE}{tk}_5m_2018-01-01_2026-09-*.parquet')[0]); SM._cache.clear(); HT = M.htf_frames(L, ('4h',)); X4 = HT['4h']; rg4, lv4, at4, _ = M.vec(X4)
    day = L.index.normalize(); D = L.groupby(day).agg(M.AGG); dix = D.index; gap = (D.open / D.close.shift() - 1).values
    if tk in ed and isinstance(ed[tk], dict) and ed[tk].get('ed') is not None and len(ed[tk]['ed']):
        ts = pd.to_datetime(ed[tk]['ed'].index).tz_convert('America/New_York').tz_localize(None)
    else: ts = pd.DatetimeIndex(e690[e690.tk == tk].acc)
    late = (ts.hour * 60 + ts.minute) >= 960; rx = np.unique(np.where(late, np.searchsorted(dix.values, ts.normalize().values, side='right'), np.searchsorted(dix.values, ts.normalize().values, side='left')))
    rxd = set(dix[rx[rx < len(dix)]])
    p4 = np.searchsorted(X4.index.values, g.t.values, side='right') - 2
    for (i, r), p in zip(g.iterrows(), p4):
        line = lv4[p] - .35 * at4[p] if p >= 0 and rg4[p] == 1 else np.nan
        d0, d1 = r.t.normalize(), r.exit_X1.normalize(); k0, k1 = dix.searchsorted(d0), dix.searchsorted(d1)
        gs = gap[k0 + 1:k1 + 1]; hold_days = dix[k0 + 1:k1 + 1]
        earn_in = any(d in rxd for d in hold_days); exit_gap = gap[k1] if k1 > k0 and k1 < len(gap) else 0.0
        s0 = spyd.asof(r.t); s1 = spyd.asof(r.exit_X1) if r.exit_X1 <= spyd.index[-1] else np.nan
        out.append(dict(idx=i, line_pct=(r.c - line) / r.c if np.isfinite(line) else np.nan, min_gap=np.nanmin(gs) if len(gs) else 0.0, exit_gap=exit_gap,
                        exit_on_gap=bool(k1 > k0 and exit_gap < -.02), earn_in=earn_in, earn_exit=dix[k1] in rxd if k1 < len(dix) else False, spy_hold=s1 / s0 - 1 if np.isfinite(s1) else np.nan))
O = pd.DataFrame(out).set_index('idx'); T = T.join(O); T['yr'] = T.t.dt.year
T.drop(columns=['stair']).to_pickle('/home/claude/data938/t974.pkl')
cut = T.ret_X1.quantile(.10); W = T[T.ret_X1 <= cut]; Rr = T[T.ret_X1 > cut]
def d(c, fmt='{:+.2%}', agg='mean'):
    a, b = getattr(W[c], agg)(), getattr(Rr[c], agg)(); return f"{fmt.format(a)} vs {fmt.format(b)}"
print(f"974B LOSS ANATOMY: {len(T):,} tree trades (X1). Worst 10% = return <= {cut:+.2%} ({len(W):,} trades, avg {W.ret_X1.mean():+.2%}) vs the other 90% (avg {Rr.ret_X1.mean():+.2%}).")
print(f"  share of ALL losses (sum of negative returns) that the worst 10% carry: {W.ret_X1.sum() / T[T.ret_X1 < 0].ret_X1.sum():.0%}")
print(f"  earnings report inside the hold:           {d('earn_in', '{:.0%}')}   (exit ON an earnings reaction day: {d('earn_exit', '{:.0%}')})")
print(f"  exit on a gap-down day (< -2%):            {d('exit_on_gap', '{:.0%}')}")
print(f"  worst overnight gap during the hold:       {d('min_gap')}  (median {d('min_gap', agg='median')})")
print(f"  distance to the 4h exit line at entry (%): {d('line_pct', agg='median')} median  (in 4h ATRs: {W.dl_4h.median():.2f} vs {Rr.dl_4h.median():.2f})")
print(f"  SPY return over the hold:                  {d('spy_hold', agg='median')} median")
print(f"  hold (days):                               {W.hold_X1.median() / 78:.1f} vs {Rr.hold_X1.median() / 78:.1f} median; peak before exit {W.peak_X1.median():+.2%} vs {Rr.peak_X1.median():+.2%}")
print(f"  daily ATR%:                                {d('ATRP', agg='median')} median; high-ATR% share {d('V_ATRP_hi', '{:.0%}')}")
print(f"  tier A share {(W.tier == 'A').mean():.0%} vs {(Rr.tier == 'A').mean():.0%}; WEAK {d('WEAK', '{:.0%}')}; heavy overhead {d('F_ovh', '{:.0%}')}; below 4h-AVWAP {d('F_avwap4h', '{:.0%}')}")
print("  by year, share of trades in the worst 10%: " + ' ; '.join(f"{y} {(g.ret_X1 <= cut).mean():.0%}" for y, g in T.groupby('yr')))
print("\n  how the worst losses are made (worst 10%):")
a = W.exit_on_gap | W.earn_exit
print(f"    exit came on a gap-down or earnings day: {a.mean():.0%} of them, avg {W[a].ret_X1.mean():+.2%}; the rest (slid to the line) avg {W[~a].ret_X1.mean():+.2%}")
print(f"    loss beyond the planned line distance (exit slippage below the line): median {(W.ret_X1 + W.line_pct).median():+.2%} (ret + distance); other trades {(Rr[Rr.ret_X1 < 0].ret_X1 + Rr[Rr.ret_X1 < 0].line_pct).median():+.2%}")
print(f"    trades that first went UP (+3% peak) before ending in the worst 10%: {(W.peak_X1 >= .03).mean():.0%}")
print("\n  conditional loss rates (share ending in the worst 10%):")
for nm, msk in (('earnings inside hold', T.earn_in), ('no earnings inside hold', ~T.earn_in), ('line distance top fifth', T.line_pct >= T.line_pct.quantile(.8)), ('line distance bottom fifth', T.line_pct <= T.line_pct.quantile(.2)),
                ('high ATR%', T.V_ATRP_hi == 1), ('WEAK', T.WEAK == 1), ('SPY fell >3% over the hold', T.spy_hold < -.03)):
    g = T[msk]; print(f"    {nm:28s} {(g.ret_X1 <= cut).mean():4.0%} of {len(g):6,}  | win {(g.ret_X1 > 0).mean():.0%} mean {g.ret_X1.mean():+.2%}")
