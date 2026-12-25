"""876: diagnostic of the large-cap book (live rules): per-trade economics, fake-outs, giveback, utilisation, beta, and oracle bounds for selection and exits."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_707_learner_largecap import bars15
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
C = pd.read_pickle('/home/claude/data833/c851.pkl').reset_index(drop=True)
src = open('xs/report_873_rank.py').read(); exec(src[src.index('bd = pd.bdate_range'):src.index('def mtm(')])
C['R0'] = C.RATIO; base, took, contested = book(C, 'R0'); T = C.loc[took].copy()
# MFE (peak) and MAE per taken trade from 15m bars
bars = {}
for f in glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet'):
    tk = f.split('/')[-1].split('_15m')[0]
    if tk in set(T.tk): bars[tk] = bars15(f)
pk, tr, days = [], [], []
for r in T.itertuples():
    H = bars[r.tk]; e, x = pd.Timestamp(r.entry), pd.Timestamp(r.exit); k0 = H.index.searchsorted(e - pd.Timedelta('15min')); kx = H.index.searchsorted(x)
    p0 = H.close.iat[k0] if k0 < len(H) and H.index[k0] == e - pd.Timedelta('15min') else (H.open.iat[k0] if k0 < len(H) and H.index[k0] == e else np.nan)
    seg = H.iloc[k0 + 1:kx]; pk.append(seg.high.max() / p0 - 1 if len(seg) and p0 == p0 else np.nan); tr.append(seg.low.min() / p0 - 1 if len(seg) and p0 == p0 else np.nan); days.append((x - e).total_seconds() / 86400)
T['mfe'], T['mae'], T['days'] = pk, tr, days; ret = T.ret
c0 = mstats(base); yrs = len(bd) / 252
print(f"BOOK (live rules): {len(T):,} trades in {yrs:.1f} years = {len(T) / yrs:.0f} a year | CAGR {c0[1]:+.1%} Sh {c0[0]:.2f} | avg trade {ret.mean():+.3%}, median {ret.median():+.3%}")
print(f"   arithmetic: {len(T) / yrs:.0f} trades x {ret.mean():+.3%} / 6 slots = {len(T) / yrs * ret.mean() / 6:+.1%} a year simple (before compounding)")
w, l = ret[ret > 0], ret[ret <= 0]
print(f"   win rate {len(w) / len(T):.0%} | avg win {w.mean():+.2%} | avg loss {l.mean():+.2%} | top 10% of trades = {ret.nlargest(len(T) // 10).sum() / ret.sum():.0%} of total P&L | median hold {T.days.median():.1f} days")
fk = T.mfe < .005
print(f"FAKE-OUTS (peak < +0.5% before the vector exit): {fk.mean():.0%} of trades, avg {T[fk].ret.mean():+.2%} -> cost {T[fk].ret.sum() / 6 / yrs:+.1%} a year | the rest avg {T[~fk].ret.mean():+.2%}")
gb = (T.mfe - T.ret)[T.ret > 0]
print(f"GIVEBACK: winners peaked at {T[T.ret > 0].mfe.mean():+.2%} on average and kept {T[T.ret > 0].ret.mean():+.2%} ({T[T.ret > 0].ret.sum() / T[T.ret > 0].mfe.sum():.0%} of the peak); all trades peaked at {T.mfe.mean():+.2%} and kept {T.ret.mean():+.2%}")
print(f"   losers that were up first: {((T.ret <= 0) & (T.mfe > .01)).mean():.0%} of trades were +1% or more at some point and still closed at a loss (avg {T[(T.ret <= 0) & (T.mfe > .01)].ret.mean():+.2%})")
# utilisation
occ = pd.Series(0.0, index=bd)
for r in T.itertuples(): occ.loc[bd[(bd >= pd.Timestamp(r.entry).normalize()) & (bd < pd.Timestamp(r.exit).normalize())]] += 1 / 6
print(f"CAPITAL: invested {occ.mean():.0%} of days on average; all 6 slots full {(occ >= .99).mean():.0%} of days; empty {(occ == 0).mean():.0%}; breaker or no-candidate idle")
print(f"COMPETITION: {len(C):,} candidates, {len(T):,} taken ({len(T) / len(C):.0%}); candidates average {C.ret.mean():+.3%}, taken {ret.mean():+.3%}, not taken {C.drop(index=took).ret.mean():+.3%}; same-bar contests lost {contested:,}")
D = pd.read_pickle('/home/claude/data833/r869_book_daily.pkl'); b = np.polyfit(D.SPY, D.book, 1)[0]
print(f"MARKET: beta {b:.2f} x SPY {(1 + D.SPY).prod() ** (252 / len(D)) - 1:+.1%}/yr = ~{b * ((1 + D.SPY).prod() ** (252 / len(D)) - 1):+.1%}/yr of the return is market exposure")
print("\nUPPER BOUNDS (not achievable; they show where the room is):")
C['ORA'] = C.ret; r, n, _ = book(C, 'ORA'); print(f"   perfect same-bar picking (order by the actual result): CAGR {mstats(r)[1]:+.1%} Sh {mstats(r)[0]:.2f}")
r, n, _ = book(C[C.ret > -.005], 'R0'); print(f"   never take a fake-out that loses more than 0.5% (perfect skip): CAGR {mstats(r)[1]:+.1%} Sh {mstats(r)[0]:.2f} ({len(n):,} trades)")
X = C.copy(); X = X[X.index.isin(took)]
for cap in (.5, .3):
    Y = C.copy(); m = Y.index.isin(took); Y.loc[m, 'ret'] = np.where(T.mfe.reindex(Y.index[m]).values > .01, np.maximum(Y.loc[m, 'ret'].values, cap * T.mfe.reindex(Y.index[m]).values), Y.loc[m, 'ret'].values)
    r, n, _ = book(Y, 'R0'); print(f"   keep at least {cap:.0%} of every peak above +1% (exit-quality bound): CAGR {mstats(r)[1]:+.1%} Sh {mstats(r)[0]:.2f}")
r, n, _ = book(C.assign(ret=C.ret), 'R0'); 
lev = base * 1.5; print(f"   same trades at 1.5x size (9 slots of capital in 6): CAGR {mstats(lev)[1]:+.1%} Sh {mstats(lev)[0]:.2f} DD {mstats(lev)[2]:.1%}")
