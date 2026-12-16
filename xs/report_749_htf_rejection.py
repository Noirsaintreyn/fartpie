"""Report 749 (IDEOLOGY 749): higher-timeframe vector rejection (pullback into the HTF stop line that holds) + lower-timeframe vector flip entry."""
import os, sys, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import UP, clean
from report_718_intraday_learner import mstats
from report_736_vector_stories import load15, agg
from report_740_afml_lc import wbook, verdict, ec, E3
from vector_pine import run_state_machine
PAIRS = [('15m', '1h'), ('15m', '4h'), ('1h', '4h'), ('1h', 'D'), ('4h', 'D')]; COST = 0.0003

def htf(B):
    reg, lv, atr, _ = run_state_machine(B[['open', 'high', 'low', 'close']].assign(datetime=B.index)); reg, lv, atr = np.asarray(reg), np.asarray(lv, float), np.asarray(atr, float)
    stop = lv - 0.35 * atr; lo, c = B.low.values, B.close.values; end = B.tend.values.astype('datetime64[ns]')
    rej = np.zeros(len(B), bool); rej[1:] = (reg[1:] == 1) & (reg[:-1] == 1) & (lo[1:] <= stop[1:] + 0.5 * atr[1:]) & (c[1:] > stop[1:]) & (atr[1:] > 0)
    act = np.zeros(len(B), bool)                                         # bar k is inside an active window if a rejection happened on j in [k-3, k-1] and the HTF stayed bull through k-1
    for j in np.where(rej)[0]:
        for k in range(j + 1, min(j + 4, len(B))):
            if reg[k - 1] != 1: break
            act[k] = True
    return dict(end=end, reg=reg, act=act, close=c)

if __name__ == '__main__':
    files = {os.path.basename(f).split('_15m_')[0]: f for f in sorted(glob.glob(UP + 'lse_ohlcv_cache/*_15m_*.parquet'))}
    A = pd.read_pickle(SP + 'a720.pkl'); A['t'] = pd.to_datetime(A.t); A['exit'] = pd.to_datetime(A.exit); RAW = pd.read_pickle(SP + 'daily660.pkl')
    A = A[A.tk.isin(files)].copy()
    for h in ('1h', '4h', 'D'): A[f'AL_{h}'] = False; A[f'RJ_{h}'] = False; A[f'XB_{h}'] = np.nan; A[f'XBT_{h}'] = pd.NaT
    for tk, g in A.groupby('tk'):
        H = load15(files[tk]); m = H.index.hour * 60 + H.index.minute; R = H[(m >= 570) & (m < 960)]
        E15 = (R.index + pd.Timedelta('15min')).values.astype('datetime64[ns]'); C15 = R.close.values
        Hs = {'1h': agg(R, '1h'), '4h': agg(R, '4h')}
        if tk in RAW:
            q = clean(RAW[tk]); Dd = q[['open', 'high', 'low', 'close']].copy(); ix = pd.DatetimeIndex(pd.to_datetime(Dd.index)); Dd.index = ix.tz_localize(None) if ix.tz is not None else ix
            Dd['tend'] = Dd.index.normalize() + pd.Timedelta(hours=16); Hs['D'] = Dd
        ts = g.t.values.astype('datetime64[ns]'); k15 = np.searchsorted(E15, ts, side='right') - 1; px = np.where(k15 >= 0, C15[np.clip(k15, 0, None)], np.nan)
        for h, B in Hs.items():
            X = htf(B); k = np.searchsorted(X['end'], ts, side='right')         # HTF bar index in progress at t = k (bars < k completed); state known = completed bar k-1
            kk = np.clip(k - 1, 0, len(B) - 1); ok = k >= 1
            al = ok & (X['reg'][kk] == 1); rj = ok & np.array([X['act'][min(i, len(B) - 1)] if i < len(B) else False for i in k]) & al
            A.loc[g.index, f'AL_{h}'] = al; A.loc[g.index, f'RJ_{h}'] = rj
            xb = np.full(len(g), np.nan); xbt = np.full(len(g), np.datetime64('NaT'), dtype='datetime64[ns]')   # EXIT B: hold until the HTF bull state ends
            for n, (i, p) in enumerate(zip(kk, px)):
                if not (al[n] and p > 0): continue
                j = i + 1
                while j < len(B) and X['reg'][j] == 1: j += 1
                if j < len(B): xb[n] = X['close'][j] / p - 1 - 2 * COST; xbt[n] = X['end'][j]
            A.loc[g.index, f'XB_{h}'] = xb; A.loc[g.index, f'XBT_{h}'] = xbt
        print(f'  {tk}', flush=True)
    A['run'] = A.groupby('tf').net.transform(lambda x: (x >= x.quantile(.9)).astype(float)); tr = A.t.dt.year.between(2019, 2021)
    A.to_pickle(SP + 's749.pkl'); bd_all = {}
    print('\n749 per trade (mean net / median / win / runners)   [train 19-21 | test 2018 + 22+]')
    for ltf, h in PAIRS:
        Q = A[A.tf == ltf]; tq = tr.loc[Q.index]
        def d(x): return f"{x.net.mean():+.2%} / {x.net.median():+.2%} / {(x.net > 0).mean():.0%} / {x.run.mean():.0%} (n {len(x)})"
        def db(x, c): return f"{x[c].mean():+.2%} / {x[c].median():+.2%} / {(x[c] > 0).mean():.0%} (n {x[c].notna().sum()})"
        al, rj = Q[f'AL_{h}'].astype(bool), Q[f'RJ_{h}'].astype(bool)
        print(f"  {ltf} | {h}: rejection share {rj.mean():.1%} of flips ({rj[al].mean():.1%} of aligned)")
        print(f"     ALL     {d(Q[tq])} | {d(Q[~tq])}\n     ALIGNED {d(Q[al & tq])} | {d(Q[al & ~tq])}\n     REJ  A  {d(Q[rj & tq])} | {d(Q[rj & ~tq])}")
        print(f"     ALIGNED exit B {db(Q[al & tq], f'XB_{h}')} | {db(Q[al & ~tq], f'XB_{h}')}\n     REJ     exit B {db(Q[rj & tq], f'XB_{h}')} | {db(Q[rj & ~tq], f'XB_{h}')}")
    print('\n749 books (718, 6 slots, random order) vs ALL flips of the LTF:')
    for ltf, h in PAIRS:
        Q = A[A.tf == ltf].copy(); bd = pd.bdate_range(Q.t.min().normalize(), Q.exit.max().normalize()); ra, na = wbook(Q, 'net', bd, rng=np.random.default_rng(1)); ca = mstats(ra)
        print(f"  {ltf} | {h}: ALL trades {na} CAGR {ca[1]:+.1%} Sharpe {ca[0]:.2f} maxDD {ca[2]:.1%} | " + ' '.join(f"{e} {ec(ra, a, b):+.1%}" for e, (a, b) in E3))
        rj = Q[f'RJ_{h}'].astype(bool); tq = tr.loc[Q.index]; al = Q[f'AL_{h}'].astype(bool)
        for ex in ('A', 'B'):
            D = Q[rj].copy()
            col = 'net'
            if ex == 'B':
                D = D[D[f'XB_{h}'].notna() & D[f'XBT_{h}'].notna()].copy(); D['net'] = D[f'XB_{h}']; D['exit'] = pd.to_datetime(D[f'XBT_{h}']); col = f'XB_{h}'
            bd2 = pd.bdate_range(bd.min(), max(bd.max(), D.exit.max().normalize())); ra2 = ra.reindex(bd2).fillna(0.0)
            r, n = wbook(D, 'net', bd2, rng=np.random.default_rng(1)); c = mstats(r); ok, ne, p = verdict(r, ra2, bd2)
            beat = (Q[rj & tq][col].mean() > Q[al & tq][col].mean()) and (Q[rj & ~tq][col].mean() > Q[al & ~tq][col].mean())
            print(f"     REJ exit {ex} trades {n:4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3) + f" | eras {ne}/3, P {p:.0%}, beats ALIGNED per trade both halves {'yes' if beat else 'no'} -> {'PASS' if ok and beat else 'fail'}", flush=True)
