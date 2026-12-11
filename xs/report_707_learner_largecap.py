"""Report 707 (declared in IDEOLOGY.md 707): the 300-trade online learner on the LARGE-CAP SCREENER book (wide_T trades, 15m + 1h, ratio >= 1.5).
Inputs (staged from the Mac): /mnt/user-data/uploads/fartpie/xs/ext/wide_T.parquet and lse_ohlcv_cache/<TK>_15m_*.parquet. Daily context: daily660.
Env TEST_BARS=<dir> + TEST_TRADES=<pkl> run the pipeline on a substitute set (code check only)."""
import os, sys, glob, json, numpy as np, pandas as pd, warnings, yfinance as yf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_703_cta_stocks import cta
from vector_pine import run_state_machine
from sklearn.linear_model import LogisticRegression
UP = '/mnt/user-data/uploads/fartpie/'
SECT = {k.replace('.', '-'): v for k, v in json.load(open('sp500_sectors.json')).items()}
N, COST, WINDOW = 6, 2e-4, 300

def naive(ix):
    ix = pd.to_datetime(ix); return ix.tz_localize(None) if getattr(ix, 'tz', None) is not None else ix

def clean(q):
    q = q.dropna(subset=['open', 'high', 'low', 'close']); q = q[(q.close > 0) & (q.high >= q.low)].copy(); q.index = naive(q.index); return q[~q.index.duplicated()].sort_index()

def asof_prior(s, day):
    """value at the last date strictly before `day` (daily context known at an intraday entry)"""
    k = s.index.searchsorted(pd.Timestamp(day).normalize()) - 1; return s.iat[k] if k >= 0 else np.nan

def bars15(path):
    H = pd.read_parquet(path); H['dt'] = pd.to_datetime(H.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    m = H.dt.dt.hour * 60 + H.dt.dt.minute; H = H[(m >= 570) & (m < 960) & (H.volume > 0)].drop_duplicates('dt').sort_values('dt').set_index('dt')[['open', 'high', 'low', 'close', 'volume']]
    return H

def intraday_feats(H, entries):
    """15m and 1h vector features at the last completed bar before each entry time."""
    r15, l15, a15, _ = run_state_machine(H[['open', 'high', 'low', 'close']].assign(datetime=H.index)); r15, l15, a15 = np.asarray(r15), np.asarray(l15, float), np.asarray(a15, float)
    H1 = H.resample('1h', origin='start_day', offset='9h30min', label='left', closed='left').agg(dict(open='first', high='max', low='min', close='last', volume='sum')).dropna(subset=['close'])
    r1, l1, a1, _ = run_state_machine(H1[['open', 'high', 'low', 'close']].assign(datetime=H1.index)); r1, l1, a1 = np.asarray(r1), np.asarray(l1, float), np.asarray(a1, float)
    end1 = H1.index + pd.to_timedelta(np.where(H1.index.hour == 15, 30, 60), unit='m')
    c, o, v = H.close.values, H.open.values, H.volume.values.astype(float); idx = H.index; out = []
    for e in entries:
        k = idx.searchsorted(e) - 1                                                          # last 15m bar that STARTED before the entry -> completed at the entry
        j = end1.searchsorted(e, side='right') - 1                                            # last completed 1h bar
        if k < 30 or not a15[k] > 0: out.append({}); continue
        med = np.median(v[max(0, k - 20):k]) if k >= 20 else np.nan
        d = dict(RISK15=(c[k] - (l15[k] - 0.35 * a15[k])) / a15[k], ATRP15=a15[k] / c[k], RVOL15=v[k] / med if med and med > 0 else np.nan,
                 PUSH15=(c[k] / c[k - 8] - 1) / (a15[k] / c[k]), STR15=(c[k] - o[k]) / a15[k], TOD=(e.hour * 60 + e.minute) - 570, BULL1H=np.nan, RISK1H=np.nan)
        if j >= 30 and a1[j] > 0: d.update(BULL1H=float(r1[j] == 1), RISK1H=(H1.close.values[j] - (l1[j] - 0.35 * a1[j])) / a1[j])
        out.append(d)
    return pd.DataFrame(out)

def daily_context(RAW, names):
    spy = clean(RAW['SPY']); sr = np.log(spy.close).diff(); ctx = {}
    vx = yf.download('^VIX', start='2015-01-01', end='2026-12-11', progress=False, auto_adjust=False)['Close']; vx = (vx.iloc[:, 0] if isinstance(vx, pd.DataFrame) else vx); vx.index = naive(vx.index)
    ctx['VIXREL'] = (vx <= vx.rolling(20).mean()).astype(float); ctx['VIXZ'] = (vx - vx.rolling(252).mean()) / vx.rolling(252).std()
    ctx['SPYRV'] = sr.rolling(20).std() * np.sqrt(252); p, dp = cta(spy.close, spy.high, spy.low); ctx['SPYCTA'], ctx['SPYDCTA'] = p, dp
    ctx['MKT'] = pd.Series((np.asarray(run_state_machine(spy[['open', 'high', 'low', 'close']].assign(datetime=spy.index))[0]) == 1).astype(float), index=spy.index)
    REG, R20 = {}, {}
    for tk in sorted(set(SECT) & set(RAW)):
        q = clean(RAW[tk])
        if len(q) < 300: continue
        REG[tk] = pd.Series(np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]), index=q.index); R20[tk] = q.close.pct_change(20)
    REG = pd.DataFrame(REG).sort_index(); R20 = pd.DataFrame(R20).sort_index(); bull = (REG == 1).astype(float).where(REG.notna())
    ctx['NFL'] = ((REG == 1) & (REG.shift(1) != 1) & REG.shift(1).notna()).sum(axis=1).astype(float)
    sect = {s: (bull[[t for t in bull.columns if SECT.get(t) == s]].mean(axis=1), R20[[t for t in R20.columns if SECT.get(t) == s]].mean(axis=1) - spy.close.pct_change(20).reindex(R20.index)) for s in set(SECT.values())}
    per = {}
    for tk in names:
        if tk not in RAW: continue
        q = clean(RAW[tk]); c = q.close; lr = np.log(c).diff(); rv10 = lr.rolling(10).std()
        reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); atr = pd.Series(np.asarray(atr, float), index=q.index)
        W = q.resample('W-FRI').agg(dict(open='first', high='max', low='min', close='last')).dropna(subset=['close']); W.index = q.index[q.index.searchsorted(W.index, side='right') - 1]; W = W[~W.index.duplicated()]
        rw, lw, aw, _ = run_state_machine(W[['open', 'high', 'low', 'close']].assign(datetime=W.index))
        wb = pd.Series((np.asarray(rw) == 1).astype(float), index=W.index); wd = pd.Series((np.asarray(lw, float) - W.close.values) / np.asarray(aw, float), index=W.index)
        sp_al = sr.reindex(q.index)
        per[tk] = dict(DBULL=pd.Series((np.asarray(reg) == 1).astype(float), index=q.index), DATRP=atr / c, D5=(c / c.shift(5) - 1) / (atr / c), RS5=np.log(c / c.shift(5)) - np.log(spy.close / spy.close.shift(5)).reindex(q.index),
                       N1=(rv10 <= rv10.rolling(20).mean()).astype(float), WBULL=wb, WD=wd, OWNCTA=cta(c, q.high, q.low)[0], CORR=lr.rolling(60).corr(sp_al), BETA=lr.rolling(60).cov(sp_al) / sp_al.rolling(60).var(),
                       SBULL=sect[SECT[tk]][0] if tk in SECT else None, SREL=sect[SECT[tk]][1] if tk in SECT else None)
    return ctx, per

if __name__ == '__main__':
    bars_dir = os.getenv('TEST_BARS', UP + 'lse_ohlcv_cache'); trades = os.getenv('TEST_TRADES')
    if trades: T = pd.read_pickle(trades)
    else: T = pd.read_parquet(UP + 'xs/ext/wide_T.parquet'); T = T[T.sp & (T.ratio >= 1.5)].copy()
    T['entry'] = naive(T.entry); T['exit'] = naive(T.exit); T = T.sort_values(['entry', 'ratio', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').reset_index(drop=True)
    T['y'] = (T.ret > 0).astype(int); names = sorted(set(T.tk)); RAW = pd.read_pickle(SP + 'daily660.pkl')
    ctx, per = daily_context(RAW, names); OP, CL, parts = {}, {}, []
    for tk in names:
        f = sorted(glob.glob(f'{bars_dir}/{tk}_15m_*.parquet'))
        if not f: print('no bars', tk); continue
        H = bars15(f[-1]); OP[tk] = H.open; CL[tk] = H.close.groupby(H.index.normalize()).last()
        g = T[T.tk == tk]; F = intraday_feats(H, list(g.entry)); F.index = g.index; parts.append(F)
    T = T.join(pd.concat(parts))
    for k, s in ctx.items(): T[k] = [asof_prior(s, e) for e in T.entry]
    for k in ('DBULL', 'DATRP', 'D5', 'RS5', 'N1', 'WBULL', 'WD', 'OWNCTA', 'CORR', 'BETA', 'SBULL', 'SREL'):
        T[k] = [asof_prior(per[t][k], e) if t in per and per[t][k] is not None else np.nan for t, e in zip(T.tk, T.entry)]
    E = pd.read_pickle(SP + 'earn690.pkl') if os.path.exists(SP + 'earn690.pkl') else None                       # earnings reaction in the last 5 sessions (gap sign)
    T['E_UP'] = 0.0; T['E_DN'] = 0.0
    if E is not None:
        E = E.copy(); E['acc'] = pd.to_datetime(E.acc, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
        for tk in names:
            if tk not in RAW or tk not in set(E.tk): continue
            q = clean(RAW[tk]); di = q.index; a = E[E.tk == tk].acc; day = a.dt.normalize(); late = (a.dt.hour * 60 + a.dt.minute) >= 960
            rx = np.unique(np.where(late, np.searchsorted(di.values, day.values, side='right'), np.searchsorted(di.values, day.values, side='left'))); rx = rx[rx < len(di)]
            gap = pd.Series(q.open.values[rx] / q.close.values[np.maximum(rx - 1, 0)] - 1, index=di[rx])
            for ix, e in zip(T.index[T.tk == tk], T.entry[T.tk == tk]):
                k = di.searchsorted(e.normalize()); w = gap[(gap.index <= e.normalize()) & (gap.index >= di[max(0, k - 4)])]
                if len(w): T.loc[ix, 'E_UP'], T.loc[ix, 'E_DN'] = float(w.iloc[-1] > 0), float(w.iloc[-1] <= 0)
    hw, hn = [], []
    for tk, g in T.groupby('tk'):
        ex = g.sort_values('exit')
        for ix, e in zip(g.index, g.entry): m = ex[ex.exit < e].tail(10); hw.append((ix, m.y.mean() if len(m) else np.nan)); hn.append((ix, float(len(m))))
    T['HWIN'] = pd.Series(dict(hw)); T['HN'] = pd.Series(dict(hn)); T['H1F'] = T.h1.astype(float); T['RATIO'] = T.ratio.astype(float)
    FEATS = ['H1F', 'RATIO', 'RISK15', 'ATRP15', 'RVOL15', 'PUSH15', 'STR15', 'TOD', 'BULL1H', 'RISK1H', 'DBULL', 'DATRP', 'D5', 'RS5', 'N1', 'WBULL', 'WD', 'OWNCTA', 'CORR', 'BETA', 'SBULL', 'SREL',
             'VIXREL', 'VIXZ', 'SPYRV', 'SPYCTA', 'SPYDCTA', 'MKT', 'NFL', 'E_UP', 'E_DN', 'HWIN', 'HN']
    X = T[FEATS].astype(float).replace([np.inf, -np.inf], np.nan).clip(-50, 50); print('coverage: ' + ', '.join(f"{f} {X[f].notna().mean():.0%}" for f in FEATS if X[f].notna().mean() < .97)); T[FEATS] = X.fillna(X.median())
    T['day'] = T.entry.dt.normalize(); T['score'] = np.nan; ex = T.sort_values('exit')
    for d in np.sort(T.day.unique()):
        Wn = ex[ex.exit < d].tail(WINDOW); today = T.index[T.day == d]
        if len(Wn) < WINDOW or Wn.y.nunique() < 2: continue
        m_, s_ = Wn[FEATS].mean(), Wn[FEATS].std().replace(0, 1).fillna(1)
        T.loc[today, 'score'] = LogisticRegression(C=0.1, max_iter=500).fit((Wn[FEATS] - m_) / s_, Wn.y).predict_proba((T.loc[today, FEATS] - m_) / s_)[:, 1]
    tt = T.entry.values; v = T.score.values; p50 = np.full(len(T), np.nan); p80 = np.full(len(T), np.nan)
    for d in np.unique(T.day.values):
        a, b = np.searchsorted(tt, d - np.timedelta64(90, 'D')), np.searchsorted(tt, d); m = T.day.values == d; w = v[a:b]; w = w[~np.isnan(w)]
        if len(w) >= int(os.getenv('MINH', '100')): p50[m], p80[m] = np.quantile(w, .5), np.quantile(w, .8)
    T['p50'], T['p80'] = p50, p80; S = T[T.score.notna() & T.p50.notna()].copy(); st = S.entry.min()
    S['y_'] = S.entry.dt.year; ERA = (('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))
    print(f"\n707: {len(T)} candidate trades ({T.tk.nunique()} names), scored from {st:%Y-%m-%d}: {len(S)}")
    for lab, m in (('top 20%', S.score >= S.p80), ('top half', S.score >= S.p50), ('bottom half', S.score < S.p50)):
        print(f"  {lab:11s} " + ' | '.join(f"{n} {S[m & S.y_.between(*yy)].ret.mean():+.2%} win {np.mean(S[m & S.y_.between(*yy)].ret > 0):.0%} (n {int((m & S.y_.between(*yy)).sum())})" for n, yy in ERA))
    def taken(D, key):
        D = D.sort_values(['entry', key, 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; out = []
        for e, x, r, tk in zip(D.entry.values, D.exit.values, D.ret.values, D.tk.values):
            op = [o for o in op if o > e]
            if len(op) >= N: continue
            op.append(x); out.append((tk, pd.Timestamp(e), pd.Timestamp(x), r))
        return out
    allc = pd.DataFrame(CL).sort_index(); Dx = allc.index[allc.index >= st]
    def book(TK):
        Rr = pd.Series(0.0, index=Dx)
        for tk, e, x, r in TK:
            if tk not in OP: continue
            p0, p1 = OP[tk].get(e), OP[tk].get(x)
            if p0 is None or p1 is None or not p0 > 0: p0, p1 = 1.0, 1.0 + r
            d0, d1 = e.normalize(), x.normalize(); c = CL[tk]; mid = c[(c.index >= d0) & (c.index < d1)]
            path = pd.concat([pd.Series([p0], index=[d0 - pd.Timedelta(seconds=1)]), mid, pd.Series([p1 * (1 - COST)], index=[d1])])
            rr = path.pct_change().dropna(); rr.index = rr.index.normalize(); rr = rr.groupby(level=0).apply(lambda z: (1 + z).prod() - 1)
            Rr = Rr.add(rr.reindex(Dx).fillna(0) / N, fill_value=0)
        return Rr
    def stats(s):
        e = (1 + s).cumprod(); y = (s.index[-1] - s.index[0]).days / 365.25; return e.iloc[-1] ** (1 / y) - 1, (e / e.cummax() - 1).min(), s.mean() / s.std() * 252 ** .5
    V = {'LIVE': (S, 'RATIO'), 'FILTER': (S[S.score >= S.p50], 'RATIO'), 'TOP': (S[S.score >= S.p80], 'RATIO'), 'RANK': (S, 'score')}; R = {}
    print(f'\nBook: 6 slots, no breaker, 2bp, daily MTM, from {st:%Y-%m-%d}')
    for nm, (D, key) in V.items():
        TK = taken(D, key); s = book(TK); R[nm] = s; c_, dd, sh = stats(s)
        print(f"  {nm:7s} trades {len(TK):5d} win {np.mean([t[3] > 0 for t in TK]):.0%} | CAGR {c_:+.1%} Sharpe {sh:.2f} maxDD {dd:.1%} | " + ' '.join(f"{n} {stats(s[str(yy[0]):str(yy[1])])[0]:+.1%}/{stats(s[str(yy[0]):str(yy[1])])[1]:.0%}" for n, yy in ERA))
    b = R['LIVE']; cb = stats(b)
    for nm in ('FILTER', 'TOP', 'RANK'):
        s = R[nm]; cs = stats(s); ne = sum(stats(s[str(yy[0]):str(yy[1])])[0] >= stats(b[str(yy[0]):str(yy[1])])[0] for _, yy in ERA)
        print(f"  {nm} vs LIVE: Sharpe {cs[2]:.2f} vs {cb[2]:.2f}, maxDD {cs[1]:.1%} vs {cb[1]:.1%}, eras >= {ne}/3 -> {'REPLACE' if cs[2] > cb[2] and cs[1] >= cb[1] and ne >= 2 else 'keep LIVE'}")
    pd.DataFrame(R).to_parquet(SP + 'site707_daily.parquet')
