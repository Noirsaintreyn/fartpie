"""Report 710 (declared in IDEOLOGY.md 710): lower-TF bull flips after a CONFIRMED higher-TF vector rejection vs the same HTF bear state without one."""
import sys, glob, json, numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from vector_pine import run_state_machine
SPX = set(t.replace('.', '-') for t in json.load(open('sp500_tickers.json')))
ERAS = (('2018', lambda y: y == 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))
KBARS = 10

def naive(ix):
    ix = pd.to_datetime(ix); return ix.tz_localize(None) if getattr(ix, 'tz', None) is not None else ix

def sm4(df):
    r, lv, a, _ = run_state_machine(df[['open', 'high', 'low', 'close']].assign(datetime=df.index)); return np.asarray(r), np.asarray(lv, float), np.asarray(a, float)

def htf_groups(H):
    """per HTF bar: group label for a lower-TF flip whose last completed HTF bar is this one (REJ / BEAR / BULL)."""
    r, lv, a = sm4(H); h, c = H.high.values, H.close.values; n = len(c); lab = np.array(['BULL'] * n, dtype=object); last_conf = -10 ** 9; touch = None
    for j in range(n):
        if r[j] == 1: lab[j] = 'BULL'; touch = None; last_conf = -10 ** 9; continue
        if np.isfinite(lv[j]) and h[j] >= lv[j] and touch is None: touch = j
        if touch is not None and np.isfinite(lv[j]) and a[j] > 0 and c[j] <= lv[j] - a[j]: last_conf = j; touch = None
        lab[j] = 'REJ' if j - last_conf <= KBARS else 'BEAR'
    return pd.Series(lab, index=H.index)

def contrast(D, lab, holdout=False):
    S = D[D.G.isin(['REJ', 'BEAR'])].copy(); S['X'] = (S.G == 'REJ').astype(float)
    def fit(Z):
        if Z.X.sum() < 15 or (1 - Z.X).sum() < 15: return (np.nan, np.nan)
        m = sm.OLS(Z.ret.values, sm.add_constant(Z.X.values)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(Z.mon)[0]}); return m.params[1], m.tvalues[1]
    tr = S.y.between(2019, 2021); a, b, al = fit(S[tr]), fit(S[~tr]), fit(S); er = [(n, fit(S[f(S.y)])[0]) for n, f in ERAS]
    print(f"\n{lab}: {len(D)} flips | " + ' | '.join(f"{g} n {int((D.G == g).sum())} mean {D[D.G == g].ret.mean():+.2%} win {np.mean(D[D.G == g].ret > 0):.0%}" for g in ('REJ', 'BEAR', 'BULL')))
    print(f"  REJ minus BEAR: train {a[0]:+.2%} [t {a[1]:+.1f}] test {b[0]:+.2%} [t {b[1]:+.1f}] all {al[0]:+.2%} [t {al[1]:+.1f}] | eras " + ' '.join(f"{n} {v:+.2%}" for n, v in er))
    if holdout: ok = al[0] == al[0] and al[0] > 0 and al[1] >= 1.65; print(f"  -> holdout {'confirms' if ok else 'no confirm'}"); return ok
    ok = a[0] * b[0] > 0 and abs(b[1]) >= 2 and sum(np.sign(v) == np.sign(b[0]) for _, v in er if v == v) >= 3
    print(f"  -> {'PASS (' + ('better' if b[0] > 0 else 'worse') + ')' if ok else 'fail'}"); return ok

def weekly_tag(Z, RAW):
    out = []
    for tk, g in Z.groupby('tk'):
        if tk not in RAW: out += [(ix, np.nan) for ix in g.index]; continue
        q = RAW[tk].dropna(subset=['open', 'high', 'low', 'close']); q.index = naive(q.index); q = q[~q.index.duplicated()].sort_index()
        W = q.resample('W-FRI').agg(dict(open='first', high='max', low='min', close='last')).dropna(subset=['close']); W.index = q.index[q.index.searchsorted(W.index, side='right') - 1]; W = W[~W.index.duplicated()]
        G = htf_groups(W)
        for ix, t in zip(g.index, g.t):
            j = G.index.searchsorted(pd.Timestamp(t), side='right') - 1; out.append((ix, G.iat[j] if j >= 30 else np.nan))
    return pd.Series(dict(out))

if __name__ == '__main__':
    RAW = pd.read_pickle(SP + 'daily660.pkl'); T = pd.read_pickle(SP + 'tables695.pkl'); res = {}
    print(f'710: REJ = HTF bear with a CONFIRMED rejection (close <= level - 1 HTF ATR after a touch) within the last {KBARS} HTF bars')
    D = T['daily'].copy(); D['t'] = naive(D.t); D['ret'] = D.net; D['G'] = weekly_tag(D, RAW)
    res['A daily S&P'] = contrast(D[(D.px >= 5) & D.tk.isin(SPX)], 'A  DAILY flips vs WEEKLY vector, S&P px>=5')
    res['A daily all'] = contrast(D, 'A  DAILY flips vs WEEKLY vector, all names')
    Hh = T['daily_ho'].copy(); Hh['t'] = naive(Hh.t); Hh['ret'] = Hh.net; HR = pd.read_pickle(SP + 'hold692_daily.pkl'); Hh['G'] = weekly_tag(Hh, {**HR, **RAW})
    res['A holdout'] = contrast(Hh, 'A  fresh-name holdout', holdout=True)
    rows = []
    for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
        tk = f.split('/')[-1].split('_15m_')[0]; H = pd.read_parquet(f); H['dt'] = pd.to_datetime(H.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
        m = H.dt.dt.hour * 60 + H.dt.dt.minute; H = H[(m >= 570) & (m < 960)].drop_duplicates('dt').sort_values('dt').set_index('dt')[['open', 'high', 'low', 'close', 'volume']]
        r, lv, a = sm4(H); c = H.close.values; idx = H.index
        H1 = H.resample('1h', origin='start_day', offset='9h30min', label='left', closed='left').agg(dict(open='first', high='max', low='min', close='last')).dropna(subset=['close'])
        G = htf_groups(H1); end1 = H1.index + pd.to_timedelta(np.where(H1.index.hour == 15, 30, 60), unit='m'); nxt = np.where(r != 1)[0]
        for i in np.where((r[1:] == 1) & (r[:-1] != 1))[0] + 1:
            if i < 200: continue
            x = nxt[nxt > i]
            if not len(x): continue
            x = x[0]; te = idx[i] + pd.Timedelta(minutes=15); j = end1.searchsorted(te, side='right') - 1
            rows.append(dict(tk=tk, t=idx[i], ret=c[x] / c[i] - 1 - 0.0006, G=G.iat[j] if j >= 30 else np.nan))
    B = pd.DataFrame(rows); B['y'] = B.t.dt.year; B['mon'] = B.t.dt.strftime('%Y-%m')
    res['B 15m vs 1h'] = contrast(B, 'B  15m flips vs 1h vector, 54 large-cap screener names')
    print('\nVERDICT 710: ' + ', '.join(f"{k} {'PASS' if v else ('confirms' if False else 'fail')}" if k != 'A holdout' else f"{k} {'confirms' if v else 'no confirm'}" for k, v in res.items()))
