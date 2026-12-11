"""Report 696 (declared in IDEOLOGY.md 696): A options-model agreement; B calls instead of stock on daily flips (Theta EOD quotes);
C 2x/3x ETFs instead of stock on daily flips (mapping verified by regression). Rey's fills on the underlying: buy the flip close, sell the close that ends the bull state."""
import sys, io, json, zipfile, numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
from report_689_reversal_regime import SP
from sklearn.linear_model import LogisticRegression
MAIN = '/home/claude/wt_main/live_data/'; ZIP = SP.replace('/ext/', '/theta/theta_backup.zip')
SPX = set(t.replace('.', '-') for t in json.load(open('sp500_tickers.json')))

def cl_t(df, ind, col, grp):
    ok = ind.notna() & df[col].notna(); d, i_ = df[ok], ind[ok]
    if (i_ == 1).sum() < 15 or (i_ == 0).sum() < 15: return np.nan, np.nan
    m = sm.OLS(d[col].values.astype(float), sm.add_constant(i_.values.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(d[grp])[0]}); return m.params[1], m.tvalues[1]

def index_flips(q, tk, cost=0.0004):
    q = q.dropna(subset=['open', 'high', 'low', 'close']); q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index)
    reg = np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]); c = q.close.values; rows = []
    for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
        if i < 260 or q.index[i] < pd.Timestamp('2017-06-01'): continue
        x = next((j for j in range(i + 1, len(c)) if reg[j] != 1), None)
        if x is not None: rows.append(dict(tk=tk, t=q.index[i], exit=q.index[x], net=c[x] / c[i] - 1 - 2 * cost))
    return rows

if __name__ == '__main__':
    # ================= A
    m = pd.read_csv(MAIN + 'model_flips.csv', parse_dates=['entry'])
    g = m.groupby(['tk', 'entry', 'tf']).agg(K=('tag', 'nunique'), ret=('ret', 'first'), tags=('tag', lambda s: '+'.join(sorted(set(s))))).reset_index()
    g['WIN'] = (g.ret > 0).astype(float); g['y'] = g.entry.dt.year; g['grp'] = g.entry.dt.date.astype(str)
    print(f"A OPTIONS-MODEL AGREEMENT: {len(m)} model rows -> {len(g)} distinct flips ({g.entry.min():%Y-%m} -> {g.entry.max():%Y-%m})")
    for tf in ('15m', '1h'):
        G = g[g.tf == tf]
        print(f"  {tf}: " + ' | '.join(f"K={k}: n {int((G.K == k).sum())}, win {G[G.K == k].WIN.mean():.1%}, mean {1e4 * G[G.K == k].ret.mean():+.0f}bp" for k in sorted(G.K.unique())))
        ind = pd.Series(np.where(G.K >= 2, 1.0, np.where(G.K == 1, 0.0, np.nan)), index=G.index); tr = G.y.between(2019, 2021)
        a, b, c_ = cl_t(G, ind, 'WIN', 'grp'), cl_t(G[tr], ind[tr], 'WIN', 'grp'), cl_t(G[~tr], ind[~tr], 'WIN', 'grp')
        ok = b[0] > 0 and c_[0] > 0 and c_[1] >= 3
        print(f"    K>=2 minus K=1 win rate: {100 * a[0]:+.1f} pts [t {a[1]:+.1f}] | train {100 * b[0]:+.1f} [t {b[1]:+.1f}] | test {100 * c_[0]:+.1f} [t {c_[1]:+.1f}] -> {'PASS' if ok else 'fail'}")
        top = G.groupby('tags').agg(n=('WIN', 'size'), win=('WIN', 'mean'), bp=('ret', lambda r: 1e4 * r.mean())).query('n >= 40').sort_values('win', ascending=False).head(6)
        print('    best tag combos (n >= 40): ' + ' | '.join(f"{t} {r.win:.0%} ({int(r.n)}, {r.bp:+.0f}bp)" for t, r in top.iterrows()))

    # ================= selector (695 daily LARGE FULL LOGIT, refit on train exactly)
    T = pd.read_pickle(SP + 'tables695.pkl')['daily']; L = T[(T.px >= 5) & T.tk.isin(SPX)].copy()
    F = ['PUSH_Z', 'GAPSHARE', 'RVOL', 'RISK', 'ATRP', 'MKT', 'E_UP', 'E_DN', 'RS5']; tr = L.y.between(2019, 2021)
    X = L[F].astype(float).clip(-50, 50); med = X[tr].median(); mu = X[tr].fillna(med).mean(); sd = X[tr].fillna(med).std().replace(0, 1); Xs = ((X.fillna(med) - mu) / sd).values
    lg = LogisticRegression(C=0.5, max_iter=3000).fit(Xs[tr.values], (L[tr].net > 0).astype(int)); L['P'] = lg.predict_proba(Xs)[:, 1]; cut = L[tr].P.quantile(0.8)
    L['TOP'] = (L.P >= cut).astype(float); TOP = set(zip(L[L.TOP == 1].tk, L[L.TOP == 1].t))
    E = pd.read_pickle(SP + 'e682.pkl')[['tk', 't', 'exit', 'net']]
    RAW = pd.read_pickle(SP + 'daily660.pkl')
    import yfinance as yf
    extra = {}
    for tk in ('DIA', 'SOXX'):
        x = yf.download(tk, start='2016-06-01', end='2026-12-09', auto_adjust=True, progress=False); x.columns = [c[0].lower() for c in x.columns]; extra[tk] = x
    IDX = pd.DataFrame(sum([index_flips(RAW[t], t) for t in ('SPY', 'QQQ', 'IWM')] + [index_flips(extra[t], t) for t in ('DIA', 'SOXX')], []))
    FL = pd.concat([E, IDX], ignore_index=True); FL['TOP'] = [float((a, b) in TOP) for a, b in zip(FL.tk, FL.t)]; FL['y'] = FL.t.dt.year; FL['mon'] = FL.t.dt.to_period('M').astype(str)
    print(f"\nselector: daily LARGE FULL LOGIT refit, train cut {cut:.3f}; {int(FL.TOP.sum())} top flips in the daily set")

    # ================= B calls
    z = zipfile.ZipFile(ZIP); files = {}
    for n in z.namelist():
        p = n.split('/')
        if len(p) == 3 and p[2].endswith('.parquet'): files.setdefault(p[1], {})[p[2][-15:-8]] = n
    cache = {}
    def month(tk, ym):
        key = (tk, ym)
        if key not in cache:
            if len(cache) > 6: cache.pop(next(iter(cache)))
            f = files.get(tk, {}).get(ym)
            if f is None: cache[key] = None
            else:
                x = pd.read_parquet(io.BytesIO(z.read(f)), columns=['expiration', 'strike', 'right', 'kind', 'created', 'bid', 'ask'])
                x = x[(x.kind == 'eod') & (x.bid > 0) & (x.ask >= x.bid)].copy(); x['d'] = pd.to_datetime(x.created.str[:10]); x['exp'] = pd.to_datetime(x.expiration); cache[key] = x
        return cache[key]
    def quotes(tk, d):
        x = month(tk, f'{d:%Y-%m}'); return None if x is None else x[x.d == d]
    rows = []
    for tk, F_ in FL[FL.tk.isin(files)].groupby('tk'):
        for _, r in F_.sort_values('t').iterrows():
            d0 = r.t.normalize(); q = quotes(tk, d0)
            if q is None or not len(q): continue
            ex = q[q.exp >= d0 + pd.Timedelta(days=90)]
            if not len(ex): continue
            e0 = ex.exp.min(); ch = ex[ex.exp == e0]; c = ch[ch.right == 'CALL'].set_index('strike'); p = ch[ch.right == 'PUT'].set_index('strike')
            ks = c.index.intersection(p.index)
            if not len(ks): continue
            k = min(ks, key=lambda s: abs((c.loc[s, 'bid'] + c.loc[s, 'ask']) / 2 - (p.loc[s, 'bid'] + p.loc[s, 'ask']) / 2)) if c.index.is_unique and p.index.is_unique else None
            if k is None: continue
            a0, m0 = c.loc[k, 'ask'], (c.loc[k, 'bid'] + c.loc[k, 'ask']) / 2
            xd = r.exit.normalize(); forced = xd > e0 - pd.Timedelta(days=7)
            if forced: xd = e0 - pd.Timedelta(days=7)
            got = None
            for back in range(0, 6):
                dd = xd - pd.Timedelta(days=back); qx = quotes(tk, dd)
                if qx is not None and len(qx):
                    hit = qx[(qx.exp == e0) & (qx.strike == k) & (qx.right == 'CALL')]
                    if len(hit): got = hit.iloc[0]; break
            if got is None: continue
            rows.append(dict(tk=tk, t=r.t, exit=r.exit, TOP=r.TOP, y=r.y, mon=r.mon, net=r.net, call=got.bid / a0 - 1, call_mid=((got.bid + got.ask) / 2) / m0 - 1, forced=float(forced),
                             spread=(c.loc[k, 'ask'] - c.loc[k, 'bid']) / m0, dte=(e0 - d0).days))
    C = pd.DataFrame(rows)
    print(f"\nB CALLS (first expiry >= 90 days, ATM by put-call parity, buy ask / sell bid): {len(C)} trades on {C.tk.nunique()} names, forced early exits {C.forced.mean():.0%}, median entry spread {C.spread.median():.1%} of mid")
    def summ(D, lab):
        if not len(D): return
        print(f"  {lab:26s} n {len(D):5d} | CALL win {np.mean(D.call > 0):.0%}, mean {D.call.mean():+.1%}, median {D.call.median():+.1%}, lost >= 80% {np.mean(D.call <= -0.8):.0%} | mid-to-mid mean {D.call_mid.mean():+.1%}"
              f" | STOCK win {np.mean(D.net > 0):.0%}, mean {D.net.mean():+.2%}, median {D.net.median():+.2%} | 3x stock mean {3 * D.net.mean():+.2%}")
    for lab, D in (('all flips', C), ('selector top 20%', C[C.TOP == 1]), ('rest', C[C.TOP == 0]), ('all, train 19-21', C[C.y.between(2019, 2021)]), ('all, test', C[~C.y.between(2019, 2021)]),
                   ('top, test', C[(C.TOP == 1) & ~C.y.between(2019, 2021)]), ('index ETFs', C[C.tk.isin(['SPY', 'QQQ', 'IWM', 'DIA'])])):
        summ(D, lab)
    C.to_pickle(SP + 'e696_calls.pkl')

    # ================= C leveraged ETFs
    cand = {'TQQQ': 'QQQ', 'QLD': 'QQQ', 'UPRO': 'SPY', 'SPXL': 'SPY', 'SSO': 'SPY', 'TNA': 'IWM', 'SOXL': 'SOXX', 'UDOW': 'DIA', 'NVDL': 'NVDA', 'NVDU': 'NVDA', 'NVDX': 'NVDA',
            'TSLL': 'TSLA', 'TSLT': 'TSLA', 'AAPU': 'AAPL', 'AMZU': 'AMZN', 'MSFU': 'MSFT', 'GGLL': 'GOOGL', 'METU': 'META', 'FBL': 'META', 'AMDL': 'AMD', 'CONL': 'COIN', 'MSTU': 'MSTR',
            'MSTX': 'MSTR', 'PLTU': 'PLTR', 'AVL': 'AVGO', 'NFXL': 'NFLX', 'TSMX': 'TSM', 'SMCX': 'SMCI', 'MUU': 'MU', 'ORCX': 'ORCL', 'CRWL': 'CRWD', 'HOOX': 'HOOD', 'UBER': None}
    cand = {k: v for k, v in cand.items() if v}
    Y = yf.download(sorted(cand), start='2016-06-01', end='2026-12-09', auto_adjust=True, progress=False, group_by='ticker', threads=True)
    und = {**{t: RAW[t].close for t in RAW}, **{t: extra[t].close for t in extra}}
    res = []
    print('\nC LEVERAGED ETFs (mapping check: slope of ETF daily return on the underlying, R^2)')
    for etf, u in cand.items():
        try: e = Y[etf].Close.dropna()
        except Exception: continue
        if u not in und or len(e) < 120: print(f"  {etf} ({u}): no data"); continue
        uc = und[u].copy(); uc.index = pd.to_datetime(uc.index).tz_localize(None) if getattr(uc.index, 'tz', None) else pd.to_datetime(uc.index); e.index = pd.to_datetime(e.index).tz_localize(None) if getattr(e.index, 'tz', None) else e.index
        J = pd.concat([e.pct_change(), uc.pct_change()], axis=1, keys=['e', 'u']).dropna()
        if len(J) < 100: continue
        k = float((J.e * J.u).sum() / (J.u ** 2).sum()); r2 = 1 - ((J.e - k * J.u) ** 2).sum() / ((J.e - J.e.mean()) ** 2).sum()
        ok = r2 >= 0.9 and k >= 1.3
        Fu = FL[(FL.tk == u) & (FL.t >= e.index[0] + pd.Timedelta(days=5)) & (FL.exit <= e.index[-1])]
        for _, r in Fu.iterrows():
            try: er = e.asof(r.exit) / e.asof(r.t) - 1; ur = uc.asof(r.exit) / uc.asof(r.t) - 1
            except Exception: continue
            if ok: res.append(dict(etf=etf, u=u, k=k, t=r.t, TOP=r.TOP, etf_ret=er, und_ret=ur, decay=er - k * ur))
        print(f"  {etf} ({u}): slope {k:.2f}, R^2 {r2:.2f}, {e.index[0]:%Y-%m} -> {e.index[-1]:%Y-%m}, flips {len(Fu)} -> {'used' if ok else 'DROPPED'}")
    R = pd.DataFrame(res)
    if len(R):
        R['kret'] = R.k * R.und_ret
        print(f"  pooled {len(R)} flip-ETF pairs: ETF win {np.mean(R.etf_ret > 0):.0%} vs underlying {np.mean(R.und_ret > 0):.0%}; ETF mean {R.etf_ret.mean():+.2%} vs k x underlying {R.kret.mean():+.2%}; "
              f"path/decay mean {R.decay.mean():+.2%}, median {R.decay.median():+.2%}; winners decay {R[R.und_ret > 0].decay.mean():+.2%}, losers {R[R.und_ret <= 0].decay.mean():+.2%}")
        for etf, D in R.groupby('etf'): print(f"    {etf:5s} k {D.k.iloc[0]:.2f} n {len(D):3d}: ETF mean {D.etf_ret.mean():+.2%} vs k x und {D.kret.mean():+.2%} (decay {D.decay.mean():+.2%}); win {np.mean(D.etf_ret > 0):.0%}")
        T_ = R[R.TOP == 1]
        if len(T_): print(f"  selector top only: n {len(T_)}, ETF mean {T_.etf_ret.mean():+.2%} vs k x und {T_.kret.mean():+.2%}, win {np.mean(T_.etf_ret > 0):.0%}")
        R.to_pickle(SP + 'e696_etf.pkl')
