"""Report 703 (declared in IDEOLOGY.md 703): CTA trend-flow proxy (report 312 construction) on stock flips and inside the high-prob top 20%."""
import sys, json, numpy as np, pandas as pd, statsmodels.api as sm, warnings, yfinance as yf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_697_highprob_book import book, metrics
SPX = set(t.replace('.', '-') for t in json.load(open('sp500_tickers.json')))
REF = json.load(open('/home/claude/wt_main/live_data/highprob_ref.json'))
ERAS = (('2018', lambda y: y == 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))

def cta(c, h, l):
    """report 312: 3 windows x 4 stops, position in [-1, 1]; returns (pos, dpos)."""
    atr = (h - l).rolling(14).mean(); out = []
    for w in (21, 63, 126):
        tr = np.sign(c - c.shift(w)); pk = c.rolling(w).max(); tg = c.rolling(w).min()
        for k in (3, 4, 5, 6):
            out.append(((tr > 0) & (c > pk - k * atr)).astype(float) - ((tr < 0) & (c < tg + k * atr)).astype(float))
    pos = pd.concat(out, axis=1).mean(axis=1).where(atr.notna() & c.shift(126).notna()); return pos, pos.diff()

def naive(ix):
    ix = pd.to_datetime(ix); return ix.tz_localize(None) if getattr(ix, 'tz', None) is not None else ix

def at_close(s, days):          # value at the same daily close (daily flips: entry at that close)
    s = s.dropna(); k = s.index.searchsorted(pd.DatetimeIndex(days), side='right') - 1
    return np.where(k >= 0, s.values[np.clip(k, 0, None)], np.nan)

def prior_close(s, days):       # last close strictly before the day (intraday flips)
    s = s.dropna(); k = s.index.searchsorted(pd.DatetimeIndex(days).normalize()) - 1
    return np.where(k >= 0, s.values[np.clip(k, 0, None)], np.nan)

def contrast(D, col, lab, holdout=False, ret='ret'):
    S = D[D[col].notna() & (D[col] != 0)].copy(); S['X'] = (S[col] > 0).astype(float)
    def fit(Z):
        if Z.X.sum() < 15 or (1 - Z.X).sum() < 15: return (np.nan, np.nan)
        m = sm.OLS(Z[ret].values, sm.add_constant(Z.X.values)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(Z.mon)[0]}); return m.params[1], m.tvalues[1]
    tr = S.y.between(2019, 2021); a, b, al = fit(S[tr]), fit(S[~tr]), fit(S); er = [(n, fit(S[f(S.y)])[0]) for n, f in ERAS]
    up, dn, flat = S[S.X == 1], S[S.X == 0], D[D[col] == 0]
    print(f"  {lab:34s} UP n {len(up):5d} {up[ret].mean():+.2%} win {np.mean(up[ret] > 0):.0%} | DOWN n {len(dn):5d} {dn[ret].mean():+.2%} win {np.mean(dn[ret] > 0):.0%} | flat n {len(flat):5d} {flat[ret].mean():+.2%}")
    print(f"  {'':34s} UP-DOWN train {a[0]:+.2%} [t {a[1]:+.1f}] test {b[0]:+.2%} [t {b[1]:+.1f}] all {al[0]:+.2%} [t {al[1]:+.1f}] | eras " + ' '.join(f"{n} {v:+.2%}" for n, v in er))
    if holdout: ok = al[0] == al[0] and al[0] > 0 and al[1] >= 1.65
    else: ok = a[0] > 0 and b[0] > 0 and b[1] >= 2 and sum(v > 0 for _, v in er if v == v) >= 3
    print(f"  {'':34s} -> {('confirms' if ok else 'no confirm') if holdout else ('PASS' if ok else 'fail')}"); return ok

if __name__ == '__main__':
    Y = yf.download(['SPY', 'QQQ'], start='2016-01-01', end='2026-12-11', auto_adjust=True, progress=False, group_by='ticker')
    MK = {}
    for k in ('SPY', 'QQQ'):
        x = Y[k].dropna(subset=['Close']); x.index = naive(x.index); pos, dpos = cta(x.Close, x.High, x.Low); MK[k] = dpos
        print(f"{k} CTA proxy: mean position {pos.loc['2018':].mean():+.2f}, dpos up {np.mean(dpos.loc['2018':] > 0):.0%} / down {np.mean(dpos.loc['2018':] < 0):.0%} / flat {np.mean(dpos.loc['2018':] == 0):.0%} of days")
    RAW = pd.read_pickle(SP + 'daily660.pkl'); HR = pd.read_pickle(SP + 'hold692_daily.pkl'); OWN = {}
    for src in (RAW, HR):
        for tk, q in src.items():
            if tk in OWN: continue
            q = q.dropna(subset=['close']); q.index = naive(q.index); q = q[~q.index.duplicated()].sort_index()
            if len(q) > 200: OWN[tk] = cta(q.close, q.high, q.low)[1]
    T = pd.read_pickle(SP + 'tables695.pkl'); res = {}
    L = T['daily']; L = L[(L.px >= 5) & L.tk.isin(SPX)].copy(); L['ret'] = L.net
    z = REF['intercept'] + sum(((L[f].astype(float).clip(-50, 50).fillna(REF['median'][f]) - REF['mean'][f]) / REF['sd'][f]) * REF['coef'][f] for f in REF['features']); L['score'] = 1 / (1 + np.exp(-z))
    for k in ('SPY', 'QQQ'): L[k] = at_close(MK[k], L.t)
    L['OWN'] = [at_close(OWN[t], [d])[0] if t in OWN else np.nan for t, d in zip(L.tk, L.t)]
    top = L[L.score >= REF['cut']].copy()
    print('\nA  MARKET CTA (dpos sign at the flip close)')
    res['A daily S&P / SPY'] = contrast(L, 'SPY', 'daily S&P px>=5, SPY (primary)')
    contrast(L, 'QQQ', 'daily S&P px>=5, QQQ')
    res['A top20 / SPY'] = contrast(top, 'SPY', 'high-prob top 20%, SPY (primary)')
    contrast(top, 'QQQ', 'high-prob top 20%, QQQ')
    M = pd.read_csv('/home/claude/wt_main/live_data/model_flips.csv', parse_dates=['entry']); M['y'] = M.entry.dt.year; M['mon'] = M.entry.dt.strftime('%Y-%m')
    M = M.drop_duplicates(['tk', 'entry', 'tf']); M['SPY'] = prior_close(MK['SPY'], M.entry); M['QQQ'] = prior_close(MK['QQQ'], M.entry)
    res['A options models / SPY'] = contrast(M, 'SPY', 'options-model flips 15m/1h, SPY'); contrast(M, 'QQQ', 'options-model flips 15m/1h, QQQ')
    F = pd.read_csv('/home/claude/wt_main/flip_history.csv', parse_dates=['d']).rename(columns={'d': 't'}); F['y'] = F.t.dt.year; F['mon'] = F.t.dt.strftime('%Y-%m')
    lo, hi = F.r.quantile([.01, .99]); F['ret'] = F.r.clip(lo, hi); F['SPY'] = at_close(MK['SPY'], F.t)
    res['A sub-$5 / SPY'] = contrast(F, 'SPY', 'sub-$5 daily alert (winsorized), SPY')
    Hh = T['daily_ho'].copy(); Hh['ret'] = Hh.net; Hh['SPY'] = at_close(MK['SPY'], Hh.t)
    res['A holdout / SPY'] = contrast(Hh, 'SPY', 'fresh-name holdout, SPY', holdout=True)
    print('\nB  OWN-NAME CTA (the stock\'s own 12-model proxy, dpos at the flip close)')
    res['B daily S&P / own'] = contrast(L, 'OWN', 'daily S&P px>=5, own name')
    res['B top20 / own'] = contrast(top, 'OWN', 'high-prob top 20%, own name')
    # ---------------- C book
    E = pd.read_pickle(SP + 'e682.pkl')[['tk', 't', 'exit']]; tb = top.merge(E, on=['tk', 't'], how='inner')
    names = sorted(set(tb.tk)); C = pd.concat({t: RAW[t].close for t in names}, axis=1); C.index = naive(C.index); C = C[C.index >= '2017-06-01'].ffill()
    vx = yf.download('^VIX', start='2016-06-01', end='2026-12-11', progress=False, auto_adjust=False)['Close']; vx = vx.iloc[:, 0] if isinstance(vx, pd.DataFrame) else vx; vx.index = naive(vx.index)
    vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C.index).ffill()
    tb['GATE_V'] = [bool(vrel.get(t, False)) for t in tb.t]; B3 = tb[tb.GATE_V].copy()
    C1 = B3[~(B3.SPY < 0)].copy(); C2 = B3.copy(); C2['score'] = C2.score + (C2.SPY > 0).astype(float)
    idx = C.index; halves = {'train': (idx >= '2019-01-01') & (idx < '2022-01-01'), 'test': ((idx >= '2018-01-01') & (idx < '2019-01-01')) | (idx >= '2022-01-01')}
    eras = {'2018': (idx >= '2018-01-01') & (idx < '2019-01-01'), '19-21': halves['train'], '22-23': (idx >= '2022-01-01') & (idx < '2024-01-01'), '24-26': idx >= '2024-01-01'}
    print(f"\nC  BOOK: B3 = top 20% + VIX gate ({len(B3)} flips); C1 skips SPY dpos < 0 ({len(C1)} flips); C2 takes UP flips first")
    for K in (6, 10):
        out = {}
        for lab, D in (('B3', B3), ('C1 skip DOWN', C1), ('C2 UP first', C2)):
            eq, tk_, used = book(D, C, K, 'score'); full = metrics(eq, idx >= '2018-01-01'); hv = {h: metrics(eq, m) for h, m in halves.items()}; ev = {k: metrics(eq, m) for k, m in eras.items()}; out[lab] = (full, hv, ev)
            print(f"  {K} slots {lab:13s} trades {len(tk_):4d} win {np.mean(tk_ > 0):.0%} | CAGR {full['CAGR']:+.1%} Sharpe {full['Sharpe']:.2f} maxDD {full['MDD']:.1%} Calmar {full['Calmar']:.2f} | "
                  + ' '.join(f"{h} {v['CAGR']:+.1%}/{v['Calmar']:.2f}" for h, v in hv.items()) + ' | eras ' + ' '.join(f"{k} {v['CAGR']:+.1%}" for k, v in ev.items()))
        for lab in ('C1 skip DOWN', 'C2 UP first'):
            g, b = out[lab], out['B3']
            ok = all(g[1][h]['Calmar'] >= b[1][h]['Calmar'] for h in halves) and g[1]['test']['CAGR'] >= 0.8 * b[1]['test']['CAGR'] and sum(g[2][e]['CAGR'] >= b[2][e]['CAGR'] for e in eras) >= 3
            res[f'C {lab} {K}'] = ok; print(f"    {lab} vs B3 at {K} slots: {'PASS' if ok else 'fail'}")
    print('\nVERDICT 703: ' + ', '.join(f"{k} {'PASS' if v else 'fail'}" for k, v in res.items()))
