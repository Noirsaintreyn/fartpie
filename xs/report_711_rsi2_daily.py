"""Report 711 (declared in IDEOLOGY.md 711): RSI(2) on daily bars - as context at the vector flip (A) and as dip strategies (B)."""
import sys, json, numpy as np, pandas as pd, statsmodels.api as sm, warnings, yfinance as yf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from vector_pine import run_state_machine
SPX = set(t.replace('.', '-') for t in json.load(open('sp500_tickers.json')))
ERAS = (('2018', lambda y: y == 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))
COST, SLOTS = 0.0004, 10

def naive(ix):
    ix = pd.to_datetime(ix); return ix.tz_localize(None) if getattr(ix, 'tz', None) is not None else ix

def clean(q):
    q = q.dropna(subset=['open', 'high', 'low', 'close']); q = q[(q.close > 0) & (q.high >= q.low)].copy(); q.index = naive(q.index); return q[~q.index.duplicated()].sort_index()

def rsi2(c):
    d = c.diff(); up = d.clip(lower=0).ewm(alpha=0.5, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))

def at(s, t):
    k = s.index.searchsorted(pd.Timestamp(t), side='right') - 1; return s.iat[k] if k >= 0 else np.nan

def contrast(D, lab, holdout=False, col='ret'):
    S = D[D.G.isin(['HOT', 'COOL'])].copy(); S['X'] = (S.G == 'HOT').astype(float)
    def fit(Z):
        if Z.X.sum() < 15 or (1 - Z.X).sum() < 15: return (np.nan, np.nan)
        m = sm.OLS(Z[col].values, sm.add_constant(Z.X.values)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(Z.mon)[0]}); return m.params[1], m.tvalues[1]
    tr = S.y.between(2019, 2021); a, b, al = fit(S[tr]), fit(S[~tr]), fit(S); er = [(n, fit(S[f(S.y)])[0]) for n, f in ERAS]
    print(f"\n{lab}: " + ' | '.join(f"{g} n {int((D.G == g).sum())} ({(D.G == g).mean():.0%}) mean {D[D.G == g][col].mean():+.2%} win {np.mean(D[D.G == g][col] > 0):.0%}" for g in ('HOT', 'WARM', 'COOL')))
    print(f"  HOT minus COOL: train {a[0]:+.2%} [t {a[1]:+.1f}] test {b[0]:+.2%} [t {b[1]:+.1f}] all {al[0]:+.2%} | eras " + ' '.join(f"{n} {v:+.2%}" for n, v in er))
    if holdout: ok = al[0] == al[0] and abs(al[1]) >= 1.65; print(f"  -> holdout {'confirms' if ok else 'no confirm'} (sign {np.sign(al[0]):+.0f})"); return ok
    ok = a[0] * b[0] > 0 and abs(b[1]) >= 2 and sum(np.sign(v) == np.sign(b[0]) for _, v in er if v == v) >= 3
    print(f"  -> {'PASS (HOT ' + ('better' if b[0] > 0 else 'worse') + ')' if ok else 'fail'}"); return ok

def tag(D, P):
    D['RSI2'] = [at(P[t], d) if t in P else np.nan for t, d in zip(D.tk, D.t)]
    D['G'] = np.where(D.RSI2 >= 90, 'HOT', np.where(D.RSI2 >= 70, 'WARM', np.where(D.RSI2.notna(), 'COOL', None))); return D

if __name__ == '__main__':
    RAW = pd.read_pickle(SP + 'daily660.pkl'); HR = pd.read_pickle(SP + 'hold692_daily.pkl'); T = pd.read_pickle(SP + 'tables695.pkl')
    P = {}
    for src in (RAW, HR):
        for tk, q in src.items():
            if tk not in P:
                q = clean(q)
                if len(q) > 30: P[tk] = rsi2(q.close)
    D = T['daily'].copy(); D['t'] = naive(D.t); D['ret'] = D.net; D = tag(D, P); res = {}
    print('711 A: RSI(2) at the daily vector bull flip close (HOT >= 90, WARM 70-90, COOL < 70)')
    res['A S&P'] = contrast(D[(D.px >= 5) & D.tk.isin(SPX)], 'A  daily S&P px>=5')
    res['A all'] = contrast(D, 'A  daily, all names')
    H = T['daily_ho'].copy(); H['t'] = naive(H.t); H['ret'] = H.net; H = tag(H, P); res['A holdout'] = contrast(H, 'A  fresh-name holdout', holdout=True)
    F = pd.read_csv('/home/claude/wt_main/flip_history.csv', parse_dates=['d']).rename(columns={'d': 't'}); F['y'] = F.t.dt.year; F['mon'] = F.t.dt.strftime('%Y-%m')
    lo, hi = F.r.quantile([.01, .99]); F['ret'] = F.r.clip(lo, hi); F = tag(F, P); print(f"\nsub-$5 coverage {F.RSI2.notna().mean():.0%}"); res['A sub-$5'] = contrast(F[F.RSI2.notna()], 'A  sub-$5 daily alert (winsorized)')
    # ---------------- B strategies
    names = sorted(t for t in SPX if t in RAW and t not in ('SPY',)); C, R2, SMA200, SMA5, VB = {}, {}, {}, {}, {}
    for tk in names:
        q = clean(RAW[tk])
        if len(q) < 260: continue
        c = q.close; C[tk] = c; R2[tk] = rsi2(c); SMA200[tk] = c.rolling(200).mean()
        VB[tk] = pd.Series(np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]) == 1, index=q.index)
    C = pd.DataFrame(C).sort_index(); C = C[C.index >= '2017-01-01']; R2 = pd.DataFrame(R2).reindex(C.index); S2 = pd.DataFrame(SMA200).reindex(C.index); VB = pd.DataFrame(VB).reindex(C.index).fillna(False)
    def run(kind):
        days = C.index; pos = {}; eq = [1.0]; cash_ret = []; trades = []; val = 1.0; rets = []
        Cv, Rv, Sv, Vv = C.values, R2.values, S2.values, VB.values.astype(bool); cols = list(C.columns)
        for k in range(1, len(days)):
            r_day = 0.0
            for j in list(pos):                                                          # mark to market
                if np.isfinite(Cv[k, j]) and np.isfinite(Cv[k - 1, j]): r_day += (Cv[k, j] / Cv[k - 1, j] - 1) / SLOTS
            exits = []
            for j, (e0, p0) in list(pos.items()):                                         # exits at today's close
                ex = False
                if kind == 'B1': ex = Rv[k, j] > 70
                elif kind == 'B2': ex = Rv[k, j] > 70 or not Vv[k, j]
                elif kind == 'B3': ex = not Vv[k, j]
                if ex or not np.isfinite(Cv[k, j]): exits.append(j); trades.append((days[e0], days[k], Cv[k, j] / p0 - 1 - 2 * COST if np.isfinite(Cv[k, j]) else 0.0))
            for j in exits: pos.pop(j); r_day -= COST / SLOTS
            free = SLOTS - len(pos)
            if free > 0:                                                                  # entries at today's close
                cond = np.isfinite(Rv[k]) & (Rv[k] < 10) & np.isfinite(Cv[k])
                if kind == 'B1': cond &= np.isfinite(Sv[k]) & (Cv[k] > Sv[k])
                else: cond &= Vv[k]
                cand = [j for j in np.where(cond)[0] if j not in pos]
                for j in sorted(cand, key=lambda j: Rv[k, j])[:free]: pos[j] = (k, Cv[k, j]); r_day -= COST / SLOTS
            rets.append(r_day)
        s = pd.Series(rets, index=days[1:]); return s, pd.DataFrame(trades, columns=['e', 'x', 'r'])
    spy = clean(RAW['SPY']).close.reindex(C.index).pct_change().fillna(0)
    def st(s):
        e = (1 + s).cumprod(); y = (s.index[-1] - s.index[0]).days / 365.25; return e.iloc[-1] ** (1 / y) - 1, (e / e.cummax() - 1).min(), s.mean() / s.std() * 252 ** .5
    print(f'\n711 B: RSI(2) dip strategies, {C.shape[1]} current S&P names (survivorship-biased), {SLOTS} slots, 4bp/side, 2017-2026')
    for kind, lab in (('B1', 'Connors: RSI2<10 & >200d SMA, sell RSI2>70'), ('B2', 'RSI2<10 in vector bull, sell RSI2>70 or bear flip'), ('B3', 'RSI2<10 in vector bull, sell on bear flip only')):
        s, tr = run(kind); c_, dd, sh = st(s['2018':])
        print(f"  {kind} {lab}: trades {len(tr)} win {np.mean(tr.r > 0):.0%} avg {tr.r.mean():+.2%} hold {(tr.x - tr.e).dt.days.median():.0f}d | CAGR {c_:+.1%} Sharpe {sh:.2f} maxDD {dd:.1%} | eras "
              + ' '.join(f"{n} {st(s[str(a):str(b)])[0]:+.1%}" for n, (a, b) in (('2018', (2018, 2018)), ('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))))
    c_, dd, sh = st(spy['2018':]); print(f"  SPY buy & hold: CAGR {c_:+.1%} Sharpe {sh:.2f} maxDD {dd:.1%} | eras " + ' '.join(f"{n} {st(spy[str(a):str(b)])[0]:+.1%}" for n, (a, b) in (('2018', (2018, 2018)), ('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))))
    print('\nVERDICT 711 A: ' + ', '.join(f"{k} {'PASS' if v else 'fail'}" if k != 'A holdout' else f"{k} {'confirms' if v else 'no confirm'}" for k, v in res.items()))
