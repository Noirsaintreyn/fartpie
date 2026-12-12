"""Report 718 (declared in IDEOLOGY.md 718): the 300-flip look-back learner on 15m / 1h / 4h vector flips, LONG and SHORT, 54 large caps.
Run from the repo root: python3 xs/report_718_intraday_learner.py   (env NAMES=AAPL,MSFT for a quick check)"""
import os, sys, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import UP, clean, bars15, daily_context
from report_713_dealer_learner import online
from vector_pine import run_state_machine

COST, BORROW, K = 0.0003, 0.005, 6
TF_LEN = {'15m': 15, '1h': 60, '4h': 240}; NEXT = {'15m': '1h', '1h': '4h', '4h': 'D'}
FLIPF = ['RISK', 'ATRP', 'RVOL', 'PUSH', 'STR', 'TOD', 'HTFS']
CTXF = ['VIXREL', 'VIXZ', 'SPYRV', 'SPYCTA', 'SPYDCTA', 'MKT', 'NFL']; PERF = ['DATRP', 'D5', 'RS5', 'N1', 'WBULL', 'WD', 'OWNCTA', 'CORR', 'BETA', 'SBULL', 'SREL']
FEATS = FLIPF + ['DSTATE'] + CTXF + PERF + ['HWIN', 'HN']
ERA = (('2018', (2018, 2018)), ('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))

def tf_bars(H, tf):
    if tf == '15m': B = H.copy()
    else: B = H.resample(tf, origin='start_day', offset='9h30min', label='left', closed='left').agg(dict(open='first', high='max', low='min', close='last', volume='sum')).dropna(subset=['close'])
    close_t = B.index.normalize() + pd.Timedelta(hours=16); B['end'] = np.minimum(B.index + pd.Timedelta(minutes=TF_LEN[tf]), close_t); return B

def prior_vals(s, days):
    k = s.index.searchsorted(days) - 1; v = s.values; return np.where(k >= 0, v[np.clip(k, 0, None)], np.nan)

def mstats(r):
    r = np.asarray(r); e = np.cumprod(1 + r); y = len(r) / 252; return (r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan), e[-1] ** (1 / y) - 1, (e / np.maximum.accumulate(e) - 1).min()

def day_cut(T, col, q=.8, days=90, minn=100):
    d = T.t.dt.normalize().values; order = np.argsort(d, kind='stable'); ds, vs = d[order], T[col].values[order]; out = np.full(len(T), np.nan); ud = np.unique(ds)
    for x in ud:
        a, b = np.searchsorted(ds, x - np.timedelta64(days, 'D')), np.searchsorted(ds, x); w = vs[a:b]; w = w[~np.isnan(w)]
        if len(w) >= minn: out[order[np.searchsorted(ds, x):np.searchsorted(ds, x, side='right')]] = np.quantile(w, q)
    return out

def book(D, key, bdays, rng=None):
    D = D.assign(_k=rng.random(len(D)) if rng is not None else -D[key]).sort_values(['t', '_k'], kind='stable'); op = []; pnl = {}; n = 0
    for e, x, r in zip(D.t.values, D.exit.values, D.net.values):
        op = [o for o in op if o > e]
        if len(op) >= K: continue
        op.append(x); n += 1; dd = pd.Timestamp(x).normalize(); pnl[dd] = pnl.get(dd, 0.0) + r / K
    return pd.Series(pnl).reindex(bdays).fillna(0.0), n

if __name__ == '__main__':
    files = {os.path.basename(f).split('_15m_')[0]: f for f in sorted(glob.glob(UP + 'lse_ohlcv_cache/*_15m_*.parquet'))}
    names = os.getenv('NAMES', '').split(',') if os.getenv('NAMES') else sorted(files)
    RAW = pd.read_pickle(SP + 'daily660.pkl'); ctx, per = daily_context(RAW, names); DREG = {}
    for tk in names:
        if tk in RAW: q = clean(RAW[tk]); DREG[tk] = pd.Series(np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]), index=q.index)
    rows = []
    for tk in names:
        H = bars15(files[tk]); BB = {tf: tf_bars(H, tf) for tf in TF_LEN}; RG = {}
        for tf, B in BB.items():
            reg, lv, atr, _ = run_state_machine(B[['open', 'high', 'low', 'close']].assign(datetime=B.index)); RG[tf] = (np.asarray(reg), np.asarray(lv, float), np.asarray(atr, float))
        for tf, B in BB.items():
            reg, lv, atr = RG[tf]; o, c, v, end = B.open.values, B.close.values, B.volume.values.astype(float), B.end.values; n = len(B)
            nt = NEXT[tf]
            for s in (1, -1):
                for i in np.where((reg == s) & (np.r_[0, reg[:-1]] != s))[0]:
                    if i < 30 or not atr[i] > 0: continue
                    j = i + 1
                    while j < n and reg[j] == s: j += 1
                    if j >= n: continue
                    e, x = pd.Timestamp(end[i]), pd.Timestamp(end[j]); stop = lv[i] - s * 0.35 * atr[i]; med = np.median(v[i - 20:i])
                    if nt == 'D': hs = DREG[tk].iloc[DREG[tk].index.searchsorted(e.normalize()) - 1] if tk in DREG else np.nan
                    else:
                        k = np.searchsorted(BB[nt].end.values, end[i], side='right') - 1; hs = RG[nt][0][k] if k >= 0 else np.nan
                    rows.append(dict(tk=tk, tf=tf, side=s, t=e, exit=x, net=s * (c[j] / c[i] - 1) - 2 * COST - (BORROW * (x - e).days / 365 if s < 0 else 0),
                                     RISK=s * (c[i] - stop) / atr[i], ATRP=atr[i] / c[i], RVOL=v[i] / med if med > 0 else np.nan, PUSH=s * (c[i] / c[i - 8] - 1) / (atr[i] / c[i]),
                                     STR=s * (c[i] - o[i]) / atr[i], TOD=(e.hour * 60 + e.minute) - 570, HTFS=float(hs == s) if pd.notna(hs) else np.nan))
        print(f'  {tk}: {sum(1 for r in rows if r["tk"] == tk)} flips', flush=True)
    A = pd.DataFrame(rows); A['y'] = (A.net > 0).astype(int); days = A.t.dt.normalize().values
    for k in CTXF: A[k] = prior_vals(ctx[k], days)
    for tk, g in A.groupby('tk'):
        dd = g.t.dt.normalize().values
        for k in PERF: A.loc[g.index, k] = prior_vals(per[tk][k], dd) if tk in per and per[tk][k] is not None else np.nan
        A.loc[g.index, 'DSTATE'] = (prior_vals(DREG[tk], dd) == g.side.values).astype(float) if tk in DREG else np.nan
    print(f"\n718: {len(A)} intraday flips, {A.tk.nunique()} names, {A.t.min():%Y-%m-%d} -> {A.t.max():%Y-%m-%d}", flush=True)
    out_lines = []
    for tf in [x for x in TF_LEN if x in os.getenv('TFS', '15m,1h,4h').split(',')]:
        for s in (1, -1):
            T = A[(A.tf == tf) & (A.side == s)].sort_values('t').reset_index(drop=True); lab = f"{tf} {'LONG' if s > 0 else 'SHORT'}"
            hw, hn = np.full(len(T), np.nan), np.zeros(len(T))
            for tk, g in T.groupby('tk'):
                ex = g.sort_values('exit'); xv, yv = ex.exit.values, ex.y.values
                for ix, e in zip(g.index, g.t.values): k = np.searchsorted(xv, e); m = yv[max(0, k - 10):k]; hw[ix] = m.mean() if len(m) else np.nan; hn[ix] = len(m)
            T['HWIN'], T['HN'] = hw, hn
            ev = T.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, np.zeros(len(T)); gw = gn = 0.0; p = 0
            for ix, (tk, e) in enumerate(zip(T.tk.values, T.t.values)):
                while p < len(ev) and ev[p][0] < e: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
                b = gw / gn if gn else 0.3; pr[ix] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20)
            T['PRATE'] = pr; X = T[FEATS].astype(float).replace([np.inf, -np.inf], np.nan).clip(-50, 50); T[FEATS] = X.fillna(X.median())
            fpd = T.groupby(T.t.dt.normalize()).size().median(); wspan = int(round(fpd * 50)); F = FEATS + ['PRATE']
            T['W300'] = online(T, 't', F, window=300); T['WSPAN'] = online(T, 't', F, window=wspan)
            for w in ('W300', 'WSPAN'): T[w + '_c'] = day_cut(T, w, days=365 if tf == '4h' else 90)        # 718 amendment: 4h too sparse for a 90-day cut
            S = T[T[['W300', 'WSPAN', 'W300_c', 'WSPAN_c']].notna().all(axis=1)].copy(); S['y_'] = S.t.dt.year
            if len(S) < 500: print(f'{lab}: too few scored flips ({len(S)})'); continue
            st = S.t.min().normalize()
            bdays = pd.bdate_range(st, S.exit.max().normalize()); print(f"\n{lab}: {len(T)} flips (~{fpd:.0f}/day, WSPAN = {wspan}); all-flip mean {T.net.mean():+.3%} median {T.net.median():+.3%} win {T.y.mean():.0%}; scored from {st:%Y-%m-%d}", flush=True)
            for w in ('W300', 'WSPAN'):
                top = S[w] >= S[w + '_c']
                print(f"  {w} candidates top 20% vs all (mean net, win): " + ' | '.join(f"{n} {S[top & S.y_.between(a, b)].net.mean():+.2%} ({S[top & S.y_.between(a, b)].y.mean():.0%}) vs {S[S.y_.between(a, b)].net.mean():+.2%}" for n, (a, b) in ERA))
            rall, nall = book(S, 'W300', bdays, np.random.default_rng(1)); ca = mstats(rall)
            print(f"  ALL flips, random order: trades {nall} | CAGR {ca[1]:+.1%} Sharpe {ca[0]:.2f} maxDD {ca[2]:.1%}")
            rnd = []
            for i in range(50):
                g = np.random.default_rng(200 + i); keep = g.random(len(S)) < .2; rnd.append(mstats(book(S[keep], 'W300', bdays, g)[0])[0])
            rnd = np.array(rnd); mon = bdays.to_period('M'); blocks = [np.where(mon == m)[0] for m in mon.unique()]
            for w in ('W300', 'WSPAN'):
                r, nt_ = book(S[S[w] >= S[w + '_c']], w, bdays); cs = mstats(r); eras = [mstats(r[(r.index.year >= a) & (r.index.year <= b)])[1] for _, (a, b) in ERA[1:]]
                g = np.random.default_rng(7); bs = []
                for _ in range(2000):
                    ix = np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))]); bs.append((mstats(r.values[ix])[0], mstats(rall.values[ix])[0]))
                bs = np.array(bs); pb, p0 = np.mean(bs[:, 0] > bs[:, 1]), np.mean(bs[:, 0] > 0)
                ok = cs[0] > np.quantile(rnd, .9) and pb >= .8 and sum(x > 0 for x in eras) >= 2 and (s > 0 or p0 >= .9)
                line = (f"  {w} book: trades {nt_} | CAGR {cs[1]:+.1%} Sharpe {cs[0]:.2f} maxDD {cs[2]:.1%} | eras 19-21 {eras[0]:+.1%} 22-23 {eras[1]:+.1%} 24-26 {eras[2]:+.1%} | random-20% Sharpe median {np.median(rnd):.2f} "
                        f"90th {np.quantile(rnd, .9):.2f} | P(beats ALL) {pb:.0%} P(Sharpe>0) {p0:.0%} -> {'PASS' if ok else 'fail'}")
                print(line, flush=True); out_lines.append(f"{lab} {line.strip()}")
    print('\nSUMMARY'); print('\n'.join(out_lines))
