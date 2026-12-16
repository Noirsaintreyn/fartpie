"""Report 747 (IDEOLOGY 747): small-cap 300-flip online learner on Rey's inputs (HAR, ATRP, flip volume, candle length / type, 8-K catalysts, name memory).
Sets: BOT (sub-$5 bot flips) and BROAD (all daily bull flips $1-5 with >= $1M daily $vol on the daily660 names)."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from report_689_reversal_regime import SP
from report_707_learner_largecap import clean
from report_713_dealer_learner import naive
from report_713b_greeks_only import trailing_cut
from vector_pine import run_state_machine

SLOTS = 8; COST = 0.005
K8 = ['K_ANY', 'K_202', 'K_101', 'K_302', 'K_PR', 'K_502', 'K_COV']
BASEF = ['HRV1', 'HRV5', 'HRV22', 'ATRP', 'RVOL', 'LDV', 'RNG', 'BODY', 'CLV', 'UWICK', 'LWICK', 'GAP', 'PRATE', 'HWIN']

def daily_feats(q):
    o, h, l, c, v = q.open, q.high, q.low, q.close, q.volume; pc = c.shift()
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1); atr = tr.rolling(14).mean(); rng = (h - l).replace(0, np.nan)
    pk = np.log(h / l) ** 2 / (4 * np.log(2)); dv = c * v
    return pd.DataFrame({'HRV1': np.log(np.sqrt(pk * 252) + 1e-4), 'HRV5': np.log(np.sqrt(pk.rolling(5).mean() * 252) + 1e-4), 'HRV22': np.log(np.sqrt(pk.rolling(22).mean() * 252) + 1e-4),
                         'ATRP': atr / c, 'RVOL': v / v.shift().rolling(20).mean(), 'LDV': np.log1p(dv), 'DV20': dv.shift().rolling(20).mean(), 'RNG': (h - l) / atr, 'BODY': (c - o) / rng,
                         'CLV': (c - l) / rng, 'UWICK': (h - np.maximum(o, c)) / rng, 'LWICK': (np.minimum(o, c) - l) / rng, 'GAP': (o - pc) / atr})

def build():
    RAW = pd.read_pickle(SP + 'daily660.pkl'); K = pd.read_pickle(SP + 'all8k693.pkl')
    K['ts'] = pd.to_datetime(K.acc, utc=True, errors='coerce').dt.tz_convert('America/New_York').dt.tz_localize(None); K['tk'] = K.tk.str.replace('-', '').str.replace('.', '')
    KG = {tk: g.dropna(subset=['ts']).sort_values('ts') for tk, g in K.groupby('tk')}
    F = pd.read_csv('/home/claude/wt_main/flip_history.csv', parse_dates=['d']); botset = {(t, d) for t, d in zip(F.tk, F.d)}; botr = {(t, d): r for t, d, r in zip(F.tk, F.d, F.r)}
    rows = []
    for tk, q0 in RAW.items():
        try:
            q = clean(q0).dropna(subset=['open', 'high', 'low', 'close']); q.index = naive(pd.DatetimeIndex(q.index)); q = q[~q.index.duplicated()].sort_index()
            if len(q) < 300: continue
            reg = np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]); X = daily_feats(q); di = q.index; c = q.close.values
        except Exception: continue
        fl = np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1
        for i in fl:
            d = di[i]; bot = (tk, d) in botset; broad = 1 <= c[i] < 5 and X.DV20.iloc[i] >= 1e6
            if not (bot or broad): continue
            nb = np.where(reg[i + 1:] != 1)[0]
            if not len(nb): continue
            j = i + 1 + nb[0]; row = dict(tk=tk, d=d, exit=di[j], net=c[j] / c[i] - 1 - 2 * COST, bot=bot, broad=broad, r_bot=botr.get((tk, d), np.nan))
            row.update(X.iloc[i][[f for f in BASEF if f not in ('PRATE', 'HWIN')]].to_dict())
            g = KG.get(tk.replace('-', '').replace('.', '')); end = d + pd.Timedelta(hours=16); st = end - pd.Timedelta(hours=72)
            row['K_COV'] = float(g is not None)
            if g is not None:
                w = g[(g.ts > st) & (g.ts <= end)]; its = ','.join(w['items'].fillna('').astype(str))
                row.update(K_ANY=float(len(w) > 0), K_202=float('2.02' in its), K_101=float('1.01' in its), K_302=float('3.02' in its), K_PR=float('7.01' in its or '8.01' in its), K_502=float('5.02' in its))
            else: row.update(K_ANY=0.0, K_202=0.0, K_101=0.0, K_302=0.0, K_PR=0.0, K_502=0.0)
            rows.append(row)
    A = pd.DataFrame(rows); A.to_pickle(SP + 's747.pkl'); return A

def memory(T):
    T = T.sort_values('d').reset_index(drop=True); T['y'] = (T.net > 0).astype(int)
    ev = T.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, np.zeros(len(T)); gw = gn = 0.0; p = 0
    for ix, (tk, e) in enumerate(zip(T.tk.values, T.d.values)):
        while p < len(ev) and ev[p][0] < e: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        b = gw / gn if gn else 0.3; pr[ix] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20)
    T['PRATE'] = pr; hw = np.full(len(T), np.nan)
    for tk, g in T.groupby('tk'):
        ex = g.sort_values('exit'); xv, yv = ex.exit.values, ex.y.values
        for ix, e in zip(g.index, g.d.values): k = np.searchsorted(xv, e); mm = yv[max(0, k - 10):k]; hw[ix] = mm.mean() if len(mm) else np.nan
    T['HWIN'] = hw; AL = BASEF + K8; X = T[AL].astype(float).replace([np.inf, -np.inf], np.nan).clip(-50, 50); T[AL] = X.fillna(X.median()).fillna(0)
    return T

def learn(T, kind, target, feats, window):
    sc = pd.Series(np.nan, index=T.index); ex = T.sort_values('exit'); xv = ex.exit.values
    for d in np.sort(T.d.unique()):
        Wn = ex.iloc[:np.searchsorted(xv, d)].tail(window); today = T.index[T.d == d]
        if len(Wn) < window: continue
        y = (Wn.net >= Wn.net.quantile(.9)).astype(int) if target == 'run' else Wn.y
        if y.nunique() < 2: continue
        if kind == 'gbm': m = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=.05, subsample=.8, random_state=0).fit(Wn[feats].values, y.values); sc[today] = m.predict_proba(T.loc[today, feats].values)[:, 1]
        else:
            mu, sd = Wn[feats].mean(), Wn[feats].std().replace(0, 1).fillna(1); m = LogisticRegression(C=0.1, max_iter=500).fit((Wn[feats] - mu) / sd, y); sc[today] = m.predict_proba((T.loc[today, feats] - mu) / sd)[:, 1]
    return sc

def book(T, D, key):
    D = D.sort_values(['d', key], ascending=[True, False]); op = []; pnl = []
    for d, x, r in zip(D.d, D.exit, D.rw):
        op = [o for o in op if o > d]
        if len(op) >= SLOTS: continue
        op.append(x); pnl.append((x, np.log1p(r / SLOTS)))
    s = pd.Series([v for _, v in pnl], index=pd.DatetimeIndex([t for t, _ in pnl])).groupby(level=0).sum().sort_index()
    days = pd.bdate_range(T.d.min(), T.exit.max()); return np.expm1(s.reindex(days, fill_value=0.0)), len(pnl)

def st(r):
    r = np.asarray(r); e = np.cumprod(1 + r); y = len(r) / 252; return r.mean() / r.std() * np.sqrt(252), e[-1] ** (1 / y) - 1, (e / np.maximum.accumulate(e) - 1).min()

def ecg(r, a, b):
    x = r[(r.index.year >= a) & (r.index.year <= b)]; return st(x)[1] if len(x) > 40 else np.nan

def bootp(a, b, n=2000):
    mon = a.index.to_period('M'); bl = [np.where(mon == m)[0] for m in mon.unique()]; g = np.random.default_rng(7)
    return np.mean([st(a.values[ix])[0] > st(b.values[ix])[0] for ix in (np.concatenate([bl[k] for k in g.integers(0, len(bl), len(bl))]) for _ in range(n))])

if __name__ == '__main__':
    import os
    A = pd.read_pickle(SP + 's747.pkl') if os.path.exists(SP + 's747.pkl') else build()
    print(f"747: {len(A)} flips built (BOT {A.bot.sum()}, BROAD {A.broad.sum()})", flush=True)
    V = {'GBM_RUN': ('gbm', 'run', BASEF + K8), 'LOG_RUN': ('log', 'run', BASEF + K8), 'GBM_WIN': ('gbm', 'win', BASEF + K8), 'GBM_RUN_NO8K': ('gbm', 'run', BASEF)}
    for setname in ('BOT', 'BROAD'):
        T = memory(A[A.bot] if setname == 'BOT' else A[A.broad])
        T['rw0'] = T.r_bot if setname == 'BOT' else T.net
        if setname == 'BOT': T['rw0'] = T.rw0.fillna(T.net)
        lo, hi = T.rw0.quantile([.01, .99]); T['rw'] = T.rw0.clip(lo, hi)
        ERAS = (('22-23', (2022, 2023)), ('24-26', (2024, 2026))) if setname == 'BOT' else (('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))
        print(f"\n747 {setname}: {len(T)} flips, {T.tk.nunique()} names, {T.d.min():%Y-%m} -> {T.d.max():%Y-%m}; win {T.y.mean():.0%}, mean net {T.net.mean():+.1%}, median {T.net.median():+.1%}; 8-K coverage {T.K_COV.mean():.0%}, 8-K in 3 days {T.K_ANY.mean():.1%} (3.02 dilution {T.K_302.mean():.1%})")
        for k in ('K_ANY', 'K_202', 'K_302', 'K_PR'):
            a, b = T[T[k] == 1], T[(T[k] == 0) & (T.K_COV == 1)]
            print(f"  {k}: n {len(a)} mean net {a.net.mean():+.1%} vs {b.net.mean():+.1%} (covered, no such 8-K); runners {(a.net >= T.net.quantile(.9)).mean():.0%} vs {(b.net >= T.net.quantile(.9)).mean():.0%}")
        jobs = [(nm, w) for nm in V for w in (200, 300, 500)]
        res = Parallel(n_jobs=2)(delayed(learn)(T, *V[nm], w) for nm, w in jobs)
        for (nm, w), sc in zip(jobs, res): T[f'{nm}_{w}'] = sc; T[f'{nm}_{w}_c'] = trailing_cut(T.d.values, sc.values, 365, .5)
        main = [f'{nm}_300' for nm in V]; S = T[T[main + [m + '_c' for m in main]].notna().all(axis=1)].copy()
        rb, nb = book(S, S.assign(z=0.0), 'z'); cb = st(rb); R = {'BASE': rb}
        print(f"  books from {S.d.min():%Y-%m-%d} ({len(S)} flips): BASE trades {nb} | CAGR {cb[1]:+.1%} Sharpe {cb[0]:.2f} maxDD {cb[2]:.1%} | " + ' '.join(f"{e} {ecg(rb, a, b):+.1%}" for e, (a, b) in ERAS))
        for nm in V:
            v = f'{nm}_300'; top = S[S[v] >= S[v + '_c']]; r, n = book(S, top, v); c = st(r); R[nm] = r
            ne = sum(ecg(r, a, b) >= ecg(rb, a, b) for _, (a, b) in ERAS); pb = bootp(r, rb)
            rob = 0
            for w in (200, 500):
                Sw = T[T[f'{nm}_{w}'].notna() & T[f'{nm}_{w}_c'].notna()]
                if len(Sw) < 100: continue
                rw_, _ = book(Sw, Sw[Sw[f'{nm}_{w}'] >= Sw[f'{nm}_{w}_c']], f'{nm}_{w}'); rbw, _ = book(Sw, Sw.assign(z=0.0), 'z'); rob += st(rw_)[0] > st(rbw)[0]
            need = len(ERAS) if setname == 'BOT' else 2
            ok = c[0] > cb[0] and c[2] >= cb[2] and ne >= need and pb >= .8 and rob >= 1
            print(f"  {nm:13s} kept {len(top)} (mean net {top.net.mean():+.1%} vs dropped {S.drop(top.index).net.mean():+.1%}) trades {n} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | "
                  + ' '.join(f"{e} {ecg(r, a, b):+.1%}" for e, (a, b) in ERAS) + f" | eras {ne}/{len(ERAS)}, P {pb:.0%}, other windows beat BASE {rob}/2 -> {'PASS' if ok else 'fail'}", flush=True)
        print(f"  catalysts: GBM_RUN vs GBM_RUN_NO8K Sharpe {st(R['GBM_RUN'])[0]:.2f} vs {st(R['GBM_RUN_NO8K'])[0]:.2f}, P(with 8-K better) {bootp(R['GBM_RUN'], R['GBM_RUN_NO8K']):.0%}")
        m = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=.05, subsample=.8, random_state=0).fit(S[BASEF + K8].values, (S.net >= S.net.quantile(.9)).astype(int))
        print('  what the runner tree leans on (fit on all scored flips, descriptive): ' + ', '.join(f"{k} {v:.0%}" for k, v in pd.Series(m.feature_importances_, index=BASEF + K8).sort_values(ascending=False).head(8).items()))
