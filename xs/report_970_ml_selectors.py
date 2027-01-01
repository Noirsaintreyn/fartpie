"""970 (declared in IDEOLOGY before results): ML selectors on the tree's trades.
Run from the repo root:  python xs/report_970_ml_selectors.py seq | lin | nn | report"""
import sys, os, glob, heapq, time, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
D9 = '/home/claude/data938/'; SEQF = D9 + 'seq970.npz'; OUT = D9 + 's970_{}.pkl'
LOGF = {'ATRP', 'RVd', 'RVw', 'RVm', 'FRNG', 'FVOL'}

def base():
    B = pd.read_pickle(D9 + 'b967.pkl'); PB = (B.rg_W == 1) & (B.rg_D == -1) & (B.rg_4h == 1) & (B.rg_1h == 1); RU = (B.dl_4h > .34) & (B.since_D > 3.38) & (B.since_D <= 4.48)
    S = B[PB | RU].copy().sort_values('t').reset_index(drop=True); S['tierA'] = ((S.rg_W == 1) & (S.rg_D == -1) & (S.rg_4h == 1) & (S.rg_1h == 1)).astype(float)
    S['y'] = (S.ret_X1 > 0).astype(int); S['rsd'] = S.stk_open / S.DATR - S.spy_ret / S.ATRP
    for c in ('trig_15m', 'trig_D'): S[c] = S[c].fillna(0)
    # PRATE: the stock's win rate over its EXITED tree trades, shrunk to the pooled rate (weight 20)
    pr = np.full(len(S), np.nan); pend = []; w, n = {}, {}; W = N = 0
    for i, r in enumerate(S.itertuples()):
        while pend and pend[0][0] < r.t:
            _, tk, yy = heapq.heappop(pend); w[tk] = w.get(tk, 0) + yy; n[tk] = n.get(tk, 0) + 1; W += yy; N += 1
        pool = W / N if N else .4; pr[i] = (w.get(r.tk, 0) + 20 * pool) / (n.get(r.tk, 0) + 20)
        if not r.open_X1: heapq.heappush(pend, (r.exit_X1, r.tk, int(r.y)))
    S['PRATE'] = pr
    return S
MTF = [f'{p}_{tf}' for tf in ('15m', '1h', '4h', 'D', 'W') for p in ('rg', 'dl', 'since')] + [f'ema{n}_{tf}' for tf in ('1h', '4h', 'D') for n in (100, 200)] + [f'tag_{tf}' for tf in ('1h', '4h', 'D', 'W')] + ['stop_atr', 'flipbar', 'atrp', 'tod', 'mom12']
CH = ['ATRP', 'RVd', 'RVw', 'RVm', 'D20', 'D50', 'D200', 'R5', 'R20', 'LPX', 'LDV', 'FRNG', 'FVOL', 'HOUR', 'DIST']
OV = ['vwap_sess', 'avwap_15m', 'avwap_1h', 'avwap_4h', 'avwap_D', 'ovh', 'rsd', 'trig_15m', 'trig_D', 'tierA', 'PRATE']
FEATS = MTF + [c for c in CH if c not in MTF] + OV
def xmat(S):
    X = S[FEATS].astype(float).copy()
    for f in LOGF: X[f] = np.log(X[f].clip(lower=1e-8))
    return X.replace([np.inf, -np.inf], np.nan)

def build_seq():
    import report_954_htf_rej_ltf as M, report_957_stock_5m as SM
    S = base(); out = np.zeros((len(S), 32, 15), np.float32); ok = np.zeros(len(S), bool)
    def smat(q):
        rg, lv, at, _ = M.vec(q); c, h, l, v = (q[k].values.astype(float) for k in ('close', 'high', 'low', 'volume')); pc = np.r_[np.nan, c[:-1]]
        tr = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1); ia = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().values; vm = pd.Series(v).rolling(20).median().shift(1).values
        return np.nan_to_num(np.clip(np.c_[(c - pc) / ia, (h - l) / ia, np.log((v + 1) / (np.nan_to_num(vm) + 1)), (c - lv) / at, rg], -20, 20)).astype(np.float32)
    for tk, g in S.groupby('tk'):
        f = glob.glob(f'{SM.LSE}{tk}_5m_2018-01-01_2026-09-*.parquet')[0]; L = SM.load(f); SM._cache.clear(); HT = M.htf_frames(L, ('1h', 'D'))
        S5, S1, SD = smat(L), smat(HT['1h']), smat(HT['D']); ix5 = L.index
        p1 = np.searchsorted(HT['1h'].index.values, ix5.values, side='right') - 2; pD = np.searchsorted(HT['D'].index.values, ix5.values, side='right') - 2
        for i, t in zip(g.index, g.t):
            j = ix5.get_loc(t); a, b_, d_ = j, p1[j], pD[j]
            if a >= 31 and b_ >= 31 and d_ >= 31: out[i] = np.concatenate([S5[a - 31:a + 1], S1[b_ - 31:b_ + 1], SD[d_ - 31:d_ + 1]], axis=1); ok[i] = True
        print(tk, len(g), flush=True)
    np.savez_compressed(SEQF, X=out, ok=ok, t=S.t.values.astype(np.int64), tk=S.tk.values.astype(str))

def windows(S, kind, freq):
    """yield (refit time, training index, scoring index); training = trades that EXITED before the refit time"""
    ex = S.exit_X1.values; op = S.open_X1.values; t = S.t.values
    starts = pd.date_range('2018-02-01', '2026-10-01', freq=freq)
    if freq == 'D': starts = pd.DatetimeIndex(sorted(set(S.t.dt.normalize())))
    for k, st in enumerate(starts):
        en = starts[k + 1] if k + 1 < len(starts) else st + pd.Timedelta('40D'); sc = np.where((t >= st.to_datetime64()) & (t < en.to_datetime64()))[0]
        if not len(sc): continue
        done = np.where((ex < st.to_datetime64()) & ~op)[0]
        if kind == '300': tr = done[np.argsort(ex[done])][-300:]
        else: tr = done[t[done] >= (st - pd.DateOffset(months=12)).to_datetime64()]
        if len(tr) < 300: continue
        yield st, tr, sc

def run_lin():
    from sklearn.linear_model import LogisticRegression
    import xgboost as xgb, lightgbm as lgb
    S = base(); X = xmat(S); y = S.y.values; res = {}
    def lin_fit(tr, sc):
        A = X.iloc[tr]; med = A.median(); lo, hi = A.quantile(.01), A.quantile(.99); Z = A.fillna(med).clip(lo, hi, axis=1).fillna(0); m_, s_ = Z.mean(), Z.std().replace(0, 1).fillna(1)
        lg = LogisticRegression(C=.1, max_iter=500).fit(((Z - m_) / s_).values, y[tr]); Q = X.iloc[sc].fillna(med).clip(lo, hi, axis=1).fillna(0)
        return lg.predict_proba(((Q - m_) / s_).values)[:, 1]
    def xgb_fit(tr, sc, small):
        m = xgb.XGBClassifier(n_estimators=120 if small else 200, max_depth=3, learning_rate=.05, subsample=.8, colsample_bytree=.8, min_child_weight=5, n_jobs=1, verbosity=0)
        return m.fit(X.iloc[tr].values, y[tr]).predict_proba(X.iloc[sc].values)[:, 1]
    def lgb_fit(tr, sc, small):
        m = lgb.LGBMClassifier(n_estimators=120 if small else 200, num_leaves=7, learning_rate=.05, subsample=.8, subsample_freq=1, colsample_bytree=.8, min_child_samples=10 if small else 40, n_jobs=1, verbose=-1)
        return m.fit(X.iloc[tr].values, y[tr]).predict_proba(X.iloc[sc].values)[:, 1]
    for name, kind, freq, fn in (('M1 LOG-300', '300', 'D', lambda tr, sc: lin_fit(tr, sc)), ('M2 XGB-300', '300', 'W-MON', lambda tr, sc: xgb_fit(tr, sc, True)),
                                 ('M3 LGB-300', '300', 'W-MON', lambda tr, sc: lgb_fit(tr, sc, True)), ('M4 XGB-12M', '12m', 'W-MON', lambda tr, sc: xgb_fit(tr, sc, False)),
                                 ('M5 LGB-12M', '12m', 'W-MON', lambda tr, sc: lgb_fit(tr, sc, False))):
        t0 = time.time(); sc_all = np.full(len(S), np.nan)
        for st, tr, sc in windows(S, kind, freq): sc_all[sc] = fn(tr, sc)
        res[name] = sc_all; print(name, f"{np.isfinite(sc_all).mean():.0%} scored, {time.time() - t0:.0f}s", flush=True)
    pd.to_pickle(res, OUT.format('lin'))

def run_nn():
    import torch, torch.nn as nn, lightgbm as lgb, xgboost as xgb
    torch.set_num_threads(1); S = base(); Z = np.load(SEQF); Xs, ok = Z['X'], Z['ok']; X = xmat(S); y = S.y.values.astype(np.float32); res = {k: np.full(len(S), np.nan) for k in ('M6 BiLSTM-12M', 'M7 LSTM->LGB', 'M8 LSTM->XGB')}
    class Net(nn.Module):
        def __init__(s, ns):
            super().__init__(); s.rnn = nn.LSTM(15, 24, batch_first=True, bidirectional=True); s.st = nn.Sequential(nn.Linear(ns, 32), nn.ReLU(), nn.Dropout(.2)); s.out = nn.Sequential(nn.Linear(48 + 32, 32), nn.ReLU(), nn.Dropout(.2), nn.Linear(32, 1))
        def forward(s, q, z):
            h, _ = s.rnn(q); return s.out(torch.cat([h[:, -1], s.st(z)], 1)).squeeze(1)
    def prep(tr, idx):
        A = X.iloc[tr]; med = A.median(); lo, hi = A.quantile(.01), A.quantile(.99); Zc = A.fillna(med).clip(lo, hi, axis=1).fillna(0); m_ = Zc.mean(); s_ = Zc.std().replace(0, 1).fillna(1)
        f = lambda ii: torch.tensor(((X.iloc[ii].fillna(med).clip(lo, hi, axis=1).fillna(0) - m_) / s_).values, dtype=torch.float32)
        qs = Xs[tr].reshape(-1, 15); qm, qsd = qs.mean(0), qs.std(0) + 1e-6; g = lambda ii: torch.tensor((Xs[ii] - qm) / qsd, dtype=torch.float32)
        return f, g
    def fit_pred(tr, pred_sets, seed=0):
        torch.manual_seed(seed); np.random.seed(seed); f, g = prep(tr, None); ntr = int(len(tr) * .85); a, v = tr[:ntr], tr[ntr:]
        net = Net(len(FEATS)); opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4); lossf = nn.BCEWithLogitsLoss(); best, bstate, bad = np.inf, None, 0
        qa, za, ya = g(a), f(a), torch.tensor(y[a]); qv, zv, yv = g(v), f(v), torch.tensor(y[v])
        for ep in range(25):
            net.train(); perm = torch.randperm(len(a))
            for k in range(0, len(a), 256):
                b = perm[k:k + 256]; opt.zero_grad(); l = lossf(net(qa[b], za[b]), ya[b]); l.backward(); opt.step()
            net.eval()
            with torch.no_grad(): lv = lossf(net(qv, zv), yv).item()
            if bstate is None or lv < best - 1e-4: best, bstate, bad = lv, {k_: w.clone() for k_, w in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 4: break
        net.load_state_dict(bstate); net.eval(); outs = []
        with torch.no_grad():
            for ps in pred_sets: outs.append(torch.sigmoid(net(g(ps), f(ps))).numpy())
        return outs
    t0 = time.time()
    for st, tr, sc in windows(S, '12m', 'MS'):
        tr = tr[ok[tr]]; sc = sc[ok[sc]]
        if len(tr) < 300 or not len(sc): continue
        full_sc, = fit_pred(tr, [sc]); res['M6 BiLSTM-12M'][sc] = full_sc
        h = len(tr) // 2; o2, = fit_pred(tr[:h], [tr[h:]], 1); o1, = fit_pred(tr[h:], [tr[:h]], 2); oof = np.r_[o1, o2]      # out-of-fold probability inside the window
        Xtr = np.c_[X.iloc[tr].values, oof]; Xsc = np.c_[X.iloc[sc].values, full_sc]
        res['M7 LSTM->LGB'][sc] = lgb.LGBMClassifier(n_estimators=200, num_leaves=7, learning_rate=.05, subsample=.8, subsample_freq=1, colsample_bytree=.8, min_child_samples=40, n_jobs=1, verbose=-1).fit(Xtr, y[tr]).predict_proba(Xsc)[:, 1]
        res['M8 LSTM->XGB'][sc] = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=.05, subsample=.8, colsample_bytree=.8, min_child_weight=5, n_jobs=1, verbosity=0).fit(Xtr, y[tr]).predict_proba(Xsc)[:, 1]
        print(f"{st:%Y-%m} train {len(tr)} score {len(sc)} {time.time() - t0:.0f}s", flush=True)
    pd.to_pickle(res, OUT.format('nn'))

def report():
    S = base(); R = {}
    for k in ('lin', 'nn'):
        if os.path.exists(OUT.format(k)): R.update(pd.read_pickle(OUT.format(k)))
    S['yr'] = S.t.dt.year; S['per'] = np.where(S.yr <= 2021, '2018-21', '2022+'); S['era'] = pd.cut(S.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26']); S['wk'] = S.t.dt.to_period('W')
    S7 = pd.read_pickle(D9 + 's967.pkl')[['tk', 't', 'WEAK', 'V_ATRP_hi']]; S = S.merge(S7, on=['tk', 't'], how='left')
    def m(g): return ((g.ret_X1 > 0).mean(), g.peak_X1.median(), g.ret_X1.mean(), len(g))
    def fmt(g): w, p, r, n = m(g); return f"n {n:5d} win {w:4.0%} peak {p:+6.2%} ret {r:+6.2%} worst5% {g.ret_X1.quantile(.05):+6.1%}"
    print(f"970 ML SELECTORS on the tree's trades ({len(S):,}, exit X1). Pick = score >= 80th pct of the model's own scores over the prior 365 days.")
    print(f"  tree base: 2018-21 {fmt(S[S.per == '2018-21'])} | 2022+ {fmt(S[S.per == '2022+'])}")
    for nm, msk in (('not WEAK', S.WEAK == 0), ('not WEAK + high ATR%', (S.WEAK == 0) & (S.V_ATRP_hi == 1))):
        print(f"  simple filter {nm:22s}: 2018-21 {fmt(S[msk & (S.per == '2018-21')])} | 2022+ {fmt(S[msk & (S.per == '2022+')])}")
    for name, sc in R.items():
        S['sc'] = sc; S['pick'] = np.nan; s2 = S[S.sc.notna()].sort_values('t'); tt = s2.t.values; vv = s2.sc.values; pk = np.full(len(s2), np.nan); lo = 0
        days = s2.t.dt.normalize().values
        for i in range(len(s2)):
            while tt[lo] < tt[i] - np.timedelta64(365, 'D'): lo += 1
            prior = vv[lo:i][days[lo:i] < days[i]]
            if len(prior) >= 200: pk[i] = float(vv[i] >= np.quantile(prior, .8))
        S.loc[s2.index, 'pick'] = pk; K = S[S.pick.notna()]
        ok = True; lines = []
        for p in ('2018-21', '2022+'):
            a, b = K[(K.per == p) & (K.pick == 1)], K[(K.per == p) & (K.pick == 0)]
            if len(a) == 0: ok = False; continue
            ok &= all(u > v for u, v in zip(m(a)[:3], m(b)[:3])); lines.append(f"{p}: picks {fmt(a)} | rest {fmt(b)}")
        ne, es = 0, []
        for e, g in K.groupby('era', observed=True):
            a, b = g[g.pick == 1], g[g.pick == 0]
            if len(a) < 30: es.append(f"{e} n<30"); continue
            q = all(u > v for u, v in zip(m(a)[:3], m(b)[:3])); ne += q; es.append(f"{e} {m(a)[0]:.0%}/{m(a)[2]:+.1%} vs {m(b)[0]:.0%}/{m(b)[2]:+.1%}{'*' if q else ''}")
        f1 = K[K.pick == 1].sort_values('t').groupby(['tk', 'wk']).head(1); f0 = K[K.pick == 0].sort_values('t').groupby(['tk', 'wk']).head(1)
        print(f"\n  {name}: scored {S.sc.notna().mean():.0%}, judged {len(K):,}, pick rate {K.pick.mean():.0%} -> {'PASS' if ok and ne >= 4 else 'fail'} (eras {ne}/5)\n     " + '\n     '.join(lines)
              + "\n     eras (win/ret picks vs rest): " + ' ; '.join(es)
              + f"\n     first entry per stock-week, 2022+: picks {fmt(f1[f1.per == '2022+'])} | rest {fmt(f0[f0.per == '2022+'])}"
              + f"\n     picks by tier, 2022+: A {fmt(K[(K.pick == 1) & (K.tierA == 1) & (K.per == '2022+')])} | B {fmt(K[(K.pick == 1) & (K.tierA == 0) & (K.per == '2022+')])}")
        S[f'pick_{name.split()[0]}'] = S.pick
    S.drop(columns=['stair']).to_pickle(OUT.format('report'))

if __name__ == '__main__':
    {'seq': build_seq, 'lin': run_lin, 'nn': run_nn, 'report': report}[sys.argv[1]]()
