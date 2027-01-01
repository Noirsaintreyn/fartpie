"""971 (declared in IDEOLOGY before results): validation audit of the tree-era results + one declared BiLSTM trial.
Run from the repo root:  python xs/report_971_audit.py regime | bilstm | lgbreg | report"""
import sys, os, glob, json, time, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_970_ml_selectors as R70
D9 = '/home/claude/data938/'; REG = D9 + 'spy_regime971.pkl'; OUT = D9 + 's971_{}.pkl'

def build_regime():
    import report_954_htf_rej_ltf as M, report_957_stock_5m as SM
    a = SM.load(glob.glob(SM.LSE + 'SPY_15m_*.parquet')[0]); Dd = a.groupby(a.index.normalize()).agg(M.AGG)
    r = json.load(open('/home/claude/data968/raw/SPY_1d.json'))['chart']['result'][0]; q = r['indicators']['quote'][0]
    y = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()).dropna()
    Dd = pd.concat([Dd, y[y.index > Dd.index[-1]]]).sort_index(); lr2 = np.log(Dd.close / Dd.close.shift()) ** 2; rv = lr2.rolling(22).mean()
    rg, _, _, _ = M.vec(Dd); out = pd.DataFrame({'rv22': rv, 'spy_rg': rg}, index=Dd.index)
    tr = out[(out.index >= '2019-01-01') & (out.index <= '2021-12-31')].rv22; c1, c2 = tr.quantile(1 / 3), tr.quantile(2 / 3)
    out['vol_t'] = np.where(out.rv22 <= c1, 0, np.where(out.rv22 <= c2, 1, 2)); out.loc[out.rv22.isna(), 'vol_t'] = np.nan
    out.to_pickle(REG); print(out.tail(3), c1, c2)

def attach_regime(S):
    G = pd.read_pickle(REG); d = S.t.dt.normalize(); pos = np.searchsorted(G.index.values, d.values, side='left') - 1           # prior close
    ok = pos >= 0; S['vol_t'] = np.where(ok, G.vol_t.values[np.clip(pos, 0, None)], np.nan); S['spy_rg'] = np.where(ok, G.spy_rg.values[np.clip(pos, 0, None)], np.nan); return S

def windows_emb(S, freq, emb_days=10):
    """as 970 '12m' windows, but training trades must have EXITED >= emb_days sessions before the refit"""
    ex = S.exit_X1.values; op = S.open_X1.values; t = S.t.values; days = np.array(sorted(set(S.t.dt.normalize())), dtype='datetime64[ns]')
    starts = pd.date_range('2018-02-01', '2026-10-01', freq=freq)
    for k, st in enumerate(starts):
        en = starts[k + 1] if k + 1 < len(starts) else st + pd.Timedelta('40D'); sc = np.where((t >= st.to_datetime64()) & (t < en.to_datetime64()))[0]
        if not len(sc): continue
        i0 = np.searchsorted(days, st.to_datetime64()); cut = days[max(i0 - emb_days, 0)]
        done = np.where((ex < cut) & ~op)[0]; tr = done[t[done] >= (st - pd.DateOffset(months=12)).to_datetime64()]
        if len(tr) < 300: continue
        yield st, tr, sc

def run_bilstm():
    import torch, torch.nn as nn
    torch.set_num_threads(1); S = R70.base(); Z = np.load(R70.SEQF); Xs, ok = Z['X'], Z['ok']; X = R70.xmat(S); y = S.y.values.astype(np.float32); out = np.full(len(S), np.nan); FE = R70.FEATS
    class Net(nn.Module):
        def __init__(s, ns):
            super().__init__(); s.rnn = nn.LSTM(15, 24, batch_first=True, bidirectional=True); s.st = nn.Sequential(nn.Linear(ns, 32), nn.ReLU(), nn.Dropout(.2)); s.out = nn.Sequential(nn.Linear(48 + 32, 32), nn.ReLU(), nn.Dropout(.2), nn.Linear(32, 1))
        def forward(s, q, z):
            h, _ = s.rnn(q); return s.out(torch.cat([h[:, -1], s.st(z)], 1)).squeeze(1)
    t0 = time.time()
    for st, tr, sc in windows_emb(S, 'MS'):
        torch.manual_seed(0); A = X.iloc[tr]; med = A.median(); lo, hi = A.quantile(.01), A.quantile(.99); Zc = A.fillna(med).clip(lo, hi, axis=1).fillna(0); m_ = Zc.mean(); s_ = Zc.std().replace(0, 1).fillna(1)
        f = lambda ii: torch.tensor(((X.iloc[ii].fillna(med).clip(lo, hi, axis=1).fillna(0) - m_) / s_).values, dtype=torch.float32)
        qs = Xs[tr].reshape(-1, 15); qm, qsd = qs.mean(0), qs.std(0) + 1e-6; g = lambda ii: torch.tensor((Xs[ii] - qm) / qsd, dtype=torch.float32)
        ntr = int(len(tr) * .85); a, v = tr[:ntr], tr[ntr:]; net = Net(len(FE)); opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4); lossf = nn.BCEWithLogitsLoss()
        qa, za, ya, qv, zv, yv = g(a), f(a), torch.tensor(y[a]), g(v), f(v), torch.tensor(y[v]); best, bstate, bad = np.inf, None, 0
        for ep in range(25):
            net.train(); perm = torch.randperm(len(a))
            for k in range(0, len(a), 256):
                b = perm[k:k + 256]; opt.zero_grad(); lossf(net(qa[b], za[b]), ya[b]).backward(); opt.step()
            net.eval()
            with torch.no_grad(): lv = lossf(net(qv, zv), yv).item()
            if bstate is None or lv < best - 1e-4: best, bstate, bad = lv, {k_: w.clone() for k_, w in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 4: break
        net.load_state_dict(bstate); net.eval()
        with torch.no_grad(): out[sc] = torch.sigmoid(net(g(sc), f(sc))).numpy()
        print(f"{st:%Y-%m} train {len(tr)} {time.time() - t0:.0f}s", flush=True)
    pd.to_pickle(out, OUT.format('bilstm'))

def run_lgbreg():
    import lightgbm as lgb
    S = attach_regime(R70.base()); X = R70.xmat(S); X['vol_t'] = S.vol_t; y = S.y.values; out = np.full(len(S), np.nan); vt = S.vol_t.values
    mk = lambda: lgb.LGBMClassifier(n_estimators=200, num_leaves=7, learning_rate=.05, subsample=.8, subsample_freq=1, colsample_bytree=.8, min_child_samples=40, n_jobs=1, verbose=-1)
    for st, tr, sc in R70.windows(S, '12m', 'W-MON'):
        pooled = None
        for k in (0, 1, 2):
            trk, sck = tr[vt[tr] == k], sc[vt[sc] == k]
            if not len(sck): continue
            if len(trk) >= 150: out[sck] = mk().fit(X.iloc[trk].values, y[trk]).predict_proba(X.iloc[sck].values)[:, 1]
            else:
                pooled = pooled or mk().fit(X.iloc[tr].values, y[tr]); out[sck] = pooled.predict_proba(X.iloc[sck].values)[:, 1]
        rest = sc[np.isnan(vt[sc])]
        if len(rest): pooled = pooled or mk().fit(X.iloc[tr].values, y[tr]); out[rest] = pooled.predict_proba(X.iloc[rest].values)[:, 1]
    pd.to_pickle(out, OUT.format('lgbreg')); print('lgbreg done', np.isfinite(out).mean())

def picks(S, sc):
    """970 pick rule: score >= 80th pct of the model's own scores over the prior 365 days (>= 200 prior)"""
    s2 = S.assign(sc=sc)[np.isfinite(sc)].sort_values('t'); tt, vv, dd = s2.t.values, s2.sc.values, s2.t.dt.normalize().values; pk = np.full(len(s2), np.nan); lo = 0
    for i in range(len(s2)):
        while tt[lo] < tt[i] - np.timedelta64(365, 'D'): lo += 1
        prior = vv[lo:i][dd[lo:i] < dd[i]]
        if len(prior) >= 200: pk[i] = float(vv[i] >= np.quantile(prior, .8))
    out = pd.Series(np.nan, index=S.index); out[s2.index] = pk; return out

def maxT(r, week, flags, known, direction, nperm=1000, seed=7):
    """Westfall-Young max-T with outcomes permuted within calendar week. flags/known: (n, J) bool; direction: +1 flagged better, -1 flagged worse. -> observed t, naive p, family p"""
    rng = np.random.default_rng(seed); n, J = flags.shape; F = (flags & known).astype(float); Kr = (~flags & known).astype(float); wk = pd.factorize(week)[0]; order = np.argsort(wk, kind='stable')
    def tstat(v):
        s1, s0 = v @ F, v @ Kr; q1, q0 = (v * v) @ F, (v * v) @ Kr; n1, n0 = F.sum(0), Kr.sum(0); m1, m0 = s1 / n1, s0 / n0
        v1, v0 = q1 / n1 - m1 ** 2, q0 / n0 - m0 ** 2; return direction * (m1 - m0) / np.sqrt(v1 / n1 + v0 / n0)
    t0 = tstat(r); mx = np.empty(nperm); ge = np.zeros(J)
    for p in range(nperm):
        pr = np.lexsort((rng.random(n), wk)); rp = np.empty(n); rp[order] = r[pr]; tp = tstat(rp); mx[p] = np.nanmax(tp); ge += tp >= t0
    return t0, (ge + 1) / (nperm + 1), np.array([(np.sum(mx >= x) + 1) / (nperm + 1) for x in t0])

def report():
    from sklearn.tree import DecisionTreeRegressor, export_text
    t_0 = time.time()
    B = pd.read_pickle(D9 + 'b967.pkl'); B['yr'] = B.t.dt.year; B['era'] = pd.cut(B.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26'])
    B['half'] = np.where(B.yr.between(2019, 2021), 'train', 'test'); B['per'] = np.where(B.yr <= 2021, '2018-21', '2022+'); B['wk'] = B.t.dt.to_period('W').astype(str)
    B['PB'] = (B.rg_W == 1) & (B.rg_D == -1) & (B.rg_4h == 1) & (B.rg_1h == 1); B['RULE'] = (B.dl_4h > .34) & (B.since_D > 3.38) & (B.since_D <= 4.48); B['ALIGN'] = B.ema100_4h > 0
    B['EMB'] = B.t.between('2018-10-01', '2018-12-31 23:59') | B.t.between('2022-01-01', '2022-03-31 23:59')
    B = attach_regime(B)
    def m(g): return ((g.ret_X1 > 0).mean(), g.ret_X1.mean(), len(g))
    def fm(g): w, r, n = m(g); return f"n {n:5d} win {w:4.0%} ret {r:+6.2%}"
    print("971 VALIDATION AUDIT\n\nA. PURGE / EMBARGO")
    X5 = pd.read_pickle(D9 + 'xrf965.pkl')[['tk', 't', 'XRF_X1']]; BB = B.merge(X5, on=['tk', 't'], how='left')
    FE = [c for c in BB.columns if c.startswith(('rg_', 'dl_', 'since_', 'ema100_', 'ema200_', 'tag_'))] + ['stop_atr', 'flipbar', 'atrp', 'tod', 'mom12']
    trn = (BB.half == 'train') & (BB.exit_X1 <= '2021-12-31 23:59') & ~BB.open_X1
    print(f"  purged training set: {trn.sum():,} of {(BB.half == 'train').sum():,} 2019-21 flips (dropped {(BB.half == 'train').sum() - trn.sum():,} whose 4h-ladder exit ran into 2022)")
    dt = DecisionTreeRegressor(max_depth=3, min_samples_leaf=500, random_state=0).fit(BB.loc[trn, FE].fillna(-99), BB.loc[trn, 'XRF_X1'])
    print('  purged depth-3 tree:\n     ' + export_text(dt, feature_names=FE, decimals=2).replace('\n', '\n     '))
    p = dt.predict(BB[FE].fillna(-99)); top = p >= np.quantile(p[trn], .8); te = (BB.half == 'test') & ~BB.EMB
    print(f"  embargoed test: purged-tree top fifth {fm(BB[te & top])} | 964c rule {fm(BB[te & BB.RULE])} | pullback {fm(BB[te & BB.PB])} | ALIGN {fm(BB[te & BB.ALIGN])} | all {fm(BB[te])}")
    print(f"  (un-embargoed test, for reference: 964c rule {fm(BB[(BB.half == 'test') & BB.RULE])} | pullback {fm(BB[(BB.half == 'test') & BB.PB])})")
    S7 = pd.read_pickle(D9 + 's967.pkl'); S7 = S7.merge(B[['tk', 't', 'EMB', 'vol_t', 'spy_rg', 'wk', 'per']], on=['tk', 't'], how='left')
    READS = ['TOP', 'TOP40', 'WEAK', 'F_vwap', 'F_avwap15', 'F_spy', 'F_ovh', 'F_reach', 'F_avwap1h', 'F_avwap4h', 'F_avwapD', 'F_reachD', 'O_pc', 'O_skew', 'O_charm', 'O_skewmove'] + [f'V_{c}_{t}' for c in ('HARr', 'ATRP', 'RVm', 'FRNG', 'FVOL') for t in ('hi', 'lo')]
    DIRN = {c: (-1 if c == 'WEAK' or c.startswith('F_') else 1) for c in READS}; PASS7 = ['WEAK', 'F_avwap15', 'F_spy', 'F_avwap1h', 'V_ATRP_hi', 'V_RVm_hi']
    for c in PASS7:
        g = S7[(S7.half == 'test') & ~S7.EMB & S7[c].notna()]; print(f"  967 {c:10s} embargoed test: flagged {fm(g[g[c] == 1])} | rest {fm(g[g[c] == 0])}")
    print(f"\nB. MULTIPLE-TESTING (Westfall-Young max-T, outcomes permuted within calendar week, 1000 perms)")
    fam = {}
    fl = np.column_stack([(S7[c] == 1).values for c in READS]); kn = np.column_stack([S7[c].notna().values for c in READS]); dirv = np.array([DIRN[c] for c in READS])
    for nm, v in (('return', S7.ret_X1.values.astype(float)), ('win', (S7.ret_X1 > 0).values.astype(float))):
        t_, pn, pf = maxT(v, S7.wk.values, fl, kn, dirv); fam[('F1', nm)] = dict(zip(READS, zip(t_, pn, pf)))
    print("  F1 (967's 26 reads on the tree trades): read | t(return) naive-p FAMILY-p | t(win) naive-p FAMILY-p")
    for c in READS:
        a, b = fam[('F1', 'return')][c], fam[('F1', 'win')][c]; star = ' <- survives' if a[2] < .05 and b[2] < .05 else ''
        print(f"    {c:12s} ({'warn' if DIRN[c] < 0 else 'supp'}) t {a[0]:+5.2f} p {a[1]:.3f} fam {a[2]:.3f} | t {b[0]:+5.2f} p {b[1]:.3f} fam {b[2]:.3f}{star}")
    # F2: the 32 combos (+ the pullback definition) on all 5m long flips
    B['combo'] = [''.join('+' if x == 1 else '-' for x in row) for row in B[[f'rg_{k}' for k in ('15m', '1h', '4h', 'D', 'W')]].values]
    cmb = sorted(B.combo.unique()); fl2 = np.column_stack([(B.combo == c).values for c in cmb] + [B.PB.values]); kn2 = np.ones_like(fl2)
    print("  F2 (the 32 regime combos of 965a + the pullback definition, all 5m long flips; supporting):")
    for nm, v in (('return', B.ret_X1.values.astype(float)), ('win', (B.ret_X1 > 0).values.astype(float))):
        t_, pn, pf = maxT(v, B.wk.values, fl2, kn2, np.ones(fl2.shape[1]), nperm=500); fam[('F2', nm)] = (t_, pn, pf)
    for i, c in enumerate(cmb + ['PULLBACK (W+ D- 4h+ 1h+)']):
        a = [fam[('F2', k)][j][i] for k in ('return', 'win') for j in range(3)]
        if a[0] > 2 or i == len(cmb): print(f"    {c:26s} t(ret) {a[0]:+5.2f} fam-p {a[2]:.3f} | t(win) {a[3]:+5.2f} fam-p {a[5]:.3f}{' <- survives' if a[2] < .05 and a[5] < .05 else ''}")
    # F3: 970's models + the regime-stratified LGB
    S70 = pd.read_pickle(D9 + 's970_report.pkl'); S70 = S70.merge(B[['tk', 't', 'wk', 'vol_t', 'spy_rg', 'EMB']], on=['tk', 't'], how='left', suffixes=('', '_b'))
    if 'wk_b' in S70: S70['wk'] = S70.wk_b
    S70['wk'] = S70.wk.astype(str); lr = pd.read_pickle(OUT.format('lgbreg')) if os.path.exists(OUT.format('lgbreg')) else None
    SB = R70.base(); assert (SB.t.values == S70.t.values).all()
    if lr is not None: S70['pick_F'] = picks(SB, lr).values
    mods = [c for c in S70.columns if c.startswith('pick_')]; fl3 = np.column_stack([(S70[c] == 1).values for c in mods]); kn3 = np.column_stack([S70[c].notna().values for c in mods])
    print(f"  F3 ({len(mods)} models: 970 M1-M8 + F regime-stratified LGB):")
    res3 = {}
    for nm, v in (('return', S70.ret_X1.values.astype(float)), ('win', (S70.ret_X1 > 0).values.astype(float))):
        res3[nm] = maxT(v, S70.wk.values, fl3, kn3, np.ones(len(mods)))
    for i, c in enumerate(mods):
        a, b = [res3['return'][j][i] for j in range(3)], [res3['win'][j][i] for j in range(3)]
        print(f"    {c:10s} t(ret) {a[0]:+5.2f} p {a[1]:.3f} fam {a[2]:.3f} | t(win) {b[0]:+5.2f} p {b[1]:.3f} fam {b[2]:.3f}{' <- survives' if a[2] < .05 and b[2] < .05 else ''}")
    if lr is not None:
        K = S70[S70.pick_F.notna()]; print("    F regime-stratified LGB, 970 bar: " + ' | '.join(f"{pp}: picks {fm(K[(K.per == pp) & (K.pick_F == 1)])} rest {fm(K[(K.per == pp) & (K.pick_F == 0)])}" for pp in ('2018-21', '2022+')))
        es = []
        for e, g in K.groupby('era', observed=True):
            a, b = g[g.pick_F == 1], g[g.pick_F == 0]; es.append(f"{e} {m(a)[0]:.0%}/{m(a)[1]:+.1%} vs {m(b)[0]:.0%}/{m(b)[1]:+.1%}")
        print("      eras: " + ' ; '.join(es))
    print("\nC. LEAVE-BEST-ERA-OUT")
    def lbeo(df, flag, rest, direction, label):
        rows = []
        for e, g in df.groupby('era', observed=True):
            a, b = g[flag[g.index]], g[rest[g.index]]
            if len(a) >= 20: rows.append((e, (a.ret_X1.mean() - b.ret_X1.mean()) * direction))
        best = max(rows, key=lambda z: z[1])[0]; d = df[df.era != best]; a, b = d[flag[d.index]], d[rest[d.index]]
        ok_p = direction * (m(a)[0] - m(b)[0]) > 0 and direction * (m(a)[1] - m(b)[1]) > 0; ne = tot = 0
        for e, g in d.groupby('era', observed=True):
            aa, bb = g[flag[g.index]], g[rest[g.index]]
            if len(aa) < 20: continue
            tot += 1; ne += direction * (m(aa)[0] - m(bb)[0]) > 0 and direction * (m(aa)[1] - m(bb)[1]) > 0
        v = ok_p and ne >= 3
        print(f"  {label:34s} best era {best} dropped -> flagged {fm(a)} vs rest {fm(b)}; eras {ne}/{tot} -> {'SURVIVES' if v else 'fails'}"); return v
    C = {}
    for c in PASS7: C[c] = lbeo(S7, S7[c] == 1, S7[c] == 0, DIRN[c], f"967 {c} ({'skip' if DIRN[c] < 0 else 'take'})")
    C['PB'] = lbeo(B, B.PB, B.RULE & ~B.PB, 1, 'PULLBACK vs rest of the 964c rule'); C['RULE'] = lbeo(B, B.RULE, B.ALIGN & ~B.RULE, 1, '964c RULE vs rest of ALIGN')
    print("\nD. REGIME-CONDITIONAL (SPY 22d realized-vol tercile x SPY daily vector; flagged vs rest, win/ret; cells with >= 100 flagged)")
    def regime_tab(df, flag, rest, direction, label):
        cells, ok = [], True
        for (vt, sr), g in df.groupby(['vol_t', 'spy_rg']):
            a, b = g[flag[g.index]], g[rest[g.index]]
            if len(a) < 100: continue
            q = direction * (m(a)[0] - m(b)[0]) > 0 and direction * (m(a)[1] - m(b)[1]) > 0; ok &= q
            cells.append(f"{['lowvol', 'midvol', 'hivol'][int(vt)]}/{'SPYbull' if sr == 1 else 'SPYbear'} n{len(a)} {m(a)[0]:.0%}/{m(a)[1]:+.1%} vs {m(b)[0]:.0%}/{m(b)[1]:+.1%}{'*' if q else ''}")
        print(f"  {label:20s} {'SETUP EDGE (all cells)' if ok else 'regime-dependent'}\n      " + ' ; '.join(cells))
    for c in PASS7: regime_tab(S7, S7[c] == 1, S7[c] == 0, DIRN[c], c)
    regime_tab(B, B.PB, B.RULE & ~B.PB, 1, 'PULLBACK vs rule'); regime_tab(B, B.RULE, B.ALIGN & ~B.RULE, 1, 'RULE vs ALIGN')
    print("\nE. DECLARED TRIAL: embargoed BiLSTM picks inside NOT-WEAK pullbacks")
    bl = pd.read_pickle(OUT.format('bilstm')); pk = picks(SB, bl); S70['pick_E'] = pk.values
    W7 = S7[['tk', 't', 'WEAK']]; E_ = S70.merge(W7, on=['tk', 't'], how='left', suffixes=('', '_7')); wcol = 'WEAK_7' if 'WEAK_7' in E_ else 'WEAK'
    Z = E_[(E_.tierA == 1) & (E_[wcol] == 0) & E_.pick_E.notna()]; okE = True; lines = []
    for pp in ('2018-21', '2022+'):
        a, b = Z[(Z.per == pp) & (Z.pick_E == 1)], Z[(Z.per == pp) & (Z.pick_E == 0)]; okE &= m(a)[0] > m(b)[0] and m(a)[1] > m(b)[1]; lines.append(f"{pp}: picks {fm(a)} | non-picks {fm(b)}")
    ne = 0; es = []
    for e, g in Z.groupby('era', observed=True):
        a, b = g[g.pick_E == 1], g[g.pick_E == 0]
        if len(a) < 20: es.append(f"{e} n{len(a)}<20"); continue
        q = m(a)[0] > m(b)[0] and m(a)[1] > m(b)[1]; ne += q; es.append(f"{e} {m(a)[0]:.0%}/{m(a)[1]:+.1%} (n{len(a)}) vs {m(b)[0]:.0%}/{m(b)[1]:+.1%}{'*' if q else ''}")
    Z = Z.reset_index(drop=True); lb = lbeo(Z, Z.pick_E == 1, Z.pick_E == 0, 1, 'BiLSTM picks vs non-picks (LBEO)')
    print('  ' + '\n  '.join(lines) + '\n  eras: ' + ' ; '.join(es) + f"\n  -> {'PASS' if okE and ne >= 4 and lb else 'FAIL'} (eras {ne}/5, leave-best-era-out {'ok' if lb else 'fails'})")
    print(f"\n(report {time.time() - t_0:.0f}s)")

if __name__ == '__main__':
    if sys.argv[1] != 'famstd': {'regime': build_regime, 'bilstm': run_bilstm, 'lgbreg': run_lgbreg, 'report': report}[sys.argv[1]]()

def maxT_std(r, week, flags, known, direction, nperm=1000, seed=7):
    """971 correction (after seeing B): each read's within-week null is NOT centred at zero (mood-heavy reads carry their weekly mood into the null),
    so the raw max-T is dominated by them. Standardize every read by its own permutation mean / sd, then take the family max (Westfall-Young on z)."""
    rng = np.random.default_rng(seed); n, J = flags.shape; F = (flags & known).astype(float); Kr = (~flags & known).astype(float); wk = pd.factorize(week)[0]; order = np.argsort(wk, kind='stable')
    def tstat(v):
        s1, s0 = v @ F, v @ Kr; q1, q0 = (v * v) @ F, (v * v) @ Kr; n1, n0 = F.sum(0), Kr.sum(0); m1, m0 = s1 / n1, s0 / n0
        v1, v0 = q1 / n1 - m1 ** 2, q0 / n0 - m0 ** 2; return direction * (m1 - m0) / np.sqrt(v1 / n1 + v0 / n0)
    t0 = tstat(r); TP = np.empty((nperm, J))
    for p in range(nperm):
        pr = np.lexsort((rng.random(n), wk)); rp = np.empty(n); rp[order] = r[pr]; TP[p] = tstat(rp)
    mu, sd = np.nanmean(TP, 0), np.nanstd(TP, 0); z0 = (t0 - mu) / sd; Zp = (TP - mu) / sd; mx = np.nanmax(Zp, 1)
    return t0, mu, z0, (np.sum(TP >= t0, 0) + 1) / (nperm + 1), np.array([(np.sum(mx >= z) + 1) / (nperm + 1) for z in z0])

def famstd():
    B = pd.read_pickle(D9 + 'b967.pkl'); B['wk'] = B.t.dt.to_period('W').astype(str); B['PB'] = (B.rg_W == 1) & (B.rg_D == -1) & (B.rg_4h == 1) & (B.rg_1h == 1)
    S7 = pd.read_pickle(D9 + 's967.pkl').merge(B[['tk', 't', 'wk']], on=['tk', 't'], how='left')
    READS = ['TOP', 'TOP40', 'WEAK', 'F_vwap', 'F_avwap15', 'F_spy', 'F_ovh', 'F_reach', 'F_avwap1h', 'F_avwap4h', 'F_avwapD', 'F_reachD', 'O_pc', 'O_skew', 'O_charm', 'O_skewmove'] + [f'V_{c}_{t}' for c in ('HARr', 'ATRP', 'RVm', 'FRNG', 'FVOL') for t in ('hi', 'lo')]
    DIRN = np.array([(-1 if c == 'WEAK' or c.startswith('F_') else 1) for c in READS])
    print("B (corrected). STANDARDIZED max-T: each read's t is measured against its own within-week null (mood held fixed), then the family max is taken.")
    print("  t = raw Welch t; null-mean = the t that the read's weekly mood alone produces; z = excess over that null in null-sd units.")
    fl = np.column_stack([(S7[c] == 1).values for c in READS]); kn = np.column_stack([S7[c].notna().values for c in READS]); out = {}
    for nm, v in (('ret', S7.ret_X1.values.astype(float)), ('win', (S7.ret_X1 > 0).values.astype(float))): out[nm] = maxT_std(v, S7.wk.values, fl, kn, DIRN)
    print("  F1 (26 reads): read | return: t, null-mean, z, naive p, FAMILY p | win: t, null-mean, z, naive p, FAMILY p")
    for i, c in enumerate(READS):
        a = [out['ret'][k][i] for k in range(5)]; b = [out['win'][k][i] for k in range(5)]
        print(f"    {c:12s} ({'warn' if DIRN[i] < 0 else 'supp'}) ret t {a[0]:+6.2f} null {a[1]:+5.2f} z {a[2]:+5.2f} p {a[3]:.3f} FAM {a[4]:.3f} | win t {b[0]:+6.2f} null {b[1]:+5.2f} z {b[2]:+5.2f} p {b[3]:.3f} FAM {b[4]:.3f}"
              + ('  <- SURVIVES both' if a[4] < .05 and b[4] < .05 else '  <- survives win only' if b[4] < .05 else '  <- survives return only' if a[4] < .05 else ''))
    B['combo'] = [''.join('+' if x == 1 else '-' for x in row) for row in B[[f'rg_{k}' for k in ('15m', '1h', '4h', 'D', 'W')]].values]
    cmb = sorted(B.combo.unique()); fl2 = np.column_stack([(B.combo == c).values for c in cmb] + [B.PB.values]); kn2 = np.ones_like(fl2); o2 = {}
    for nm, v in (('ret', B.ret_X1.values.astype(float)), ('win', (B.ret_X1 > 0).values.astype(float))): o2[nm] = maxT_std(v, B.wk.values, fl2, kn2, np.ones(fl2.shape[1]), nperm=500)
    print("  F2 (32 combos + the pullback definition; rows with family p < .2 on either):")
    for i, c in enumerate(cmb + ['PULLBACK (W+ D- 4h+ 1h+)']):
        a = [o2['ret'][k][i] for k in range(5)]; b = [o2['win'][k][i] for k in range(5)]
        if min(a[4], b[4]) < .2 or i == len(cmb):
            print(f"    {c:26s} ret t {a[0]:+6.2f} null {a[1]:+5.2f} z {a[2]:+5.2f} FAM {a[4]:.3f} | win t {b[0]:+6.2f} null {b[1]:+5.2f} z {b[2]:+5.2f} FAM {b[4]:.3f}{'  <- SURVIVES both' if a[4] < .05 and b[4] < .05 else ''}")
    S70 = pd.read_pickle(D9 + 's970_report.pkl'); S70['wk'] = S70.t.dt.to_period('W').astype(str); SB = R70.base()
    if os.path.exists(OUT.format('lgbreg')): S70['pick_F'] = picks(SB, pd.read_pickle(OUT.format('lgbreg'))).values
    mods = [c for c in S70.columns if c.startswith('pick_')]; fl3 = np.column_stack([(S70[c] == 1).values for c in mods]); kn3 = np.column_stack([S70[c].notna().values for c in mods]); o3 = {}
    for nm, v in (('ret', S70.ret_X1.values.astype(float)), ('win', (S70.ret_X1 > 0).values.astype(float))): o3[nm] = maxT_std(v, S70.wk.values, fl3, kn3, np.ones(len(mods)))
    print(f"  F3 ({len(mods)} models):")
    for i, c in enumerate(mods):
        a = [o3['ret'][k][i] for k in range(5)]; b = [o3['win'][k][i] for k in range(5)]
        print(f"    {c:8s} ret t {a[0]:+6.2f} null {a[1]:+5.2f} z {a[2]:+5.2f} FAM {a[4]:.3f} | win t {b[0]:+6.2f} null {b[1]:+5.2f} z {b[2]:+5.2f} FAM {b[4]:.3f}{'  <- SURVIVES both' if a[4] < .05 and b[4] < .05 else ''}")

if __name__ == '__main__' and sys.argv[1] == 'famstd': famstd()
