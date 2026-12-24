"""852: jump-origin and hidden-regime classification of vector flips (IDEOLOGY 852)."""
import sys, glob, pickle, ctypes, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
from hmmlearn.hmm import GaussianHMM
LIB = ctypes.CDLL('/home/claude/fartpie/xs/c/fwd.so'); DP = ctypes.POINTER(ctypes.c_double)
def fwd(logB, A, pi):
    logB = np.ascontiguousarray(logB, float); out = np.zeros_like(logB); A = np.ascontiguousarray(A, float); pi = np.ascontiguousarray(pi, float)
    LIB.fwd(logB.ctypes.data_as(DP), A.ctypes.data_as(DP), pi.ctypes.data_as(DP), ctypes.c_int(len(logB)), ctypes.c_int(logB.shape[1]), out.ctypes.data_as(DP)); return out
PRED = {}
for book, tf in (('lc', '15m'), ('lc', '1h'), ('sc', '1h'), ('sc', '4h')):
    L, P = pickle.load(open(f'/home/claude/data833/r837_{book}_{tf}.pkl', 'rb')); L = L.assign(P=P['R12']).dropna(subset=['P'])
    for r in L[['tk', 't', 'P']].itertuples(): PRED[(book, tf, r.tk, pd.Timestamp(r.t))] = r.P
C2 = pd.read_pickle('/home/claude/data833/r842.pkl').set_index(['book', 'tf', 'tk', 't'])['C2 +0.5 ATR'].to_dict()
def series(book, tf):
    out = {}
    if book == 'lc':
        for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
            tk = f.split('/')[-1].split('_')[0]; x = pd.read_parquet(f); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
            b = x.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b = b[b.volume > 0]; out[tk] = EM.resample(b, tf, 'pre')
    else:
        H = pickle.load(open('/home/claude/data833/h1.pkl', 'rb'))
        for tk, b in H.items():
            if b is None or len(b) < 200: continue
            b = b.copy(); b.index = pd.to_datetime(b.index); b.index = b.index.tz_localize(None) if b.index.tz is not None else b.index; out[tk] = EM.resample(b, tf, 'rth')
    return out
def feats(q):
    o, h, l, c, v = (q[k].values.astype(float) for k in ('open', 'high', 'low', 'close', 'volume')); pc = np.r_[np.nan, c[:-1]]
    ia = pd.Series(np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1)).ewm(alpha=1 / 14, adjust=False).mean().values; iap = np.r_[np.nan, ia[:-1]]
    vm = pd.Series(v).rolling(20).median().shift(1).values; r = np.log(c / pc)
    X = np.c_[np.clip((c - pc) / iap, -10, 10), np.clip((h - l) / iap, 0, 15), np.clip(np.log((v + 1) / (np.nan_to_num(vm) + 1)), -6, 6)]
    bv = (np.pi / 2) * pd.Series(np.abs(r) * np.abs(np.r_[np.nan, r[:-1]])).rolling(50).mean().shift(1).values; J = np.abs(r) / np.sqrt(bv); J = np.where(np.isfinite(J), J, 0) * np.sign(np.nan_to_num(r))
    return X, J
rng = np.random.default_rng(3); ROWS = []
for book, tf in (('sc', '4h'), ('sc', '1h'), ('lc', '1h'), ('lc', '15m')):
    Sx = series(book, tf); F = {tk: feats(q) for tk, q in Sx.items()}
    allt = pd.DatetimeIndex(sorted(set().union(*[set(q.index.normalize()) for q in Sx.values()])))
    step = 'QS' if book == 'lc' else 'MS'; refits = pd.date_range(allt.min() + pd.DateOffset(months=12), allt.max(), freq=step)
    P_ = {tk: np.full((len(q), 3), np.nan) for tk, q in Sx.items()}; MEANS = {}
    for ri, rd in enumerate(refits):
        nxt = refits[ri + 1] if ri + 1 < len(refits) else allt.max() + pd.Timedelta(days=1); lo = rd - pd.DateOffset(months=12)
        names = [tk for tk, q in Sx.items() if ((q.index >= lo) & (q.index < rd)).sum() > 100]
        if len(names) < 5: continue
        samp = rng.choice(names, min(len(names), 15 if book == 'lc' else 60), replace=False); seqs = []
        for tk in samp:
            m = (Sx[tk].index >= lo) & (Sx[tk].index < rd); X = F[tk][0][m]; X = X[np.isfinite(X).all(1)]
            if len(X) > 50: seqs.append(X)
        Xc = np.vstack(seqs); hm = GaussianHMM(3, 'diag', n_iter=40, random_state=0, tol=1e-3); hm.fit(Xc, [len(s) for s in seqs])
        order = np.argsort(hm.means_[:, 1]); MEANS[rd] = hm.means_[order]                     # QUIET, NORMAL, WILD by mean range
        for tk, q in Sx.items():
            m = np.where((q.index >= rd) & (q.index < nxt))[0]
            if not len(m): continue
            a = max(0, m[0] - 300); X = F[tk][0][a:m[-1] + 1]; ok = np.isfinite(X).all(1); X = np.where(ok[:, None], X, 0)
            lb = hm._compute_log_likelihood(X); lb[~ok] = 0; post = fwd(lb, hm.transmat_, hm.startprob_)[:, order]
            P_[tk][m] = post[m - a]
    for tk, q in Sx.items():
        reg = np.asarray(EM.run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q))))[0])
        h, c = q.high.values.astype(float), q.close.values.astype(float); J = F[tk][1]
        for i in np.where((reg == 1) & (np.r_[0, reg[:-1]] != 1))[0]:
            p = PRED.get((book, tf, tk, q.index[i]))
            if p is None or not np.isfinite(P_[tk][i]).all(): continue
            nx = np.where(reg[i + 1:] != 1)[0]
            if not len(nx): continue
            j = i + 1 + nx[0]; bs = i - 1
            while bs > 0 and reg[bs] == -1: bs -= 1
            leg = J[bs + 1:i + 1]; pk = i + 1 + int(np.argmax(h[i + 1:j + 1]))
            ROWS.append(dict(book=book, tf=tf, tk=tk, t=q.index[i], P=p, fc=np.expm1(p), run=h[pk] / c[i] - 1, to_peak=pk - i, FLIP=c[j] / c[i] - 1, C2=C2.get((book, tf, tk, q.index[i]), np.nan),
                             upjump=bool((J[max(0, i - 3):i + 1] > 4).any()), zerojump=bool(not (np.abs(leg) > 4).any()), downjump=bool((leg < -4).any()),
                             pQ=P_[tk][i, 0], pN=P_[tk][i, 1], pW=P_[tk][i, 2]))
    print(f"{book} {tf}: {sum(1 for r in ROWS if r['book'] == book and r['tf'] == tf):,} flips classified; state means (ret/ATR, range/ATR, logvol) at the last refit: {np.round(MEANS[max(MEANS)], 2).tolist()}", flush=True)
A = pd.DataFrame(ROWS); A['state'] = np.array(['QUIET', 'NORMAL', 'WILD'])[A[['pQ', 'pN', 'pW']].values.argmax(1)]; A.to_pickle('/home/claude/data833/r852.pkl')
for (book, tf), Z in A.groupby(['book', 'tf']):
    cost = .0002 if book == 'lc' else .002; Z = Z.copy(); Z['NJ'] = Z.run < .5 * Z.fc; Z['quick'] = Z.to_peak <= 3
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['per'] = Z.t.dt.year.astype(str) if book == 'lc' else Z.era
    Z['q'] = Z.groupby('era').P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
    for grp, T in (('TOP FIFTH', Z[Z.q == 5]), ('all flips', Z)):
        print(f"\n{book} {tf} {grp}: {len(T):,} | no-jump {T.NJ.mean():.0%} | quick peak {T.quick.mean():.0%}")
        for nm, sel in (('UP-JUMP flip', T.upjump), ('ZERO-JUMP flip', T.zerojump), ('DOWN-JUMP leg', T.downjump), ('state QUIET', T.state == 'QUIET'), ('state NORMAL', T.state == 'NORMAL'), ('state WILD', T.state == 'WILD')):
            a, b = T[sel], T[~sel]
            if len(a) < 20: print(f"   {nm:15s} n {len(a)}"); continue
            per = [((g[sel.loc[g.index]].C2 - cost).mean() - (g[~sel.loc[g.index]].C2 - cost).mean(), g[sel.loc[g.index]].NJ.mean() - g[~sel.loc[g.index]].NJ.mean())
                   for pp, g in T.groupby('per') if pp not in ('2018', '2022') and sel.loc[g.index].sum() >= 10 and (~sel.loc[g.index]).sum() >= 10]
            print(f"   {nm:15s} {len(a) / len(T):4.0%} | no-jump {a.NJ.mean():.0%} vs {b.NJ.mean():.0%} | quick peak {a.quick.mean():.0%} vs {b.quick.mean():.0%} | median run {a.run.median():.1%} vs {b.run.median():.1%}"
                  f" | flip {(a.FLIP - cost).mean():+.2%} vs {(b.FLIP - cost).mean():+.2%} | C2 {(a.C2 - cost).mean():+.2%} vs {(b.C2 - cost).mean():+.2%} | non-bear: C2 higher {sum(d > 0 for d, _ in per)}/{len(per)}, fewer no-jumps {sum(e < 0 for _, e in per)}/{len(per)}")
