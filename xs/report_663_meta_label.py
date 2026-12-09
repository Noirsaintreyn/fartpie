"""Report 663 (declared in IDEOLOGY.md 663): meta-labeling daily vector flips."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
from sklearn.linear_model import LogisticRegression; from sklearn.ensemble import GradientBoostingClassifier; from sklearn.metrics import roc_auc_score
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
RAW = pd.read_pickle(SP + 'daily660.pkl'); E0 = pd.read_pickle(SP + 'e662.pkl')
spy = RAW['SPY'].close; spy.index = pd.to_datetime(spy.index).tz_localize(None) if getattr(spy.index, 'tz', None) else pd.to_datetime(spy.index); spy20 = spy.pct_change(20)
def adx(h, l, c, n=14):
    up = h.diff(); dn = -l.diff(); pdm = np.where((up > dn) & (up > 0), up, 0.); ndm = np.where((dn > up) & (dn > 0), dn, 0.)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(1); at = tr.ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * pd.Series(pdm, index=h.index).ewm(alpha=1 / n, adjust=False).mean() / at; ndi = 100 * pd.Series(ndm, index=h.index).ewm(alpha=1 / n, adjust=False).mean() / at
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi); return dx.ewm(alpha=1 / n, adjust=False).mean()
F = []
for tk, g in E0.groupby('tk'):
    q = RAW[tk]; q = q[(q.close > 0) & (q.low > 0) & (q.open > 0)].copy(); q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index)
    reg, lv, a, _ = run_state_machine(q[['high', 'low', 'close']]); reg = np.asarray(reg); lv = np.asarray(lv); a = np.asarray(a); c = q.close; ix = q.index
    gk = np.sqrt((0.5 * np.log(q.high / q.low) ** 2 - (2 * np.log(2) - 1) * np.log(q.close / q.open) ** 2).clip(lower=1e-8).rolling(20).mean())
    gkp = gk.rolling(252, min_periods=120).rank(pct=True).values; A = pd.Series(a, index=ix); a5 = A.rolling(5).mean().values; a60 = A.rolling(60).mean().values
    s200 = c.rolling(200).mean().values; s50 = c.rolling(50).mean(); sl50 = (s50 - s50.shift(20)).values; ad = adx(q.high, q.low, c).values
    w = q.resample('W-FRI').agg(dict(high='max', low='min', close='last')).dropna(); wr = pd.Series(np.asarray(run_state_machine(w)[0]), index=w.index).shift(1).reindex(ix, method='ffill').values
    fl = np.r_[0, (reg[1:] != reg[:-1]).astype(int)]; cf = np.cumsum(fl); h60 = q.high.rolling(60).max().values; vr = (q.volume / q.volume.rolling(20).mean()).values; cl = c.values; hi = q.high.values; lo = q.low.values
    tp = (q.high + q.low + q.close) / 3; pv = tp * q.volume; VW = {}
    for nm_, fr in (('W', 'W-FRI'), ('M', 'M'), ('Q', 'Q'), ('Y', 'Y')):
        key = ix.to_period(fr[0] if fr != 'W-FRI' else 'W-FRI'); VW[nm_] = (pv.groupby(key).cumsum() / q.volume.groupby(key).cumsum().replace(0, np.nan)).values
    VW['D'] = tp.values
    for r in g.itertuples():
        i = r.i; k = i - 1
        while k > 0 and reg[k] == -1: k -= 1
        F.append(dict(idx=r.Index, GKP=gkp[i], A5_60=a5[i] / a60[i], D200=(cl[i] - s200[i]) / a[i], SL50=sl50[i] / a[i], ADX=ad[i], WK=wr[i], BEARLEN=i - k, NFL60=cf[i] - cf[i - 60], DH60=(h60[i] - cl[i]) / a[i], VR=vr[i], RNG=(hi[i] - lo[i]) / a[i], MARG=(cl[i] - lv[i - 1]) / a[i], SPY20=spy20.get(ix[i], np.nan), **{f'VW_{p_}': (cl[i] - VW[p_][i]) / a[i] for p_ in ('D', 'W', 'M', 'Q', 'Y')}))
X = pd.DataFrame(F).set_index('idx'); E = E0.join(X); E['VWN'] = sum((E[f'VW_{p_}'] > 0).astype(int) for p_ in ('D', 'W', 'M', 'Q', 'Y')); E['WIN'] = (E.R > 0).astype(int); E['RUN'] = (E.PK >= 3).astype(int)
# exit date for purging: approximate from the hold (rvh not stored) -> recompute exit index per flip
ext = []
for tk, g in E.groupby('tk'):
    q = RAW[tk]; q = q[(q.close > 0) & (q.low > 0) & (q.open > 0)]; ix = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index); reg = np.asarray(run_state_machine(q[['high', 'low', 'close']])[0])
    for r in g.itertuples(): nz = np.where(reg[r.i + 1:] != 1)[0]; ext.append((r.Index, ix[min(r.i + 2 + nz[0], len(ix) - 1)]))
E['exit'] = pd.Series(dict(ext)); E.to_pickle(SP + 'e663.pkl')
FE0 = ['XH', 'XG', 'GKP', 'A5_60', 'D200', 'SL50', 'ADX', 'WK', 'BEARLEN', 'NFL60', 'DH60', 'VR', 'RNG', 'MARG', 'SPY20']; VWF = ['VW_D', 'VW_W', 'VW_M', 'VW_Q', 'VW_Y', 'VWN']; FE = FE0 + VWF
def tcl(A, B, c='R'):
    m1, m0 = A[c].mean(), B[c].mean(); g = pd.concat([A.assign(s=1), B.assign(s=-1)]).groupby('mon').apply(lambda x: pd.Series(dict(sa=(x[c][x.s == 1] - m1).sum(), sb=(x[c][x.s == -1] - m0).sum())))
    se = np.sqrt(((g.sa / len(A) - g.sb / len(B)) ** 2).sum()); return (m1 - m0) / se if se > 0 else np.nan
for setn, S0 in (('HV (high-vol gate)', E[E.hv]), ('ALL', E)):
    S0 = S0.copy(); print(f'\n######## {setn}: n {len(S0)}, win rate train|test {S0[S0.split=="train"].WIN.mean():.0%}|{S0[S0.split=="test"].WIN.mean():.0%}, R {S0[S0.split=="train"].R.mean():+.2f}|{S0[S0.split=="test"].R.mean():+.2f}', flush=True)
    print('  single features, top minus bottom tercile (train cuts): win-rate pp and R, train | test [t]')
    for f in FE:
        S = S0.dropna(subset=[f]); qq = S[S.split == 'train'][f].quantile([1 / 3, 2 / 3]).values; cells = []
        for sp in ('train', 'test'):
            z = S[S.split == sp]; A_ = z[z[f] >= qq[1]]; B_ = z[z[f] <= qq[0]]
            cells.append(f"{(A_.WIN.mean()-B_.WIN.mean())*100:+.0f}pp R {A_.R.mean()-B_.R.mean():+.2f}" + (f" [t {tcl(A_, B_):+.1f}]" if sp == 'test' else ''))
        print(f'    {f:7s} ' + ' | '.join(cells))
    S0 = S0.dropna(subset=['XH', 'D200', 'SL50', 'ADX', 'GKP', 'A5_60', 'SPY20']); S0['XG'] = S0.XG.fillna(S0.XH); S0['WK'] = S0.WK.fillna(0)
    def fitpred(tr, te, lab, kind):
        mu, sd = tr[FS].mean(), tr[FS].std().replace(0, 1); Xtr = ((tr[FS] - mu) / sd).fillna(0); Xte = ((te[FS] - mu) / sd).fillna(0)
        m = LogisticRegression(C=0.2, max_iter=3000) if kind == 'logit' else GradientBoostingClassifier(max_depth=2, n_estimators=150, learning_rate=0.05, subsample=0.8, random_state=0)
        m.fit(Xtr, tr[lab]); return m.predict_proba(Xtr)[:, 1], m.predict_proba(Xte)[:, 1]
    for fsn, FS in (('base15', FE0), ('base+VWAP', FE)):
     for lab in ('WIN', 'RUN'):
        for kind in ('logit', 'gbm'):
            tr = S0[(S0.split == 'train') & (S0.exit < pd.Timestamp('2022-01-01'))]; te = S0[S0.split == 'test'].copy()
            ptr, pte = fitpred(tr, te, lab, kind); thr = np.median(ptr); te['tk_'] = pte >= thr
            A_, B_ = te[te.tk_], te[~te.tk_]; auc = roc_auc_score(te[lab], pte)
            er = ' '.join(f"{e} {te[(te.era==e)&te.tk_].R.mean():+.2f}/{te[(te.era==e)&~te.tk_].R.mean():+.2f}" for e in ('18', '22-23', '24-26'))
            wf = []
            for Y in range(2019, 2027):
                trw = S0[(S0.exit < pd.Timestamp(f'{Y}-01-01')) & (S0.t >= pd.Timestamp('2017-06-01'))]; tew = S0[S0.t.dt.year == Y].copy()
                if len(trw) < 100 or len(tew) < 20 or trw[lab].nunique() < 2: continue
                p1, p2 = fitpred(trw, tew, lab, kind); tk_ = p2 >= np.median(p1); wf.append((Y, tew[tk_].R.mean() - tew[~tk_].R.mean(), tk_.sum()))
            npos = sum(d > 0 for _, d, _ in wf)
            print(f'  META [{fsn}] label={lab} {kind:5s}: fixed test AUC({lab}) {auc:.3f} | taken {A_.R.mean():+.2f} R (n {len(A_)}, win {A_.WIN.mean():.0%}) vs skipped {B_.R.mean():+.2f} (n {len(B_)}) vs all {te.R.mean():+.2f}: diff {A_.R.mean()-B_.R.mean():+.2f} [t {tcl(A_, B_):+.1f}] | era taken/skipped {er}')
            print(f'      walk-forward (taken - skipped R by year): ' + ' '.join(f"{y}:{d:+.2f}(n{n})" for y, d, n in wf) + f'  -> positive {npos}/{len(wf)}')
