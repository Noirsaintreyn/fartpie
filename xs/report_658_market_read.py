"""Report 658 (declared in IDEOLOGY.md 658): market-read model."""
import sys, json, glob, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
from sklearn.linear_model import LinearRegression, LogisticRegression; from sklearn.ensemble import HistGradientBoostingRegressor; from sklearn.metrics import roc_auc_score, r2_score
from scipy.stats import spearmanr
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
src = open('xs/report_657_shocks_by_segment.py').read(); exec(src[src.index('W = pd.read_pickle'):src.index('def events')])   # DATA, IDX, SIC, sector(), SPX, MS
CACHE = SP + 'panel658.pkl'
if os.path.exists(CACHE): REG, RET, DV, CL = pd.read_pickle(CACHE)
else:
    reg_d, ret_d, dv_d, cl_d = {}, {}, {}, {}
    for tk, q in DATA.items():
        q = q.dropna(subset=['close']); q = q[(q.close > 0)]
        if len(q) < 300: continue
        r, lv, a, _ = run_state_machine(q[['high', 'low', 'close']]); s = pd.Series(np.asarray(r), index=q.index); s.iloc[:120] = np.nan
        reg_d[tk] = s; rr = q.close.pct_change(); rr[rr.abs() > 1.0] = np.nan; ret_d[tk] = rr; dv_d[tk] = (q.close * q.volume).rolling(20).median(); cl_d[tk] = q.close
    REG, RET, DV, CL = (pd.DataFrame(d).sort_index() for d in (reg_d, ret_d, dv_d, cl_d)); REG = REG[REG.index >= '2017-06-01']
    pd.to_pickle((REG, RET, DV, CL), CACHE)
REG = REG[REG.index.dayofweek < 5]; idx = REG.index; RET, DV, CL = RET.reindex(idx), DV.reindex(idx), CL.reindex(idx)
alive = REG.notna() & (CL >= 1); bull = (REG == 1) & alive
def share(mask): m = mask & alive; return (bull & m).sum(1) / m.sum(1).replace(0, np.nan)
F = pd.DataFrame(index=idx)
F['B_ALL'] = share(alive); F['B_LARGE'] = share(DV.shift(1) > 2e8); F['B_SMALL'] = share(DV.shift(1) < 2e7); F['B_SUB5'] = share((CL < 5) & (DV.shift(1) >= 5e5))
F['dB5'] = F.B_ALL - F.B_ALL.shift(5)
fl = (REG.diff() != 0) & REG.notna() & REG.shift(1).notna(); bf = (fl & (REG == 1)).sum(1); sf = (fl & (REG == -1)).sum(1)
F['THRUST'] = (bf - sf).rolling(5).sum() / alive.sum(1)
secs = pd.Series({tk: sector(SIC.get(tk, np.nan)) for tk in REG.columns}); SB = {}
for s in secs.unique():
    if s == 'UNKNOWN': continue
    cols = secs.index[secs == s]; SB[s] = (bull[cols].sum(1) / alive[cols].sum(1).replace(0, np.nan))
SB = pd.DataFrame(SB); F['SECT_BULL'] = (SB > 0.5).mean(1); F['SECT_DISP'] = SB.std(1)
liq = DV.shift(1).rank(axis=1, ascending=False)
R20 = RET.copy(); cor = []; ar = []
for i, d in enumerate(idx):
    if i < 61 or i % 5: cor.append(np.nan); ar.append(np.nan); continue
    top = liq.loc[d][liq.loc[d] <= 150].index; X = RET.loc[idx[i - 19]:d, top].dropna(axis=1, thresh=18).fillna(0).values
    if X.shape[1] > 20: C_ = np.corrcoef(X.T); n = C_.shape[0]; cor.append((C_.sum() - n) / (n * (n - 1)))
    else: cor.append(np.nan)
    top = liq.loc[d][liq.loc[d] <= 100].index; X = RET.loc[idx[i - 59]:d, top].dropna(axis=1, thresh=55).fillna(0).values
    if X.shape[1] > 20: ev = np.sort(np.linalg.eigvalsh(np.cov(X.T)))[::-1]; ar.append(ev[:max(1, len(ev) // 5)].sum() / ev.sum())
    else: ar.append(np.nan)
F['CORR20'] = pd.Series(cor, index=idx).ffill(limit=5); F['AR'] = pd.Series(ar, index=idx).ffill(limit=5)
F['XDISP'] = RET.where(alive).std(1).rolling(5).mean()
# intraday breadth (33 names)
exec(open('xs/report_636_ladder_promotion.py').read().split("\nif __name__ == '__main__':")[0])
IB = SP + 'ib658.pkl'
if os.path.exists(IB): IBD = pd.read_pickle(IB)
else:
    st = {k: {} for k in ('15m', '1h', '4h', '1D')}
    for f in glob.glob(SP + 'lse_5m/*.parquet'):
        tk = os.path.basename(f)[:-8]; Rf = frames(tk)
        for k in st:
            b = Rf[k]; d = pd.to_datetime(b.start).dt.normalize(); st[k][tk] = pd.Series(b.reg.values, index=d).groupby(level=0).last()
    IBD = {k: pd.DataFrame(v).sort_index() for k, v in st.items()}; pd.to_pickle(IBD, IB)
for k, nm in (('15m', 'B15'), ('1h', 'B1H'), ('4h', 'B4H'), ('1D', 'BD33')): F[nm] = (IBD[k] == 1).mean(1).reindex(idx)
spy = IDX['SPY'].reindex(idx); qqq = IDX['QQQ'].reindex(idx)
for nm, q in (('SPYST', IDX['SPY']), ('QQQST', IDX['QQQ'])): F[nm] = pd.Series(np.asarray(run_state_machine(q[['high', 'low', 'close']])[0]), index=q.index).reindex(idx)
sr = np.log(spy.close).diff()
F['RV1'] = np.log(sr.abs() + 1e-4); F['RV5'] = np.log(np.sqrt((sr ** 2).rolling(5).mean()) + 1e-4); F['RV22'] = np.log(np.sqrt((sr ** 2).rolling(22).mean()) + 1e-4)
T = pd.DataFrame(index=idx)
T['RVF'] = np.log(np.sqrt((sr ** 2).rolling(20).mean().shift(-20)) + 1e-4)
T['DD'] = (pd.concat([spy.close.shift(-k) for k in range(1, 21)], axis=1).min(1) / spy.close - 1 <= -0.05).astype(float); T.loc[spy.close.shift(-20).isna(), 'DD'] = np.nan
T['S5'] = spy.close.shift(-5) / spy.close - 1; T['S20'] = spy.close.shift(-20) / spy.close - 1; T['Q5'] = qqq.close.shift(-5) / qqq.close - 1; T['Q20'] = qqq.close.shift(-20) / qqq.close - 1
nq = IDX['NQ']; T['NQ1'] = ((nq.close - nq.open).shift(-1)).reindex(idx)
D = F.join(T).dropna(subset=['B_ALL', 'RV22', 'AR', 'CORR20']); D = D[D.index >= '2018-01-01']
yr = D.index.year; D['split'] = np.where((yr >= 2019) & (yr <= 2021), 'train', 'test'); D['era'] = np.select([yr <= 2018, yr <= 2021, yr <= 2023], ['18', '19-21', '22-23'], '24-26')
D.to_pickle(SP + 'd658.pkl'); print(f'days {len(D)} {D.index[0].date()}..{D.index[-1].date()}; names per day median {int(alive.sum(1).median())}')
print('feature means train | test: ' + ', '.join(f"{c} {D[D.split=='train'][c].mean():.3f}|{D[D.split=='test'][c].mean():.3f}" for c in ('B_ALL', 'CORR20', 'AR', 'B15', 'B1H')))
HAR = ['RV1', 'RV5', 'RV22']; FE = ['B_ALL', 'B_LARGE', 'B_SMALL', 'B_SUB5', 'dB5', 'THRUST', 'SECT_BULL', 'SECT_DISP', 'CORR20', 'AR', 'XDISP', 'B15', 'B1H', 'B4H', 'BD33', 'SPYST', 'QQQST']
def blk_t(gain, idx_):
    g = pd.Series(gain, index=idx_).groupby(idx_.to_period('M')).mean(); return g.mean() / (g.std() / np.sqrt(len(g)))
print('\n== V: SPY log realized vol next 20d')
V = D.dropna(subset=['RVF'] + HAR + FE); tr = V[V.split == 'train']; te = V[V.split == 'test']
m0 = LinearRegression().fit(tr[HAR], tr.RVF); m1 = LinearRegression().fit(tr[HAR + FE], tr.RVF); g1 = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=.05).fit(tr[HAR + FE], tr.RVF)
p0, p1, pg = m0.predict(te[HAR]), m1.predict(te[HAR + FE]), g1.predict(te[HAR + FE])
print(f'  test R2: HAR {r2_score(te.RVF, p0):.3f} | HAR+features OLS {r2_score(te.RVF, p1):.3f} [gain t {blk_t((te.RVF-p0)**2-(te.RVF-p1)**2, te.index):+.1f}] | GBM {r2_score(te.RVF, pg):.3f} [t {blk_t((te.RVF-p0)**2-(te.RVF-pg)**2, te.index):+.1f}] (train R2 HAR {r2_score(tr.RVF, m0.predict(tr[HAR])):.3f}, OLS {r2_score(tr.RVF, m1.predict(tr[HAR+FE])):.3f})')
for e in ('18', '22-23', '24-26'):
    z = te[te.era == e]; print(f'    era {e}: HAR {r2_score(z.RVF, m0.predict(z[HAR])):.3f} OLS {r2_score(z.RVF, m1.predict(z[HAR+FE])):.3f} GBM {r2_score(z.RVF, g1.predict(z[HAR+FE])):.3f}')
res_tr = tr.RVF - m0.predict(tr[HAR]); res_te = te.RVF - p0
print('  single feature on HAR residual (Spearman train | test): ' + ', '.join(f"{c} {spearmanr(tr[c], res_tr)[0]:+.2f}|{spearmanr(te[c], res_te)[0]:+.2f}" for c in FE))
print('\n== D: P(SPY drawdown <= -5% within 20d)')
Dd = D.dropna(subset=['DD'] + HAR + FE); tr = Dd[Dd.split == 'train']; te = Dd[Dd.split == 'test']
l0 = LogisticRegression(max_iter=2000).fit(tr[HAR], tr.DD); l1 = LogisticRegression(max_iter=2000, C=.5).fit((tr[HAR + FE] - tr[HAR + FE].mean()) / tr[HAR + FE].std(), tr.DD)
a0 = roc_auc_score(te.DD, l0.predict_proba(te[HAR])[:, 1]); a1 = roc_auc_score(te.DD, l1.predict_proba((te[HAR + FE] - tr[HAR + FE].mean()) / tr[HAR + FE].std())[:, 1])
print(f'  base rate train {tr.DD.mean():.2f} test {te.DD.mean():.2f}; test AUC HAR {a0:.3f} | HAR+features {a1:.3f}')
print('  single-feature test AUC (oriented by train sign): ' + ', '.join(f"{c} {(lambda s: roc_auc_score(te.DD, s*te[c]))(np.sign(spearmanr(tr[c], tr.DD)[0]) or 1):.2f}" for c in FE + HAR))
print('\n== R: forward index returns, Spearman IC on non-overlapping samples train | test [test t]')
SG = {'THRUST': 1, 'dB5': 1, 'AR': -1, 'CORR20': -1}
for tgt, step in (('S5', 5), ('S20', 20), ('Q5', 5), ('Q20', 20), ('NQ1', 1)):
    Z = D.dropna(subset=[tgt]).iloc[::step]; out = []
    for c in FE:
        a = spearmanr(Z[Z.split == 'train'][c], Z[Z.split == 'train'][tgt], nan_policy='omit')[0]; zt = Z[Z.split == 'test'].dropna(subset=[c]); b = spearmanr(zt[c], zt[tgt])[0]; tt = b * np.sqrt(len(zt) - 2) / np.sqrt(1 - b ** 2)
        flag = ('*' if (np.sign(a) == np.sign(b) and abs(tt) >= 3) else '') + ('d' if c in SG and np.sign(b) == SG[c] else '')
        out.append(f'{c} {a:+.2f}|{b:+.2f}[{tt:+.1f}]{flag}')
    print(f'  {tgt}: ' + '  '.join(out))
print('\n== S: sector rotation (every 20 sessions): sector fwd 20d EW return minus all-stock EW vs sector breadth change over prior 20d')
SR = {}
for s in SB.columns:
    cols = secs.index[secs == s]; SR[s] = RET[cols].where(alive[cols]).mean(1)
SR = pd.DataFrame(SR); ALL = RET.where(alive).mean(1); fwd = (np.log1p(SR).rolling(20).sum().shift(-20)).sub(np.log1p(ALL).rolling(20).sum().shift(-20), axis=0)
dSB = SB - SB.shift(20); rows = []
for d in idx[260::20]:
    if d < pd.Timestamp('2018-01-01'): continue
    x, y = dSB.loc[d], fwd.loc[d]; ok = x.notna() & y.notna()
    if ok.sum() >= 5: rows.append((d, spearmanr(x[ok], y[ok])[0], spearmanr(SB.loc[d][ok], y[ok])[0]))
S_ = pd.DataFrame(rows, columns=['d', 'ic_chg', 'ic_lvl']).set_index('d'); yr = S_.index.year; S_['split'] = np.where((yr >= 2019) & (yr <= 2021), 'train', 'test')
for c in ('ic_chg', 'ic_lvl'):
    print(f'  {c}: ' + ' | '.join(f"{sp} mean IC {S_[S_.split==sp][c].mean():+.3f} [t {S_[S_.split==sp][c].mean()/S_[S_.split==sp][c].std()*np.sqrt((S_.split==sp).sum()):+.1f}] n {(S_.split==sp).sum()}" for sp in ('train', 'test')))
print('\n== C: ripple/contagion: P(bear stock flips bull within 5d) by tercile of its sector breadth change t-5..t (excl. itself)')
fut = (REG.shift(-1) == 1) | (REG.shift(-2) == 1) | (REG.shift(-3) == 1) | (REG.shift(-4) == 1) | (REG.shift(-5) == 1)
rows = []
for s in SB.columns:
    cols = secs.index[secs == s]; b_ = bull[cols].astype(float); a_ = alive[cols].astype(float); n_ = a_.sum(1); bs = b_.sum(1)
    ex = ((bs.values[:, None] - b_.values) / (n_.values[:, None] - a_.values).clip(1)); ex = pd.DataFrame(ex, index=idx, columns=cols); dex = ex - ex.shift(5)
    st_ = REG[cols]; m = (st_ == -1) & alive[cols]
    for d in idx[260::3]:
        mm = m.loc[d]
        if mm.sum() == 0: continue
        cc = mm.index[mm]; rows.append(pd.DataFrame(dict(d=d, sec=s, x=dex.loc[d, cc].values, y=fut.loc[d, cc].values.astype(float))))
C = pd.concat(rows); C = C.dropna(); C = C[C.d < idx[-6]]; yr = C.d.dt.year; C['split'] = np.where((yr >= 2019) & (yr <= 2021), 'train', 'test'); C['mon'] = C.d.dt.to_period('M')
q = C[C.split == 'train'].x.quantile([1 / 3, 2 / 3]).values
for sp in ('train', 'test'):
    z = C[C.split == sp]; hi = z[z.x >= q[1]]; lo = z[z.x <= q[0]]; dlt = hi.y.mean() - lo.y.mean()
    g = pd.concat([hi.assign(s=1), lo.assign(s=-1)]).groupby('mon').apply(lambda x: x[x.s == 1].y.mean() - x[x.s == -1].y.mean()); tt = g.mean() / (g.std() / np.sqrt(len(g)))
    print(f'  {sp}: P(flip bull 5d) peers rising {hi.y.mean()*100:.1f}% vs falling {lo.y.mean()*100:.1f}% (base {z.y.mean()*100:.1f}%), ratio {hi.y.mean()/lo.y.mean():.2f}, month t {tt:+.1f}, n {len(z)}')
print('  by era: ' + ' '.join(f"{e} {(lambda z: z[z.x>=q[1]].y.mean()/z[z.x<=q[0]].y.mean())(C[C.d.dt.year.isin(ys)]):.2f}" for e, ys in (('18', [2018]), ('19-21', [2019, 2020, 2021]), ('22-23', [2022, 2023]), ('24-26', [2024, 2025, 2026]))))
