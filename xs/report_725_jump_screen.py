"""Report 725 (declared in IDEOLOGY.md 725): jump / shock modelling screen - 8 families x 3 universes, direction and terciles from 2019-21, tested on 2018 + 2022-26.
Run from the repo root."""
import os, sys, glob, numpy as np, pandas as pd, warnings
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import UP, clean, bars15
from report_713_dealer_learner import dealer_series, naive

PI2 = np.pi / 2
FEATS = ['NJ60', 'UPJ60', 'RV22', 'BV22', 'RJ22', 'RJ32', 'C5', 'C22', 'J5', 'J22', 'JCLUST', 'MKTJ20', 'JBR1', 'JBR5', 'SJ22',
         'NJUP10', 'NJDN10', 'XJUP10', 'XJDN10', 'JBETA', 'DBETA', 'JBR', 'SKZ', 'VTS', 'VVIXZ']
FAM = dict(NJ60='F1 jump-diffusion', UPJ60='F1 jump-diffusion', RV22='F2 realised', BV22='F2 realised', RJ22='F2 realised', RJ32='F2 realised (intraday)', C5='F3 HAR-CJ', C22='F3 HAR-CJ',
           J5='F3 HAR-CJ', J22='F3 HAR-CJ', JCLUST='F4 excitation', MKTJ20='F4 excitation', JBR1='F4 excitation', JBR5='F4 excitation', SJ22='F5 semivariance', NJUP10='F6 news jumps',
           NJDN10='F6 news jumps', XJUP10='F6 no-news jumps', XJDN10='F6 no-news jumps', JBETA='F7 jump beta', DBETA='F7 jump beta', JBR='F7 jump beta', SKZ='F8 option-implied', VTS='F8 option-implied', VVIXZ='F8 option-implied')

def roll(a, w): return pd.Series(a).rolling(w).mean().values
def rsum(a, w): return pd.Series(a).rolling(w).sum().values

def daily_feats(q, earn, spy_r, spy_jump):
    c = q.close.values.astype(float); r = np.r_[np.nan, np.diff(np.log(c))]; ar = np.abs(r); bp = ar * np.r_[np.nan, ar[:-1]]
    sig = np.sqrt(PI2 * pd.Series(bp).rolling(22).mean().shift(1).values); jump = (ar > 3 * sig) & np.isfinite(sig); up = jump & (r > 0); dn = jump & (r < 0)
    nj60 = rsum(jump.astype(float), 60); rv22 = np.sqrt(252 * roll(r ** 2, 22)); bv22 = np.sqrt(252 * PI2 * roll(bp, 22))
    m5, b5, m22, b22 = roll(r ** 2, 5), PI2 * roll(bp, 5), roll(r ** 2, 22), PI2 * roll(bp, 22)
    pos = np.where(r > 0, r ** 2, 0.0); neg = np.where(r < 0, r ** 2, 0.0)
    E = np.zeros(len(c), bool); E[list(earn)] = True
    f = dict(NJ60=nj60, UPJ60=np.where(nj60 > 0, rsum(up.astype(float), 60) / np.maximum(nj60, 1), np.nan), RV22=rv22, BV22=bv22, RJ22=np.maximum(rv22 ** 2 - bv22 ** 2, 0) / rv22 ** 2,
             C5=np.sqrt(252 * b5), C22=np.sqrt(252 * b22), J5=np.sqrt(252 * np.maximum(m5 - b5, 0)), J22=np.sqrt(252 * np.maximum(m22 - b22, 0)),
             JCLUST=rsum(jump.astype(float), 5) / np.maximum(nj60 / 12, 1 / 12), SJ22=(rsum(pos, 22) - rsum(neg, 22)) / rsum(r ** 2, 22),
             NJUP10=rsum((up & E).astype(float), 10) > 0, NJDN10=rsum((dn & E).astype(float), 10) > 0, XJUP10=rsum((up & ~E).astype(float), 10) > 0, XJDN10=rsum((dn & ~E).astype(float), 10) > 0)
    F = pd.DataFrame(f, index=q.index).astype(float); F['_jump'] = jump.astype(float)
    sr = spy_r.reindex(q.index).values; sj = spy_jump.reindex(q.index).fillna(False).values; jb, db = np.full(len(c), np.nan), np.full(len(c), np.nan); month = q.index.to_period('M')
    for m in month.unique():
        k = np.searchsorted(q.index.values, q.index[month == m][0].to_datetime64()); a = max(0, k - 504); x, y, j = sr[a:k], r[a:k], sj[a:k]; ok = np.isfinite(x) & np.isfinite(y)
        sel = month == m
        if (ok & j).sum() >= 8: jb[sel] = np.cov(x[ok & j], y[ok & j])[0, 1] / np.var(x[ok & j], ddof=1)
        if (ok & ~j).sum() >= 100: db[sel] = np.cov(x[ok & ~j], y[ok & ~j])[0, 1] / np.var(x[ok & ~j], ddof=1)
    F['JBETA'], F['DBETA'] = jb, db; F['JBR'] = F.JBETA - F.DBETA; return F

def screen(D, f, label):
    D = D[D[f].notna()].copy(); tr = D.y_.between(2019, 2021); te = ~tr
    if tr.sum() < 200 or te.sum() < 200: return None
    if D[f].nunique() <= 2: D['G'] = np.where(D[f] > 0, 'T', 'B')
    else:
        D['G'] = 'M'
        for k, g in D.groupby('grp'):
            lo, hi = g.loc[g.y_.between(2019, 2021), f].quantile([1 / 3, 2 / 3]).values; D.loc[g.index, 'G'] = np.where(g[f] >= hi, 'T', np.where(g[f] <= lo, 'B', 'M'))
    X = D[D.G != 'M']; a = X[X.y_.between(2019, 2021)]
    dtr = a[a.G == 'T'].RUN.mean() - a[a.G == 'B'].RUN.mean(); sgn = 1 if (dtr > 0 or (dtr == 0 and a[a.G == 'T'].net.mean() >= a[a.G == 'B'].net.mean())) else -1
    b = X[~X.y_.between(2019, 2021)].copy(); b['g'] = ((b.G == 'T') if sgn > 0 else (b.G == 'B')).astype(float)
    if b.g.nunique() < 2: return None
    dr = b[b.g == 1].RUN.mean() - b[b.g == 0].RUN.mean(); dn_ = b[b.g == 1].net.mean() - b[b.g == 0].net.mean()
    t = smf.ols('RUN ~ g', b).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(b.mon)[0]}).tvalues['g']
    eras = [(n, b[b.y_.between(x, y)]) for n, (x, y) in (('2018', (2018, 2018)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))]
    ed = [(n, z[z.g == 1].RUN.mean() - z[z.g == 0].RUN.mean()) for n, z in eras if min((z.g == 1).sum(), (z.g == 0).sum()) >= 30]
    need = 2 if len(ed) == 3 else len(ed); pos = sum(v > 0 for _, v in ed)
    lead = dr > 0 and t >= 2 and dn_ > 0 and pos >= need and len(ed) >= 2
    return dict(univ=label, feat=f, fam=FAM[f], dir='high' if sgn > 0 else 'low', train_run=dtr * sgn, test_run=dr, t=t, test_net=dn_, eras=' '.join(f"{n} {v:+.1%}" for n, v in ed), pos=f"{pos}/{len(ed)}",
                verdict='STRONG' if lead and t >= 3.2 else ('LEAD' if lead else 'fail'), n=len(b))

if __name__ == '__main__':
    RAW = pd.read_pickle(SP + 'daily660.pkl'); E = pd.read_pickle(SP + 'earn690.pkl'); E['acc'] = pd.to_datetime(E.acc, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    U1 = pd.read_pickle(SP + 'e705.pkl')[['tk', 't', 'net']].copy(); U1['t'] = naive(U1.t); U1['grp'] = 'D'
    D2 = pd.read_pickle(SP + 't713A.pkl')['T']; U2 = D2[['tk', 'entry', 'ret', 'var']].rename(columns={'entry': 't', 'ret': 'net', 'var': 'grp'}).copy()
    U3 = pd.read_pickle(SP + 'a720.pkl')[['tk', 'tf', 't', 'net']].rename(columns={'tf': 'grp'}).copy()
    spy = clean(RAW['SPY']); sr = np.log(spy.close).diff(); sbp = sr.abs() * sr.abs().shift(1); ssig = np.sqrt(PI2 * sbp.rolling(22).mean().shift(1)); sjump = sr.abs() > 2.5 * ssig
    names = sorted(set(U1.tk) | set(U2.tk) | set(U3.tk)); DF = {}
    for tk in names:
        if tk not in RAW: continue
        q = clean(RAW[tk]); ix = q.index; a = E[E.tk == tk].acc; earn = set()
        if len(a):
            day = a.dt.normalize().values; late = ((a.dt.hour * 60 + a.dt.minute) >= 960).values
            rx = np.where(late, np.searchsorted(ix.values, day, side='right'), np.searchsorted(ix.values, day, side='left')); earn = set(rx[rx < len(ix)])
        DF[tk] = daily_feats(q, earn, sr, sjump)
    print(f"725: daily jump features for {len(DF)} names", flush=True)
    JB = pd.DataFrame({tk: F['_jump'] for tk, F in DF.items() if tk in set(U1.tk)}); jbr1 = JB.mean(axis=1); jbr5 = jbr1.rolling(5).mean(); mktj20 = sjump.astype(float).rolling(20).sum()
    mk, own = dealer_series(spy.close)
    RJ = {}
    for f in sorted(glob.glob(UP + 'lse_ohlcv_cache/*_15m_*.parquet')):
        tk = os.path.basename(f).split('_15m_')[0]; H = bars15(f); RJ[tk] = (H.index + pd.Timedelta(minutes=15)).values, np.log(H.close.values)
    for U, lab in ((U1, 'U1 daily S&P'), (U2, 'U2 live screener'), (U3, 'U3 54-name intraday')):
        d = U.t.dt.normalize().values; rows = np.full((len(U), len(FEATS)), np.nan)
        for tk, g in U.groupby('tk'):
            if tk not in DF: continue
            F = DF[tk]; k = F.index.searchsorted(g.t.dt.normalize().values) - 1; ok = k >= 0; pos_ = np.where(U.index.isin(g.index))[0]
            for j, f in enumerate(FEATS):
                if f in F: rows[pos_[ok], j] = F[f].values[k[ok]]
            if tk in RJ:
                end, lc = RJ[tk]; kk = np.searchsorted(end, g.t.values, side='right') - 1
                for p_, k_ in zip(pos_, kk):
                    if k_ >= 33:
                        rr = np.diff(lc[k_ - 32:k_ + 1]); rv = (rr ** 2).sum(); bv = PI2 * (np.abs(rr[1:]) * np.abs(rr[:-1])).sum(); rows[p_, FEATS.index('RJ32')] = max(rv - bv, 0) / rv if rv > 0 else np.nan
            if tk in own and 'OWN_SKZ' in own[tk]: s = own[tk]['OWN_SKZ']; kk = s.index.searchsorted(g.t.dt.normalize().values) - 1; rows[pos_[kk >= 0], FEATS.index('SKZ')] = s.values[kk[kk >= 0]]
        for f, s in (('MKTJ20', mktj20), ('JBR1', jbr1), ('JBR5', jbr5), ('VTS', mk['VTS']), ('VVIXZ', mk['VVIXZ'])):
            kk = s.index.searchsorted(d) - 1; rows[kk >= 0, FEATS.index(f)] = s.values[kk[kk >= 0]]
        U[FEATS] = rows; U['y_'] = U.t.dt.year; U['mon'] = U.t.dt.strftime('%Y-%m')
        U['RUN'] = 0
        for k, g in U.groupby('grp'): U.loc[g.index, 'RUN'] = (g.net >= g[g.y_.between(2019, 2021)].net.quantile(.9)).astype(int)
        print(f"  {lab}: {len(U)} flips; coverage " + ', '.join(f"{f} {U[f].notna().mean():.0%}" for f in ('NJ60', 'RJ32', 'JBETA', 'SKZ')), flush=True)
    res = []
    for U, lab in ((U1, 'U1'), (U2, 'U2'), (U3, 'U3')):
        for f in FEATS:
            r = screen(U, f, lab)
            if r: res.append(r)
    R = pd.DataFrame(res); pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
    print('\nSCREEN (direction from 2019-21; test = 2018 + 2022-26; runner-rate diff of the chosen tercile vs the opposite; month-clustered t)')
    for lab in ('U1', 'U2', 'U3'):
        print(f"\n{lab}")
        for r in R[R.univ == lab].itertuples():
            print(f"  {r.feat:7s} {r.fam:22s} {r.dir:4s} | train {r.train_run:+.1%} | TEST runner {r.test_run:+.1%} (t {r.t:+.1f}) net {r.test_net:+.2%} | eras {r.eras} ({r.pos}) | n {r.n} -> {r.verdict}")
    print('\nLEADS / STRONG:'); print(R[R.verdict != 'fail'][['univ', 'feat', 'fam', 'dir', 'test_run', 't', 'test_net', 'eras', 'verdict']].to_string(index=False) if (R.verdict != 'fail').any() else '  none')
    R.to_csv('xs/report_725_screen.csv', index=False)
    for U, lab in ((U1, 'U1'), (U2, 'U2'), (U3, 'U3')): U.to_pickle(SP + f'u725_{lab}.pkl')
