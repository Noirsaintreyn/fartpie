"""Report 594 (Dec 2 2026): Rey: Fractal-X's creator (Russell). His levels = percentile-of-prior-wave-peaks from the pivot, per instrument, over ~500 days (own history), with 'open' = prior extremes not yet revisited. DECLARED BEFORE RESULTS.
Hypothesis: a name's OWN prior flip peaks (in ATR) predict its next flip's reach better than the pooled sub-$5 ladder, because the wave size/persistence is instrument-specific (mechanism: float, holder base, promoter/dilution cycle repeat). Test: for each test flip (2022+) use only that ticker's flips strictly before d; own survival S_own(x) shrunk to the pooled train(2019-21) S_pool(x) with weight n/(n+m), m in {3,6,12}. Score Brier sum over x in 1,2,3,5,8,13 vs FLAT pooled(train); only rows with n_prior>=2. Also report rank-corr of own median prior PA vs next PA. Keep only if Brier < FLAT on the same rows AND holds in both 2022-23 and 2024+ splits."""
import pandas as pd, numpy as np
S='/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'; f=pd.read_pickle(S+'flips517.pkl'); f['d']=pd.to_datetime(f.d); f=f.dropna(subset=['PEAK','ATRP']).copy(); f['PA']=f.PEAK/f.ATRP; f=f.sort_values('d'); XS=[1,2,3,5,8,13]
tr=f[f.yr.between(2019,2021)]; pool={x:(tr.PA>=x).mean() for x in XS}; rows=[]
for tk,g in f.groupby('tk'):
    g=g.sort_values('d'); pa=g.PA.values; yr=g.yr.values
    for i in range(len(g)):
        if yr[i]<2022 or i<2: continue
        rows.append((tk,yr[i],i,pa[:i],pa[i]))
print(f'test rows with >=2 prior own flips: {len(rows)} of {(f.yr>=2022).sum()}')
def score(m,sel=lambda r:True):
    b=0;n=0
    for tk,y,i,prior,pa in rows:
        if not sel((tk,y)): continue
        k=len(prior)
        for x in XS:
            own=(prior>=x).mean(); p=pool[x] if m is None else (k*own+m*pool[x])/(k+m); b+=(p-(pa>=x))**2
        n+=1
    return b/n
for nm,sel in (('all 2022+',lambda r:True),('2022-23',lambda r:r[1]<=2023),('2024+',lambda r:r[1]>=2024)):
    base=score(None,sel); print(f'{nm}: FLAT {base:.4f}  '+'  '.join(f'm={m}: {score(m,sel):.4f} ({(score(m,sel)/base-1)*100:+.1f}%)' for m in (3,6,12)))
from scipy.stats import spearmanr
a=[(np.median(p),pa) for _,_,_,p,pa in rows]; print('spearman own-median-prior PA vs next PA:',round(spearmanr(*zip(*a))[0],3),'n',len(a))
