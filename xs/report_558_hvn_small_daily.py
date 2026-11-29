"""Nov 29 2026: does a daily flip sitting at a high-volume node of the prior 60-session profile reach more often? sub-$5 daily flips (flip_history.csv).
HVN = local peak of the smoothed 60-day volume-at-price profile (bars spread over high-low, 2% log bins) above 1.4x the median bin; at HVN = flip close within 1 ATRP*px of it.
Declared: 1 tag, 2 outcomes (reach +50%, mean r); train 2019-21, test 2022+; permutation null over flips of the same era."""
import pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.ndimage import gaussian_filter1d
W=pickle.load(open('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/wide_daily_ohlcv.pkl','rb')); F=pd.read_csv('flip_history.csv',parse_dates=['d']); BW=0.02; rows=[]
for tk,d,px,atrp,peak,r in zip(F.tk,F.d,F.px,F.ATRP,F.PEAK,F.r):
    q=W.get(tk)
    if q is None: continue
    q=q[q.index<d].tail(60)
    if len(q)<40 or (q.low<=0).any(): continue
    lo_i=np.floor(np.log(q.low.values)/BW).astype(int); hi_i=np.floor(np.log(q.high.values)/BW).astype(int); lo=lo_i.min(); s=np.zeros(hi_i.max()-lo+1)
    for a,b,v in zip(lo_i,hi_i,q.volume.values): s[a-lo:b-lo+1]+=v/(b-a+1)
    sm=gaussian_filter1d(s,1.5); nz=sm[sm>0]; thr=1.4*np.median(nz); pk=[np.exp((lo+j+.5)*BW) for j in range(1,len(sm)-1) if sm[j]>sm[j-1] and sm[j]>=sm[j+1] and sm[j]>thr]
    rows.append(dict(tk=tk,d=d,hvn=any(abs(px-x)<=atrp*px for x in pk),r50=peak>=.5,run=peak>=1,r=r))
R=pd.DataFrame(rows); R['era']=np.where(R.d<'2022-01-01','2019-21','2022-26'); print(len(R),'flips with 40+ prior sessions;',R.hvn.mean().round(3),'share at HVN')
rng=np.random.default_rng(5)
for era in ('2019-21','2022-26'):
    b=R[R.era==era]
    for nm,m in (('at HVN',b.hvn),('not at HVN',~b.hvn)):
        g=b[m]
        for col in ('r50','run','r'):
            mu=g[col].mean(); null=np.array([b[col].sample(len(g),random_state=int(x)).mean() for x in rng.integers(0,1e9,400)]); p=(null>=mu).mean() if mu>b[col].mean() else (null<=mu).mean()
            print(f'{era} {nm:<11} n={len(g):4d} {col:<4} {mu:8.3f} (all {b[col].mean():8.3f}) perm p {p:.3f}')
