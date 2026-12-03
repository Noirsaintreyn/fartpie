"""Report 604 (Dec 2 2026): ANCHORED VWAP / EMA from swing highs and lows as an entry-context filter on the prop legs (RA, M1, R1, RULES, V15a). DECLARED BEFORE RESULTS.
Mechanism: AVWAP anchored at a swing low = average cost of everyone who bought since that low. Long entry ABOVE it = the marginal buyers are in profit, the level is support / trend intact; BELOW it = recent buyers underwater, supply overhead. Shorts mirror off the last swing high. An EMA started at the pivot is the same idea with recency weighting.
Anchors (no look-ahead): 5m fractal pivots, k=12 bars each side (1h), a pivot is usable only after k bars have closed. Anchor for a long = last confirmed swing LOW, for a short = last confirmed swing HIGH; AVWAP uses typical price*volume from the pivot bar to the last completed bar before entry. EMA(span 20 bars) seeded at the pivot close. Also ANCHOR-SESSION: the same but anchored at the RTH session low/high so far (long/short).
Feature D = dr*(last close - anchor line)/ATR14(5m, last 14 completed bars... daily-scaled: ADR-style = mean 5m range*sqrt(78)). Signed so D>0 means price is on the trade's side of the cost basis.
H1 (primary): top third of D beats bottom third (terciles cut on TRAIN 2019-21 only). H2: stretched (D >= +2 ATR) is worse than 0<D<2 (mean reversion to the cost basis). Both read pooled and per leg, by era 2018 | 2019-21 | 2022-23 | 2024+.
Bar (repo's): per leg n>=30 per era, same sign both eras, |t|>=2 both. 4 anchors x 2 hypotheses = 8 pooled looks: a lone t~2 is chance.
"""
import pandas as pd, numpy as np, pickle
SC='/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
m5=pd.read_parquet('/home/claude/nqdrive/nq5_drive_et_ext.parquet').set_index('dt').sort_index(); m5=m5[~m5.index.duplicated()]
H=m5.high.values; L=m5.low.values; C=m5.close.values; V=m5.volume.values.astype(float); TP=(H+L+C)/3; N=len(m5); idx=m5.index; K=12
rng=pd.Series(H-L,index=idx).rolling(14).mean().values*np.sqrt(78)   # ADR-ish scale
# confirmed pivots: bar i is a swing low if L[i]==min(L[i-K:i+K+1]); known at i+K
sl=pd.Series(L).rolling(2*K+1,center=True).min().values; sh=pd.Series(H).rolling(2*K+1,center=True).max().values
isl=np.where(L==sl)[0]; ish=np.where(H==sh)[0]
cp=np.cumsum(TP*V); cv=np.cumsum(V)
day=idx.normalize()
def feat(k,dr):     # k = index of first bar at/after entry; completed bars are < k
    j=k-1
    if j<K*3 or np.isnan(rng[j]): return (np.nan,)*4
    P=ish if dr==-1 else isl
    p=P[np.searchsorted(P,j-K,side='right')-1] if np.searchsorted(P,j-K,side='right')>0 else None   # pivot confirmed: p+K<=j
    if p is None or j-p>780: return (np.nan,)*4
    vw=(cp[j]-cp[p-1])/max(cv[j]-cv[p-1],1)
    e=C[p]; a=2/21
    for i in range(p+1,j+1): e=a*C[i]+(1-a)*e
    # session anchor: RTH low/high so far today (09:30+)
    d0=day[j]; s=idx.searchsorted(d0+pd.Timedelta(hours=9,minutes=30))
    if s>j: sv=np.nan
    else:
        seg=slice(s,j+1); q=(s+int(np.argmax(H[seg]))) if dr==-1 else (s+int(np.argmin(L[seg])))
        sv=(cp[j]-cp[q-1])/max(cv[j]-cv[q-1],1)
    cs=(C[j]-sv)*dr/rng[j] if not np.isnan(sv) else np.nan
    return ((C[j]-vw)*dr/rng[j],(C[j]-e)*dr/rng[j],cs,(C[j]-(sv if False else e))*0)
OUT,NAMES=pickle.load(open(SC+'s6.pkl','rb')); LD=pickle.load(open(SC+'ext/leg_dir.pkl','rb')); T=[]
for (t,u,y),n in zip(OUT['V2'],NAMES):
    if n in ('ON+','ON-'): continue
    t=t.copy(); t['d']=pd.to_datetime(t.day).dt.normalize()
    if 'dir' in t.columns: t['dr']=t['dir']
    else: s_=LD[n]; t['dr']=[s_.get((a,m_),0) for a,m_ in zip(t.d,t.m)]
    t=t[t.dr!=0]; t['leg']=n; T.append(t[['leg','d','m','dr','pts']])
T=pd.concat(T,ignore_index=True); T=T[T.m>=575].copy(); T['E']=T.d+pd.to_timedelta(T.m,unit='m'); print('trades',len(T),T.groupby('leg').size().to_dict())
rows=[]
for _,r in T.iterrows():
    k=idx.searchsorted(r.E)
    if k>=N or idx[k]-r.E>pd.Timedelta(minutes=10): rows.append((np.nan,)*4); continue
    rows.append(feat(k,int(r.dr)))
T[['AV','AE','AS','_x']]=pd.DataFrame(rows,index=T.index); T=T.dropna(subset=['AV']).copy()
T['yr']=T.d.dt.year; T['A']=T.yr<2022; T['era']=np.where(T.yr==2018,'2018',np.where(T.yr<=2021,'19-21',np.where(T.yr<=2023,'22-23','24+')))
tt=lambda s:(s.mean()/(s.std()/np.sqrt(len(s)))) if len(s)>2 and s.std()>0 else np.nan
def wt(a,b): return (a.mean()-b.mean())/np.sqrt(a.var()/len(a)+b.var()/len(b)) if len(a)>2 and len(b)>2 else np.nan
print('rows',len(T),'| D quantiles',T[['AV','AE','AS']].describe().loc[['25%','50%','75%']].round(2).to_dict())
tr=T[(T.yr>=2019)&(T.yr<=2021)]
for f,lab in (('AV','AVWAP from last swing'),('AE','EMA20 from last swing'),('AS','AVWAP from session extreme')):
    q=tr[f].quantile([1/3,2/3]).values; hi=T[T[f]>=q[1]]; lo=T[T[f]<=q[0]]; ms=T[(T[f]>=0)&(T[f]<2)]; st=T[T[f]>=2]
    print(f'\n== {lab}: cuts(train terciles) {q.round(2)}')
    print(f'  H1 POOLED top vs bottom third: n {len(hi)}|{len(lo)}  mean {hi.pts.mean():+.2f} vs {lo.pts.mean():+.2f}  welch t {wt(hi.pts,lo.pts):+.2f}')
    print('   by era (top | bottom, n):  '+'  '.join(f'{e}: {hi[hi.era==e].pts.mean():+.1f} ({(hi.era==e).sum()}) | {lo[lo.era==e].pts.mean():+.1f} ({(lo.era==e).sum()})' for e in ('2018','19-21','22-23','24+')))
    print(f'  H2 POOLED stretched>=2 vs 0..2: n {len(st)}|{len(ms)}  mean {st.pts.mean():+.2f} vs {ms.pts.mean():+.2f}  welch t {wt(st.pts,ms.pts):+.2f}; below-anchor (D<0) n {(T[f]<0).sum()} mean {T[T[f]<0].pts.mean():+.2f}')
    for leg,g in T.groupby('leg'):
        h=g[g[f]>=q[1]]; l=g[g[f]<=q[0]]
        out=[]
        for e,m in (('A',g.A),('B',~g.A)):
            a=h[m.loc[h.index]].pts; b=l[m.loc[l.index]].pts; out.append(f'{e}: {a.mean():+.1f}({len(a)}) vs {b.mean():+.1f}({len(b)}) t {wt(a,b):+.1f}')
        print(f'   {leg:6} '+'  |  '.join(out))
