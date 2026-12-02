"""Report 602 (Dec 2 2026): Rey: try the order-flow exhaustion / absorption idea (aggressor volume, from his other sessions' E1-E4 scores) on the prop algorithm (saved variant J legs RA, M1, R1, RULES, V15a). DECLARED BEFORE RESULTS.
DATA LIMIT: we have NQ 1m OHLCV only, no bid/ask or tick aggressor volume. Proxy = bar delta: vol*(2*CLV-1), CLV=(close-low)/(high-low) (the standard bar-based delta; correlation with true delta is decent at 1m but it is an approximation: a null here does NOT kill the true-tape version).
All features use ONLY completed 1m bars before the entry minute (no look-ahead), signed by trade direction dr (+1 long / -1 short).
 FLOW = sum(delta, last 15 bars)/sum(volume, last 15) * dr: >0 means the aggressors are with the trade. Hypothesis: positive FLOW = momentum with participation -> better pts (top third vs bottom third by FLOW).
 EXH (exhaustion): in the last 5 bars price made a new 30-bar extreme in the trade direction while 5-bar delta*dr is weaker than the prior 5 bars' (buyers fading as price climbs, his E2/E3). Hypothesis: EXH entries are worse (late, no sponsors).
 ABS (absorption): last-5-bar volume >= 1.5x its 60-bar median, 5-bar range <= its median, and 5-bar delta*dr < 0 (aggressors against the trade are absorbed without moving price, his A2). Hypothesis: ABS entries are better.
Rule (the repo's): per leg n>=30 in both eras, same sign, |t|>=2 both eras (A = 2018-21, B = 2022+); pooled across legs reported by era 2018|2019-21|2022-23|2024+. 3 flags x 6 groups = 18 looks: a single t~2 is expected by chance."""
import pandas as pd, numpy as np, pickle
SC='/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
m1=pd.read_csv('/home/claude/nqdrive/NQ_1m_RTH.csv',parse_dates=['timestamp']).set_index('timestamp').sort_index(); m1=m1[~m1.index.duplicated()]
# the 1m CSV clock is Central European time (matches the ET 5m file at a constant -6h except DST-gap weeks): convert properly
m1.index=m1.index.tz_localize('Europe/Berlin',ambiguous='NaT',nonexistent='NaT'); m1=m1[m1.index.notna()]; m1.index=m1.index.tz_convert('America/New_York').tz_localize(None); m1=m1[~m1.index.duplicated()].sort_index()
clv=((m1.close-m1.low)/(m1.high-m1.low).replace(0,np.nan)).fillna(.5); m1['dl']=m1.volume*(2*clv-1)
m5=pd.read_parquet('/home/claude/nqdrive/nq5_drive_et_ext.parquet').set_index('dt'); x=m1.resample('5min',label='left',closed='left').close.last().dropna(); j=x.index.intersection(m5.index); print('1m->5m close match with the ET 5m file:',round((x.loc[j]-m5.close.loc[j]).abs().lt(.01).mean(),3),'over',len(j),'bars')
OUT,NAMES=pickle.load(open(SC+'s6.pkl','rb')); LD=pickle.load(open(SC+'ext/leg_dir.pkl','rb')); T=[]
for (t,u,y),n in zip(OUT['V2'],NAMES):
    if n in ('ON+','ON-'): continue
    t=t.copy(); t['d']=pd.to_datetime(t.day).dt.normalize()
    if 'dir' in t.columns: t['dr']=t['dir']
    else: s_=LD[n]; t['dr']=[s_.get((a,m_),0) for a,m_ in zip(t.d,t.m)]
    t=t[t.dr!=0]; t['leg']=n; T.append(t[['leg','d','m','dr','pts']])
T=pd.concat(T,ignore_index=True); T=T[T.m>=575].copy(); T['E']=T.d+pd.to_timedelta(T.m,unit='m'); print('trades',len(T),T.groupby('leg').size().to_dict())
idx=m1.index; V=m1.volume.values; DL=m1.dl.values; H=m1.high.values; L=m1.low.values; rows=[]
for _,r in T.iterrows():
    k=idx.searchsorted(r.E)                     # first bar at/after entry; completed bars are [:k]
    if k<100 or idx[k-1]<r.E-pd.Timedelta(minutes=3): rows.append((np.nan,)*3); continue
    dr=r.dr; sl=slice(k-15,k); flow=DL[sl].sum()/max(V[sl].sum(),1)*dr
    last=slice(k-5,k); prev=slice(k-10,k-5); base=slice(k-35,k-5)
    ext=(H[last].max()>=H[base].max()) if dr==1 else (L[last].min()<=L[base].min())
    exh=bool(ext and DL[last].sum()*dr<DL[prev].sum()*dr)
    v5=np.array([V[k-65+i*5:k-60+i*5].sum() for i in range(12)]) if k>=65 else None; r5=np.array([H[k-65+i*5:k-60+i*5].max()-L[k-65+i*5:k-60+i*5].min() for i in range(12)]) if k>=65 else None
    ab=bool(v5 is not None and V[last].sum()>=1.5*np.median(v5) and (H[last].max()-L[last].min())<=np.median(r5) and DL[last].sum()*dr<0)
    rows.append((flow,exh,ab))
T[['FLOW','EXH','ABS']]=pd.DataFrame(rows,index=T.index); T=T.dropna(subset=['FLOW']).copy(); T['EXH']=T.EXH.astype(bool); T['ABS']=T.ABS.astype(bool); T['yr']=T.d.dt.year; T['A']=T.yr<2022
q=T.FLOW.quantile([1/3,2/3]).values; T['FHI']=T.FLOW>=q[1]; T['FLO']=T.FLOW<=q[0]
tt=lambda s:(s.mean()/(s.std()/np.sqrt(len(s)))) if len(s)>2 and s.std()>0 else np.nan
def ln(a,b,lab):
    return f'  {lab:22} n {len(a):4d}|{len(b):4d} mean {a.mean():+6.2f}|{b.mean():+6.2f} win {100*(a>0).mean():3.0f}|{100*(b>0).mean():3.0f}% t {tt(a):+4.1f}|{tt(b):+4.1f}'
print(f'\nrows {len(T)}; flag rates EXH {T.EXH.mean():.0%} ABS {T.ABS.mean():.0%}; FLOW terciles cuts {q.round(3)}')
print('\nPER LEG, flagged vs rest, eras A(2018-21) | B(2022+) as "flagged|rest": mean pts, t')
for leg,g in [('POOLED',T)]+list(T.groupby('leg')):
    print(f' {leg} (n {len(g)}): all A {g[g.A].pts.mean():+.2f} B {g[~g.A].pts.mean():+.2f}')
    for f,lab in (('FHI','FLOW top third vs bottom'),('EXH','EXH exhaustion vs rest'),('ABS','ABS absorption vs rest')):
        for e,gg in (('A',g[g.A]),('B',g[~g.A])):
            a=gg[gg[f]].pts; b=(gg[gg.FLO] if f=='FHI' else gg[~gg[f]]).pts
            print(f'   {lab:26} {e}: n {len(a):3d} vs {len(b):3d}  mean {a.mean():+6.2f} vs {b.mean():+6.2f}  t(a) {tt(a):+4.1f}')
print('\nPOOLED by era (flagged vs comparison), mean pts / n')
T['era']=np.where(T.yr==2018,'2018',np.where(T.yr<=2021,'19-21',np.where(T.yr<=2023,'22-23','24+')))
for f,lab in (('FHI','FLOW top vs bottom'),('EXH','EXH vs rest'),('ABS','ABS vs rest')): print(f' {lab}: '+'  '.join(f'{e}: {g[g[f]].pts.mean():+.2f} (n {int(g[f].sum())}) vs {(g[g.FLO] if f=="FHI" else g[~g[f]]).pts.mean():+.2f}' for e,g in T.groupby('era')))
