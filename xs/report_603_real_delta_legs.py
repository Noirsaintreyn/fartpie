"""Report 603 (Dec 2 2026): REAL aggressor delta (Rey's MNQ TBBO, mnq_orderflow_1min.parquet, 2024-12-18..2025-11-17) on the prop legs. DECLARED BEFORE RESULTS.
Q1 PROXY VALIDITY: corr of the 1m bar-delta proxy vol*(2*CLV-1) with real signed delta (sign fixed: file's signed_vol negated). Hypothesis: corr ~0.5-0.7 (modest), so 602's null is weak evidence.
Q2 Same FLOW / EXH / ABS definitions as 602, same hypotheses (FLOW top>bottom, EXH worse, ABS better), real delta in place of the proxy, on leg trades inside the window only. MNQ volume is ~NQ-size-comparable proxy; entries are NQ points.
POWER: one year, ~a few hundred pooled entries, no era split possible. Directional check only: report pooled mean pts flagged vs rest with t; also the proxy on the SAME trades for like-for-like. Bar for any claim: none can be met; this only says whether the 602 null survives.
"""
import pandas as pd, numpy as np, pickle
SC='/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
m1=pd.read_csv('/home/claude/nqdrive/NQ_1m_RTH.csv',parse_dates=['timestamp']).set_index('timestamp').sort_index(); m1=m1[~m1.index.duplicated()]
# the 1m CSV clock is Central European time (matches the ET 5m file at a constant -6h except DST-gap weeks): convert properly
m1.index=m1.index.tz_localize('Europe/Berlin',ambiguous='NaT',nonexistent='NaT'); m1=m1[m1.index.notna()]; m1.index=m1.index.tz_convert('America/New_York').tz_localize(None); m1=m1[~m1.index.duplicated()].sort_index()
clv=((m1.close-m1.low)/(m1.high-m1.low).replace(0,np.nan)).fillna(.5); m1['dl']=m1.volume*(2*clv-1)
OF=pd.read_parquet('/mnt/user-data/uploads/fartpie/mnq_orderflow_1min.parquet'); OF.index=pd.to_datetime(OF.datetime,utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None); OF=OF[~OF.index.duplicated()]; rs=-OF.signed_vol.reindex(m1.index)
m1['rl']=rs; _j=m1.dropna(subset=['rl']); print('Q1 corr proxy vs real 1m:',round(_j.dl.corr(_j.rl),3),'n',len(_j),' 5m:',round(_j.dl.resample('5min').sum().corr(_j.rl.resample('5min').sum()),3),' 15m:',round(_j.dl.resample('15min').sum().corr(_j.rl.resample('15min').sum()),3))
m5=pd.read_parquet('/home/claude/nqdrive/nq5_drive_et_ext.parquet').set_index('dt'); x=m1.resample('5min',label='left',closed='left').close.last().dropna(); j=x.index.intersection(m5.index); print('1m->5m close match with the ET 5m file:',round((x.loc[j]-m5.close.loc[j]).abs().lt(.01).mean(),3),'over',len(j),'bars')
OUT,NAMES=pickle.load(open(SC+'s6.pkl','rb')); LD=pickle.load(open(SC+'ext/leg_dir.pkl','rb')); T=[]
for (t,u,y),n in zip(OUT['V2'],NAMES):
    if n in ('ON+','ON-'): continue
    t=t.copy(); t['d']=pd.to_datetime(t.day).dt.normalize()
    if 'dir' in t.columns: t['dr']=t['dir']
    else: s_=LD[n]; t['dr']=[s_.get((a,m_),0) for a,m_ in zip(t.d,t.m)]
    t=t[t.dr!=0]; t['leg']=n; T.append(t[['leg','d','m','dr','pts']])
T=pd.concat(T,ignore_index=True); T=T[T.m>=575].copy(); T['E']=T.d+pd.to_timedelta(T.m,unit='m'); print('trades',len(T),T.groupby('leg').size().to_dict())
idx=m1.index; V=m1.volume.values; import os; MODE=os.environ.get('MODE','real'); DL=(m1.rl.values if MODE=='real' else np.where(m1.rl.notna(),m1.dl,np.nan)); print('MODE',MODE); H=m1.high.values; L=m1.low.values; rows=[]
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
