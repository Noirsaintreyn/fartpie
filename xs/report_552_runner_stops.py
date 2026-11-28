"""Report 552 (Nov 28 2026): Rey: PGEN's Jul 2025 runner could have had a stop at 1.45 right after the flip (~3% below entry) and never been stopped. How many runners survive a tight stop, and what does it cost on the other flips? DECLARED BEFORE RESULTS. Stops are in ADDITION to the daily vector exit (which is already the stop at the vector level): fixed % below the flip-day close (3, 5, 8, 10, 15, 20%) and the flip-day LOW. A stop triggers if any later low before the vector exit is <= stop (fills at the stop price, no slippage: optimistic). Reported: share of runners (peak >= +100%) NOT stopped, share of all flips stopped, mean and median return, by era 2019-21 | 2022+. Prior result: report 75-76 found bottom cuts / hard stops not worth adopting on the daily set. Cost of entry: flip-day close (not next open)."""
import sys, pandas as pd, numpy as np; sys.path.insert(0,'xs'); from vector_pine import run_state_machine
f=pd.read_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/flips517.pkl'); f['d']=pd.to_datetime(f.d); D=pd.read_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/wide_daily_ohlcv.pkl'); rows=[]
for tk,g in f.groupby('tk'):
    q=D.get(tk)
    if q is None: continue
    q=q.dropna(subset=['close']).copy(); q.index=pd.DatetimeIndex(q.index).astype('datetime64[ns]')
    try: reg,lev,atr,fl=run_state_machine(q.assign(datetime=q.index))
    except Exception: continue
    c,lo=q.close.values,q.low.values; pos={d:i for i,d in enumerate(q.index)}
    for _,r in g.iterrows():
        i=pos.get(r.d)
        if i is None: continue
        j=next((jj for ii,dd in fl if ii>i for jj in [ii] if dd==-1),None)
        if j is None: continue
        mn=lo[i+1:j+1].min() if j>i else c[i]; rows.append(dict(tk=tk,d=r.d,yr=r.d.year,e=c[i],low0=lo[i],mn=mn,r=c[j]/c[i]-1,peak=r.PEAK))
X=pd.DataFrame(rows); X['run']=(X.peak>=1).astype(int); X['mae']=X.mn/X.e-1; trm=X.yr.between(2019,2021); tem=X.yr>=2022
print('flips',len(X),'runners',int(X.run.sum()),'| runner MAE (lowest low after entry, before exit): median',f"{X[X.run==1].mae.median():.1%}",'p25',f"{X[X.run==1].mae.quantile(.25):.1%}",'| non-runner median',f"{X[X.run==0].mae.median():.1%}")
def stop(s_level): # fraction stop below entry, or 'low0'
    sp=X.e*(1-s_level) if not isinstance(s_level,str) else X.low0
    hit=X.mn<=sp; rr=np.where(hit,sp/X.e-1,X.r); return hit.values,rr
print('stop                 | runners survive 19-21 | 22+    | flips stopped 19-21 | 22+ | mean r 19-21 | 22+   | median r 19-21 | 22+')
for lab,s in (('none (vector only)',0.0),('3%',.03),('5%',.05),('8%',.08),('10%',.10),('15%',.15),('20%',.20),('flip-day low','low0')):
    if s==0.0: hit=np.zeros(len(X),bool); rr=X.r.values
    else: hit,rr=stop(s)
    o=[]
    for mk in (trm,tem):
        o.append((1-hit[(mk&(X.run==1)).values].mean(), hit[mk.values].mean(), rr[mk.values].mean(), np.median(rr[mk.values])))
    print(f'{lab:20} | {o[0][0]:6.0%} | {o[1][0]:6.0%} | {o[0][1]:6.0%} | {o[1][1]:5.0%} | {o[0][2]*100:+6.1f}% | {o[1][2]*100:+5.1f}% | {o[0][3]*100:+5.1f}% | {o[1][3]*100:+5.1f}%')
