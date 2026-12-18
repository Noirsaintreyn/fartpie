import pandas as pd, numpy as np
d=pd.read_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/daily660.pkl')['SPY']
c=d['close']; r=c.pct_change()
sma=c.rolling(200).mean(); hi=c.rolling(60).max()
idx=c.index
# third Fridays (OPEX), shift to prior trading day if holiday
ev=[]
for y in range(2017,2027):
    for m in range(1,13):
        fr=pd.date_range(f'{y}-{m:02d}-01',periods=31,freq='D'); fr=fr[(fr.month==m)&(fr.weekday==4)]
        if len(fr)<3: continue
        t=fr[2]; pos=idx.searchsorted(t,side='right')-1
        if pos<1 or idx[pos]<t-pd.Timedelta(days=3) or pos+10>=len(idx): continue
        th=pos-1
        stress=(c.iloc[th]<sma.iloc[th]) and (c.iloc[th]<=0.95*hi.iloc[th])
        f5=c.iloc[pos+5]/c.iloc[pos]-1; f10=c.iloc[pos+10]/c.iloc[pos]-1
        vb=r.iloc[pos-4:pos+1].std(); va=r.iloc[pos+1:pos+6].std()
        ev.append(dict(date=idx[pos].date(),y=y,m=m,stress=stress,f5=f5*100,f10=f10*100,vb=vb*100,va=va*100,ddhi=(c.iloc[th]/hi.iloc[th]-1)*100))
E=pd.DataFrame(ev)
E['era']=pd.cut(E.y,[2016,2021,2023,2026],labels=['17-21','22-23','24-26'])
def summ(g):
    return pd.Series(dict(n=len(g),f5=g.f5.mean(),hit5=(g.f5>0).mean()*100,f10=g.f10.mean(),hit10=(g.f10>0).mean()*100,
                          vol_before=g.vb.mean(),vol_after=g.va.mean(),vol_chg=(g.va/g.vb-1).median()*100))
pd.set_option('display.width',200); pd.set_option('display.float_format',lambda x:f'{x:.2f}')
print('ALL'); print(E.groupby('stress').apply(summ))
print('\nBY ERA'); print(E.groupby(['era','stress'],observed=True).apply(summ))
print('\nSTRESS events'); print(E[E.stress][['date','ddhi','f5','f10','vb','va']].to_string(index=False))
print('\nDECEMBERS'); print(E[E.m==12][['date','stress','ddhi','f5','f10','vb','va']].to_string(index=False))
