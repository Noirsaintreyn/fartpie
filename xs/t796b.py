# 796 control (added after results, info): same STRESS rule on every non-OPEX Friday
import pandas as pd, numpy as np
d=pd.read_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/daily660.pkl')['SPY']
c=d['close']; r=c.pct_change(); sma=c.rolling(200).mean(); hi=c.rolling(60).max(); idx=c.index
rows=[]
for pos in range(201,len(idx)-10):
    t=idx[pos]
    if t.weekday()!=4 or t.year<2017: continue
    opex = 15<=t.day<=21
    th=pos-1
    st=(c.iloc[th]<sma.iloc[th]) and (c.iloc[th]<=0.95*hi.iloc[th])
    rows.append(dict(y=t.year,opex=opex,stress=st,f5=(c.iloc[pos+5]/c.iloc[pos]-1)*100,f10=(c.iloc[pos+10]/c.iloc[pos]-1)*100,
                     vchg=(r.iloc[pos+1:pos+6].std()/r.iloc[pos-4:pos+1].std()-1)*100))
F=pd.DataFrame(rows); F['era']=pd.cut(F.y,[2016,2021,2023,2026],labels=['17-21','22-23','24-26'])
pd.set_option('display.float_format',lambda x:f'{x:.2f}'); pd.set_option('display.width',200)
g=F[F.stress].groupby(['era','opex'],observed=True).agg(n=('f5','size'),f5=('f5','mean'),hit5=('f5',lambda s:(s>0).mean()*100),f10=('f10','mean'),vol_chg_med=('vchg','median'))
print('STRESS Fridays: OPEX vs other Fridays'); print(g)
print(F[F.stress].groupby('opex').agg(n=('f5','size'),f5=('f5','mean'),hit5=('f5',lambda s:(s>0).mean()*100),f10=('f10','mean'),vol_chg_med=('vchg','median')))
