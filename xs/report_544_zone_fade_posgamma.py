"""Report 544 (Nov 28 2026): Rey: fade volatility zones that align with POSITIVE gamma. DECLARED BEFORE RESULTS.
Events = report 264 rejection candidates at a new RTH extreme (R^ = HAR+IV forecast). ZONE = share of forecast range spent U in [.8,1.0) (the only mildly mean-reverting zone in 264/266; U>=1 is continuation and excluded). GAMMA = QQQ net_gex sign of the prior day (xs/ext/gex/QQQ.csv, shifted 1 day); POS = net_gex>0 (dealers long gamma: hedging flow dampens moves = pins price, supports fading), NEG = <0. Also POS3 = trailing-252d rank top third.
Exits are signal-based, not time: (a) running session VWAP touch, (b) midpoint of the day's range so far touch; stop = bar extreme +/-1; flat 15:55 only as the session end; entry next 5m open; cost 1 pt. 
Arms: ZONE&POS, ZONE&NEG, ZONE (all), POS outside zone (placebo U<.8), ZONE&POS&V2 absorption. Pass: positive net in both eras, n>=40 per era, test t>=2, beats ZONE&NEG and the placebo. Trials: 5 arms x 2 exits = 10. Eras train 2019-21 | test 2018+2022+.
"""
import numpy as np, pandas as pd, pickle, warnings; warnings.filterwarnings('ignore')
T,_=pickle.load(open('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/vz264.pkl','rb'))
G=pd.read_csv('/home/claude/fartpie/xs/ext/gex/QQQ.csv',parse_dates=['date']).set_index('date').net_gex.sort_index(); G.index=G.index.normalize(); GR=G.rolling(252,min_periods=120).rank(pct=True)
gs=pd.DataFrame(dict(g=G.shift(1),r=GR.shift(1))); T=T.merge(gs,left_on='d',right_index=True,how='left').dropna(subset=['g'])
b=pd.read_parquet('/home/claude/nqdrive/nq5_drive_et.parquet'); b['dt']=pd.to_datetime(b.dt); b=b.set_index('dt').sort_index(); rth=b.between_time('09:30','15:55'); Dd={d:g for d,g in rth.groupby(rth.index.normalize())}
out=[]
for _,e in T.iterrows():
    g=Dd.get(e.d); 
    if g is None: continue
    mm=(g.index.hour*60+g.index.minute).values; ie=np.where(mm==e.em)[0]
    if not len(ie): continue
    ie=ie[0]; o,h,l,c,v=[g[x].values.astype(float) for x in ('open','high','low','close','volume')]; tp=(h+l+c)/3; vw=np.cumsum(tp*v)/np.cumsum(v); en=o[ie]; dr=e.dr; stop=e.A+(1 if dr==-1 else -1); Rs=abs(stop-en); rh=h[:ie].max(); rl=l[:ie].min()
    res={}
    for nm in ('vwap','mid'):
        r=None
        for j in range(ie,len(g)):
            rh=max(rh,h[j]); rl=min(rl,l[j]); tgt=vw[j] if nm=='vwap' else (rh+rl)/2
            if dr==-1:
                if h[j]>=stop: r=-Rs;break
                if j>ie and l[j]<=tgt: r=en-tgt;break
            else:
                if l[j]<=stop: r=-Rs;break
                if j>ie and h[j]>=tgt: r=tgt-en;break
        if r is None: r=(en-c[-1]) if dr==-1 else (c[-1]-en)
        res[nm]=r-1
    out.append(dict(d=e.d,U=e.U,ab=e.ab,g=e.g,r=e.r,vwap=res['vwap'],mid=res['mid']))
X=pd.DataFrame(out); X['yr']=X.d.dt.year; trm=X.yr.between(2019,2021)
def tt(x): x=x.dropna(); return x.mean()/(x.std()/np.sqrt(len(x))) if len(x)>2 and x.std()>0 else np.nan
def cell(m,col):
    o=[]
    for mk in (trm,~trm):
        x=X[m&mk][col]; o.append(f'n{len(x):4d} {x.mean():+6.1f}(t{tt(x):+.1f}) win {(x>0).mean():.0%}' if len(x)>=8 else f'n{len(x):3d} few')
    return ' | '.join(o)
Z=(X.U>=.8)&(X.U<1.0); POS=X.g>0; NEG=X.g<0; hi,lo=X.loc[trm,'r'].quantile([2/3,1/3]); P3=X.r>hi; N3=X.r<=lo
print('events',len(X),'zone',int(Z.sum()),'pos share',round(POS.mean(),2),'| eras train n',int(trm.sum()),'test',int((~trm).sum()))
for col in ('vwap','mid'):
    print('\nexit',col)
    for nm,m in (('ALL events',X.U>-9),('ZONE',Z),('ZONE & POS',Z&POS),('ZONE & NEG',Z&NEG),('ZONE & POS3 (rank)',Z&P3),('ZONE & NEG3 (rank)',Z&N3),('placebo U<.8 & POS',(X.U<.8)&POS),('placebo U<.8 & NEG',(X.U<.8)&NEG),('U>=1 & POS',(X.U>=1)&POS),('ZONE & POS & V2',Z&POS&X.ab)): print(f'  {nm:22} {cell(m,col)}')
