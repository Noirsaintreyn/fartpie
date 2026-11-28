"""Report 545 (Nov 28 2026): Rey: (1) are we solving range from the open? If R^=100 and we open, drop 5, then rally, the high should be expected near low+100 = open+95, not open+100; (2) which Greeks add mean reversion inside positive-gamma zones. DECLARED BEFORE RESULTS.
(1) Anchor fix. Report 264's U measured extension from the 09:30 OPEN. Here X = (session high so far - session low so far) / R^ at the event bar = share of the forecast range ALREADY SPENT (range-anchored; the high is expected at running_low + R^, the low at running_high - R^). Fade at a new high expects remaining room = R^ - (H-L); ZONE_X = X in [.8,1.0): little room left. Compare ZONE_U (old, .8-1.0) vs ZONE_X, each x POS gamma (prior-day QQQ net_gex>0), exits VWAP touch / range-midpoint touch, stop extreme +-1, cost 1 pt, session flat 15:55.
(2) Greeks (QQQ prior day, 252d rank, top/bottom third, cut on train): vanna, charm, dex, vega, skew, pc_vol; evaluated inside ZONE_X & POS (and ZONE_X) only as sign-free splits; 6 greeks x 2 sides; a Greek counts only if same-sign better in BOTH eras and n>=15 per cell (n is small; leads only). 
Pass for (1): ZONE_X & POS positive both eras, n>=40 per era, beats ZONE_X & NEG. Eras train 2019-21 | test 2018+2022+.
"""
import numpy as np, pandas as pd, pickle, warnings; warnings.filterwarnings('ignore')
T,_=pickle.load(open('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/vz264.pkl','rb'))
G=pd.read_csv('/home/claude/fartpie/xs/ext/gex/QQQ.csv',parse_dates=['date']).set_index('date').net_gex.sort_index(); G.index=G.index.normalize()
Fq=pd.read_csv('/mnt/user-data/uploads/fartpie/data/theta_feat2/QQQ.csv',parse_dates=['date']).set_index('date').sort_index(); gs=pd.DataFrame({'g':G.shift(1)})
for c in ('vanna','charm','dex','vega','skew','pc_vol'): gs['R_'+c]=Fq[c].rolling(252,min_periods=120).rank(pct=True).shift(1).reindex(gs.index)
T=T.merge(gs,left_on='d',right_index=True,how='left').dropna(subset=['g'])
b=pd.read_parquet('/home/claude/nqdrive/nq5_drive_et.parquet'); b['dt']=pd.to_datetime(b.dt); b=b.set_index('dt').sort_index(); rth=b.between_time('09:30','15:55'); Dd={d:g for d,g in rth.groupby(rth.index.normalize())}
rows=[]
for _,e in T.iterrows():
    g=Dd.get(e.d)
    if g is None: continue
    mm=(g.index.hour*60+g.index.minute).values; ie=np.where(mm==e.em)[0]
    if not len(ie): continue
    ie=ie[0]; o,h,l,c,v=[g[x].values.astype(float) for x in ('open','high','low','close','volume')]; tp=(h+l+c)/3; vw=np.cumsum(tp*v)/np.cumsum(v); en=o[ie]; dr=e.dr; stop=e.A+(1 if dr==-1 else -1); Rs=abs(stop-en); rh0=h[:ie].max(); rl0=l[:ie].min(); X=(rh0-rl0)/e.Rh
    d=dict(d=e.d,U=e.U,X=X,g=e.g,**{k:e[k] for k in e.index if k.startswith('R_')})
    for nm in ('vwap','mid'):
        rh,rl,r=rh0,rl0,None
        for j in range(ie,len(g)):
            rh=max(rh,h[j]); rl=min(rl,l[j]); tgt=vw[j] if nm=='vwap' else (rh+rl)/2
            if dr==-1:
                if h[j]>=stop: r=-Rs;break
                if j>ie and l[j]<=tgt: r=en-tgt;break
            else:
                if l[j]<=stop: r=-Rs;break
                if j>ie and h[j]>=tgt: r=tgt-en;break
        if r is None: r=(en-c[-1]) if dr==-1 else (c[-1]-en)
        d[nm]=r-1
    rows.append(d)
Z=pd.DataFrame(rows); Z['yr']=Z.d.dt.year; trm=Z.yr.between(2019,2021)
def tt(x): x=x.dropna(); return x.mean()/(x.std()/np.sqrt(len(x))) if len(x)>2 and x.std()>0 else np.nan
def cell(m,col):
    o=[]
    for mk in (trm,~trm):
        x=Z[m&mk][col]; o.append(f'n{len(x):4d} {x.mean():+6.1f}(t{tt(x):+.1f}) w{(x>0).mean():.0%}' if len(x)>=8 else f'n{len(x):3d} few')
    return ' | '.join(o)
ZU=(Z.U>=.8)&(Z.U<1.0); POS=Z.g>0; NEG=Z.g<0
print('events',len(Z),'| X quantiles',Z.X.quantile([.1,.5,.9]).round(2).tolist(),'| U quantiles',Z.U.quantile([.1,.5,.9]).round(2).tolist())
for col in ('vwap','mid'):
    print('\nexit',col)
    for lab,lo,hi in (('X<.6',0,.6),('X .6-.8',.6,.8),('X .8-1.0',.8,1.0),('X 1.0-1.2',1.0,1.2),('X>=1.2',1.2,9)):
        zx=(Z.X>=lo)&(Z.X<hi); print(f'  {lab:10} ALL {cell(zx,col)}   POS {cell(zx&POS,col)}   NEG {cell(zx&NEG,col)}')
    print('  old ZONE_U & POS',cell(ZU&POS,col))
ZX=(Z.X>=.8)&(Z.X<1.0); print('\n--- Greeks inside ZONE_X (exit vwap): TOP third / BOT third of the Greek rank (cuts on train); all gamma | POS only')
for f in ('R_vanna','R_charm','R_dex','R_vega','R_skew','R_pc_vol'):
    lo_,hi_=Z.loc[trm&ZX,f].quantile([1/3,2/3]); t=Z[f]>hi_; bo=Z[f]<=lo_
    print(f'  {f:9} TOP {cell(ZX&t,"vwap")}  BOT {cell(ZX&bo,"vwap")}  || POS: TOP {cell(ZX&POS&t,"vwap")}  BOT {cell(ZX&POS&bo,"vwap")}')
