"""Report 543 (Nov 28 2026): Rey: HAR + QQQ implied move range model with options flow and absorption as a mean-reversion futures model. DECLARED BEFORE RESULTS.
Base events = report 264 (HAR+IV range forecast R^ known at 09:30; 5m rejection at a new RTH session extreme 10:00-14:00, entry next open, stop extreme+-1, target extreme -/+ f x R^, f .618 and 1.0, flat 15:55, 1pt cost), with 255/264 absorption flags: V1 volume building, V2 absorption (est. delta against push, vol>=1.3x). NEW: QQQ option flow from the prior day (shifted 1 day, rank on trailing 252d): PCV pc_vol (put/call volume), SKW skew, DEX dealer delta exposure, CHM charm, GEXs sign (net_gex). Mechanism: an extension that has spent most of the expected range (U) while crowd option positioning is one-sided/hedge flow mean-reverts (charm/DEX unwind) and absorption shows no follow-through = fade works; vs trend continuation when range is already exceeded (U>=1, report 264). Arms: for each flag, top vs bottom third (train cuts), within U in [.5,1.0) and all U; extra arm COMBO = V2 & flag. 5 flags x 2 targets x 2 U sets = 20 trials; pass = positive net in BOTH eras, n>=40 per era, t>=2 test and same sign train, Bonferroni noted. Eras train 2019-21 | test 2018+2022+.
"""
import numpy as np, pandas as pd, pickle, warnings; warnings.filterwarnings('ignore')
T,_=pickle.load(open('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/vz264.pkl','rb'))
F=pd.read_csv('/mnt/user-data/uploads/fartpie/data/theta_feat2/QQQ.csv',parse_dates=['date']).set_index('date').sort_index()
for c in ('pc_vol','skew','dex','charm','gex'):
    r=F[c].rolling(252,min_periods=120).rank(pct=True); F['R_'+c]=r.shift(1)
T['R_dd']=T.d
G=T.merge(F[[c for c in F.columns if c.startswith('R_')]],left_on='d',right_index=True,how='left')
G['yr']=G.d.dt.year; trm=G.yr.between(2019,2021); G['p618']=G.p618.astype(float); G['p100']=G.p100.astype(float)
def tt(x): x=x.dropna(); return x.mean()/(x.std()/np.sqrt(len(x))) if len(x)>2 and x.std()>0 else np.nan
def cell(m,col):
    o=[]
    for nm,mm in (('tr',trm),('te',~trm)):
        x=G[m&mm][col].dropna(); o.append(f'n{len(x):4d} {x.mean():+6.1f}(t{tt(x):+.1f})' if len(x)>=8 else f'n{len(x):3d} few')
    return ' | '.join(o)
print('events',len(G),'train',int(trm.sum()),'test',int((~trm).sum()),'with flags',int(G.R_pc_vol.notna().sum()))
for uname,um in (('ALL U',G.U>-9),('U .5-1.0',(G.U>=.5)&(G.U<1.0))):
    print('\n###',uname)
    for col in ('p618','p100'):
        print(' target',col,'base:',cell(um,col),'| V2:',cell(um&G.ab,col))
        for f in ('R_pc_vol','R_skew','R_dex','R_charm','R_gex'):
            lo_,hi_=G.loc[trm,f].quantile([1/3,2/3]); top=G[f]>hi_; bot=G[f]<=lo_
            print(f'   {f:9} TOP {cell(um&top,col)}   BOT {cell(um&bot,col)}   TOP&V2 {cell(um&top&G.ab,col)}   BOT&V2 {cell(um&bot&G.ab,col)}')
