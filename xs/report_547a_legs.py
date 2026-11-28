"""Report 547a: build trade-level legs (day, m, dir, pts, mae) for the prop-sim test: FD = positive-gamma fade at the 10:00-updated expected HOD/LOD (X>=.9, REJ, VWAP exit; report 546 rules, unchanged), VX = NQ 1H negative-gamma vector flip leg (xs/vx_trades.vx, neg flag, cost 1pt)."""
import sys; sys.path.insert(0,'xs')
_t=open('xs/report_546_range_models_zone_fade.py').read(); exec(_t[:_t.index('rows=[]\nfor d,g in D:')])
rows=[]
for d,g in D:
    if d not in dd.index or not np.isfinite(dd.R10[d]) or d not in gs.index or not np.isfinite(gs[d]) or gs[d]<=0: continue
    R=dd.R10[d]; o,h,l,c,v=[g[x].values.astype(float) for x in ('open','high','low','close','volume')]; mm=(g.index.hour*60+g.index.minute).values; tp=(h+l+c)/3; vw=np.cumsum(tp*v)/np.cumsum(v); rh=-np.inf; rl=np.inf; cnt={1:0,-1:0}
    for i in range(len(g)-2):
        nh=h[i]>rh; nl=l[i]<rl; rh=max(rh,h[i]); rl=min(rl,l[i])
        if mm[i]<600 or mm[i]>=840: continue
        for dr,new in ((-1,nh),(1,nl)):
            if not new or cnt[dr]>=2: continue
            X=(rh-rl)/R; rng=h[i]-l[i]
            if rng<=0 or X<.9: continue
            if not (((h[i]-c[i])>=.5*rng) if dr==-1 else ((c[i]-l[i])>=.5*rng)): continue
            A=h[i] if dr==-1 else l[i]; stop=A+(1 if dr==-1 else -1); en=o[i+1]; Rs=abs(stop-en)
            if Rs<10 or Rs>150: continue
            r=None; worst=0.0
            for j in range(i+1,len(g)):
                adv=(en-l[j]) if False else None
                worst=min(worst,(en-h[j]) if dr==-1 else (l[j]-en)); tgt=vw[j]
                if dr==-1:
                    if h[j]>=stop: r=-Rs;break
                    if j>i+1 and l[j]<=tgt: r=en-tgt;break
                else:
                    if l[j]<=stop: r=-Rs;break
                    if j>i+1 and h[j]>=tgt: r=tgt-en;break
                if mm[j]>=955: r=(en-c[j]) if dr==-1 else (c[j]-en);break
            if r is None: r=(en-c[-1]) if dr==-1 else (c[-1]-en)
            cnt[dr]+=1; rows.append(dict(day=d,m=float(mm[i+1]),dir=-dr*-1*0+(1 if dr==1 else -1),pts=r-1,mae=worst-1))
FD=pd.DataFrame(rows); FD['sz']=1.0; FD['ce']=1.0; FD['cf']=1.0; FD.to_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/leg_FD.pkl'); print('FD legs',len(FD),FD.groupby(FD.day.dt.year).pts.agg(['size','mean']).round(1).T.to_string())
from vx_trades import vx
V=vx(); print(V.columns.tolist(), len(V), V.neg.mean()); X=V[V.neg.astype(bool)]; VXl=pd.DataFrame(dict(day=pd.to_datetime(X.day),m=X.m.astype(float),dir=X.dir,pts=X.pts,mae=X.mae)); VXl['sz']=1.0; VXl['ce']=1.0; VXl['cf']=1.0; VXl.to_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/leg_VX.pkl'); print('VX legs',len(VXl),'mae sample',VXl.mae.describe().round(1).to_dict())
