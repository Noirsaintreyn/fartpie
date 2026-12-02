"""Report 598 (Dec 2 2026): Rey: test the Fractal-X design on NQ (single instrument, where 'own 500-day history' is plausible). DECLARED BEFORE RESULTS.
Sessions = NQ RTH 09:30-16:00 (5m). Pivot = prior RTH close. U = max(0, session high - pivot)/ADR14 (ADR = mean RTH range of the prior 14 sessions), D likewise below. Train 2019-21; test 2018 + 2022+ (Rey's split); results by era.
T1 LADDER SOURCE. Predict P(U>=x), x in .25,.5,.75,1,1.5,2 ADR. (a) FLAT static train survival in ADR units; (b) his: rolling 500-session own history in RAW % of pivot, rung converted to % with today's ADR/pivot; (c) rolling 500 own history in ADR units. Hypothesis: (c)~(a) beat (b) (vol regimes make raw-% history stale), i.e. ATR/ADR scaling, not own-history recency, is the design element that matters. Brier on test vs (a).
T2 OPEN LEVELS AS MAGNETS / WALLS. Open level = a prior-20-session RTH high (low for D) never exceeded since. For sessions with an open high 0.25-1.5 ADR above the pivot: (i) reach rate vs static ladder S(d) at the same distance (magnet if above), (ii) given reached, continuation >=0.25 ADR beyond it vs S(d+.25)/S(d) (wall if below). Same for open lows. Verdict needs same sign train and test.
T3 ARRIVAL TIME (NQ analogue of wave age). Given the session has reached +0.5 ADR above the pivot, P(reaches +1.0 ADR by the close) by arrival-time tercile of the 0.5 touch (train cuts); Brier vs flat on test.
"""
import pandas as pd, numpy as np
d=pd.read_parquet('/home/claude/nqdrive/nq5_drive_et_ext.parquet'); d['dt']=pd.to_datetime(d.dt); d=d[(d.dt.dt.time>=pd.Timestamp('09:30').time())&(d.dt.dt.time<pd.Timestamp('16:00').time())].copy(); d['day']=d.dt.dt.normalize()
cnt=d.groupby('day').size(); d=d[d.day.isin(cnt[cnt>=70].index)]
ses=d.groupby('day').agg(o=('open','first'),h=('high','max'),l=('low','min'),c=('close','last')); ses['rng']=ses.h-ses.l; ses['ADR']=ses.rng.rolling(14).mean().shift(1); ses['piv']=ses.c.shift(1); ses=ses.dropna(); ses['yr']=ses.index.year
ses['U']=(ses.h-ses.piv).clip(lower=0)/ses.ADR; ses['Dn']=(ses.piv-ses.l).clip(lower=0)/ses.ADR; ses['Up%']=(ses.h-ses.piv).clip(lower=0)/ses.piv
tr=ses[ses.yr.between(2019,2021)]; te=ses[(ses.yr==2018)|(ses.yr>=2022)]; XS=[.25,.5,.75,1,1.5,2]; print(f'sessions {len(ses)} train {len(tr)} test {len(te)}')
S_=lambda s,x:(s>=x).mean()
print('\nT1 Brier sum over rungs on test (lower better); by era')
pa={x:S_(tr.U,x) for x in XS}; UP=ses['Up%'].values; UA=ses.U.values; piv=ses.piv.values; adr=ses.ADR.values; idx={k:i for i,k in enumerate(ses.index)}
def preds(day):
    i=idx[day]; lo=max(0,i-500); out={}
    if i-lo<250: return None
    for x in XS:
        out[('a',x)]=pa[x]; out[('c',x)]=(UA[lo:i]>=x).mean(); out[('b',x)]=(UP[lo:i]>=x*adr[i]/piv[i]).mean()
    return out
R={'a':{},'b':{},'c':{}}; rows=[]
for day,r in te.iterrows():
    p=preds(day)
    if p is None: continue
    for m in 'abc': rows.append((r.yr,m,sum((p[(m,x)]-(r.U>=x))**2 for x in XS)))
B=pd.DataFrame(rows,columns=['yr','m','b']); B['era']=np.where(B.yr==2018,'2018',np.where(B.yr<=2023,'2022-23','2024+'))
for era,g in [('all',B)]+list(B.groupby('era')):
    t=g.groupby('m').b.mean(); print(f' {era:7} n {len(g)//3:4d}  FLAT(a) {t.a:.4f}  own-raw-% (b) {t.b:.4f} ({(t.b/t.a-1)*100:+.1f}%)  own-ADR (c) {t.c:.4f} ({(t.c/t.a-1)*100:+.1f}%)')
print('\nT2 open prior highs/lows (20 sessions) as magnets / walls')
H=ses.h.values; L=ses.l.values; res=[]
for i in range(21,len(ses)):
    day=ses.index[i]; r=ses.iloc[i]
    for side in ('hi','lo'):
        arr=H if side=='hi' else L; cand=[]
        for k in range(i-20,i):
            lv=arr[k]; later=arr[k+1:i]
            open_=(later<lv).all() if side=='hi' else (later>lv).all()
            dist=((lv-r.piv) if side=='hi' else (r.piv-lv))/r.ADR
            if open_ and .25<=dist<=1.5: cand.append(dist)
        if cand:
            dd=min(cand); reach=(r.U if side=='hi' else r.Dn)>=dd; cont=(r.U if side=='hi' else r.Dn)>=dd+.25; res.append((r.yr,side,dd,reach,cont))
O=pd.DataFrame(res,columns=['yr','side','d','reach','cont']); O['per']=np.where(O.yr.between(2019,2021),'train',np.where((O.yr==2018)|(O.yr>=2022),'test','x'))
# static ladder as function of d from train for both sides
sU=lambda x:S_(tr.U,x); sD=lambda x:S_(tr.Dn,x)
for per in ('train','test'):
    for side in ('hi','lo'):
        g=O[(O.per==per)&(O.side==side)]
        if len(g)<30: continue
        S=sU if side=='hi' else sD; pr=np.mean([S(x) for x in g.d]); base_c=np.mean([S(x+.25)/max(S(x),1e-9) for x in g.d])
        print(f' {per:5} {side}: n {len(g):4d}  reach obs {g.reach.mean()*100:4.1f}% vs ladder {pr*100:4.1f}%   | given reached (n {int(g.reach.sum())}) continue +.25 obs {g[g.reach].cont.mean()*100:4.1f}% vs ladder {base_c*100:4.1f}%')
print('\nT3 arrival-time tercile of the +0.5 ADR touch -> P(reach +1.0 ADR by close)')
d2=d.merge(ses[['piv','ADR','yr']],left_on='day',right_index=True); d2['ex']=(d2.high-d2.piv)/d2.ADR; d2['t']=d2.dt.dt.hour*60+d2.dt.dt.minute-570; rr=[]
for day,g in d2.groupby('day'):
    ex=g.ex.values; hit=np.where(np.maximum.accumulate(ex)>=.5)[0]
    if len(hit): rr.append((g.yr.iloc[0],g.t.values[hit[0]],float(ex.max()>=1.0)))
T=pd.DataFrame(rr,columns=['yr','t','nx']); T['k']=np.digitize(T.t,[6,61,181]); a=T[T.yr.between(2019,2021)]; b=T[(T.yr==2018)|(T.yr>=2022)]; p=a.groupby('k').nx.mean()
print(' bins: 0 = touched at the open (gap), 1 = first hour, 2 = hours 2-3, 3 = after 12:30')
for nm,df in (('train',a),('test',b)): print(f'  {nm}: '+'  '.join(f'bin{k}: {df[df.k==k].nx.mean()*100:.0f}% (n {int((df.k==k).sum())})' for k in range(4) if (df.k==k).sum()))
print(f'  Brier on test: flat {((a.nx.mean()-b.nx)**2).mean():.4f}  by-bin {((b.k.map(p).fillna(a.nx.mean())-b.nx)**2).mean():.4f}')
