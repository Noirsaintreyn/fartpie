"""Report 546 (Nov 28 2026): Rey: fade where the volatility model says the HOD/LOD should be, only with positive gamma (dealers dampening), and only with absorption/exhaustion. Which range model? DECLARED BEFORE RESULTS.
STAGE 1 (range forecast of log RTH high-low, NQ, rolling 500d fit refit every 20d, bias-corrected as report 264; OOS R2 and MAE by era train 2019-21 | test 2018+2022+; model for stage 2 CHOSEN BY TRAIN R2 only):
 M1 HAR (lag1, 5d mean, 22d mean of log range) | M2 HAR + QQQ implied move | M3 HAR + Yang-Zhang 5d | M4 ridge (alpha by CV in-window) on lags 1,2,3,5,10,22, YZ5, YZ20, implied move, prior-day VIX (30d), |overnight gap|, prior |return| | M5 blend of M1-M4 weighted by inverse trailing-60d MSE | and each with a 10:00 UPDATE (adds log of the 09:30-10:00 range; target unchanged) = M*_10.
 VIX1D is NOT in our data and only exists from 2023, so it cannot be split train/test: not tested (stated, not hidden).
STAGE 2 (the fade): at a 5m bar 10:00-14:00 that makes a NEW session extreme, X = (running high - running low)/R^10 >= 0.9 (price is at/over the expected HOD/LOD, anchored at the running opposite extreme), gamma = prior-day QQQ net_gex > 0 (POS); confirmation arms: REJ (close back with >=50% of the bar range as push-side wick), ABS (REJ & est. delta against the push over 3 bars & volume >=1.3x prior 12-bar mean). Entry next 5m open, stop = extreme +-1, exits (signal-based): touch of session VWAP, or of the day's range midpoint; flat 15:55 only as session end; cost 1 pt; max 2 per day per direction.
Compared: arms {POS, POS&REJ, POS&ABS} x {X>=.9} vs NEG controls and vs placebo X<.6, using the model chosen at stage 1 (primary) and, as a robustness row, M1. Pass = positive net in both eras, n>=40 per era, test t>=2, beats NEG control. 
"""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import RidgeCV
b=pd.read_parquet('/home/claude/nqdrive/nq5_drive_et.parquet'); b['dt']=pd.to_datetime(b.dt); b=b.set_index('dt').sort_index(); rth=b.between_time('09:30','15:55'); D=rth.groupby(rth.index.normalize())
dd=pd.DataFrame({'o':D.open.first(),'h':D.high.max(),'l':D.low.min(),'c':D.close.last(),'n':D.size()}); dd=dd[dd.n>=70]; dd['rng']=dd.h-dd.l; dd['lr']=np.log(dd.rng)
f30=rth.between_time('09:30','09:55').groupby(rth.between_time('09:30','09:55').index.normalize()); dd['r30']=(f30.high.max()-f30.low.min()).reindex(dd.index); dd['l30']=np.log(dd.r30.clip(lower=1))
ov=pd.read_csv('/mnt/user-data/uploads/fartpie/options_greeks_daily_QQQ.csv',parse_dates=['date']).set_index('date').sort_index(); ov.index=ov.index.normalize()
k=np.clip(ov.index.searchsorted(dd.index.values.astype('datetime64[ns]'))-1,0,len(ov)-1); dd['imp']=np.log(ov.atm_iv.values[k]/np.sqrt(252)*dd.o.values)
V=pd.read_parquet('data/yahoo/daily_v/VIX.parquet').close; V.index=pd.to_datetime(V.index).tz_localize(None).normalize(); V=V.sort_index(); dd['vix']=np.log(V.shift(1).reindex(dd.index,method='ffill').values)
def yzf(n):
    on=np.log(dd.o/dd.c.shift(1)); oc=np.log(dd.c/dd.o); hh=np.log(dd.h/dd.o); ll=np.log(dd.l/dd.o); rs=hh*(hh-oc)+ll*(ll-oc); kk=.34/(1.34+(n+1)/(n-1)); return np.log(np.sqrt((on.rolling(n).var()+kk*oc.rolling(n).var()+(1-kk)*rs.rolling(n).mean()).clip(lower=1e-12))*dd.o)
dd['yz5']=yzf(5).shift(1); dd['yz20']=yzf(20).shift(1); L=dd.lr.shift(1)
for n in (1,2,3,5,10,22): dd[f'm{n}']=(dd.lr.shift(1).rolling(n).mean())
dd['gap']=np.log(np.abs(dd.o/dd.c.shift(1)-1).clip(lower=1e-5)); dd['pr']=np.log(np.abs(dd.c.shift(1)/dd.c.shift(2)-1).clip(lower=1e-5))
dd=dd[dd.index>='2016-06-01'].dropna(subset=['m22','yz20','vix','pr','gap','imp']).copy(); dd['yr']=dd.index.year; dd['split']=np.where(dd.yr.between(2019,2021),'train','test')
base=['m1','m5','m22']; sets={'M1 HAR':base,'M2 HAR+IV':base+['imp'],'M3 HAR+YZ5':base+['yz5'],'M4 ridge':['m1','m2','m3','m5','m10','m22','yz5','yz20','imp','vix','gap','pr']}
def fit_pred(cols,ridge=False,extra=None):
    cs=cols+([extra] if extra else []); X=dd[cs].values; y=dd.lr.values; n=len(dd); pred=np.full(n,np.nan); sm=np.full(n,np.nan); mdl=None
    for i in range(500,n):
        if mdl is None or (i-500)%20==0:
            Xt,yt=X[i-500:i],y[i-500:i]; mu,sd=Xt.mean(0),Xt.std(0)+1e-9; Z=(Xt-mu)/sd
            if ridge: r=RidgeCV(alphas=[.1,1,10,100,1000]).fit(Z,yt); res=yt-r.predict(Z); mdl=(r,mu,sd)
            else:
                A=np.c_[np.ones(len(Z)),Z]; be=np.linalg.lstsq(A,yt,rcond=None)[0]; res=yt-A@be; mdl=(be,mu,sd)
            smv=np.mean(np.exp(res))
        Zi=(X[i]-mdl[1])/mdl[2]; pred[i]=(mdl[0].predict(Zi[None])[0] if ridge else mdl[0][0]+Zi@mdl[0][1:]); sm[i]=smv
    return pred,sm
P={};SM={}
for nm,cols in sets.items():
    P[nm],SM[nm]=fit_pred(cols,ridge=nm.startswith('M4'));  P[nm+'_10'],SM[nm+'_10']=fit_pred(cols,ridge=nm.startswith('M4'),extra='l30') if True else (None,None)
# blend M5: inverse trailing 60d MSE of M1..M4 (pre-10:00 and 10:00 versions separately)
for suf in ('','_10'):
    ks=[k+suf for k in sets]; A=np.array([P[k] for k in ks]); err=(A-dd.lr.values[None,:])**2; w=np.full(A.shape,np.nan)
    for i in range(560,A.shape[1]):
        m=np.nanmean(err[:,i-60:i],axis=1); ww=1/m; w[:,i]=ww/ww.sum()
    P['M5 blend'+suf]=np.nansum(A*w,axis=0); P['M5 blend'+suf][np.isnan(w[0])]=np.nan; SM['M5 blend'+suf]=np.nanmean([SM[k] for k in ks],axis=0)
def r2(p,mask): g=dd[mask]; q=p[mask.values]; ok=np.isfinite(q); y=g.lr.values[ok]; return 1-((y-q[ok])**2).sum()/((y-y.mean())**2).sum()
def mae(nm,mask): q=np.exp(P[nm][mask.values])*SM[nm][mask.values]; return np.nanmean(np.abs(dd.rng.values[mask.values]-q))
trm=(dd.split=='train')&(dd.yr>=2018); tem=(dd.split=='test')&(dd.yr>=2018)&np.isfinite(P['M1 HAR'])
print('RANGE FORECAST: OOS R2 on log range | MAE pts  (train 2019-21 | test 2018+2022+)')
tab=[]
for nm in P:
    tab.append((nm,r2(P[nm],trm),r2(P[nm],tem),mae(nm,trm),mae(nm,tem)))
    print(f'  {nm:16s} R2 {tab[-1][1]:.3f} | {tab[-1][2]:.3f}   MAE {tab[-1][3]:5.1f} | {tab[-1][4]:5.1f}')
pre=[t for t in tab if not t[0].endswith('_10')]; best_pre=max(pre,key=lambda t:t[1])[0]; best10=max([t for t in tab if t[0].endswith('_10')],key=lambda t:t[1])[0]; print('chosen on TRAIN R2: pre-open',best_pre,'| 10:00 update',best10)
dd['R10']=np.exp(P[best10])*SM[best10]; dd['R1']=np.exp(P['M1 HAR_10'])*SM['M1 HAR_10']
# STAGE 2
G=pd.read_csv('xs/ext/gex/QQQ.csv',parse_dates=['date']).set_index('date').net_gex.sort_index(); G.index=G.index.normalize(); gs=G.shift(1)
rows=[]
for d,g in D:
    if d not in dd.index or not np.isfinite(dd.R10[d]) or d not in gs.index or not np.isfinite(gs[d]): continue
    R=dd.R10[d]; o,h,l,c,v=[g[x].values.astype(float) for x in ('open','high','low','close','volume')]; mm=(g.index.hour*60+g.index.minute).values; tp=(h+l+c)/3; vw=np.cumsum(tp*v)/np.cumsum(v); dl=v*(2*c-h-l)/np.maximum(h-l,1e-9); rh=-np.inf; rl=np.inf; cnt={1:0,-1:0}
    for i in range(len(g)-2):
        nh=h[i]>rh; nl=l[i]<rl; rh=max(rh,h[i]); rl=min(rl,l[i])
        if mm[i]<600 or mm[i]>=840: continue
        for dr,new in ((-1,nh),(1,nl)):
            if not new or cnt[dr]>=2: continue
            X=(rh-rl)/R; rng=h[i]-l[i]
            if rng<=0: continue
            rej=((h[i]-c[i])>=.5*rng) if dr==-1 else ((c[i]-l[i])>=.5*rng); pm=v[max(0,i-12):i].mean() if i>0 else np.nan; rel=v[i]/pm if pm>0 else np.nan; ab=bool(rej and -dr*dl[max(0,i-2):i+1].sum()>0 and rel>=1.3)
            A=h[i] if dr==-1 else l[i]; stop=A+(1 if dr==-1 else -1); en=o[i+1]; Rs=abs(stop-en)
            if Rs<10 or Rs>150: continue
            res={}
            for nm in ('vwap','mid'):
                r=None; rh2,rl2=rh,rl
                for j in range(i+1,len(g)):
                    rh2=max(rh2,h[j]); rl2=min(rl2,l[j]); tgt=vw[j] if nm=='vwap' else (rh2+rl2)/2
                    if dr==-1:
                        if h[j]>=stop: r=-Rs;break
                        if j>i+1 and l[j]<=tgt: r=en-tgt;break
                    else:
                        if l[j]<=stop: r=-Rs;break
                        if j>i+1 and h[j]>=tgt: r=tgt-en;break
                    if mm[j]>=955: r=(en-c[j]) if dr==-1 else (c[j]-en);break
                if r is None: r=(en-c[-1]) if dr==-1 else (c[-1]-en)
                res[nm]=r-1
            cnt[dr]+=1; rows.append(dict(d=d,dr=dr,X=X,g=gs[d],rej=bool(rej),ab=ab,vwap=res['vwap'],mid=res['mid']))
E=pd.DataFrame(rows); E['yr']=E.d.dt.year; tr=E.yr.between(2019,2021); POS=E.g>0; NEG=E.g<0
def tt(x): x=x.dropna(); return x.mean()/(x.std()/np.sqrt(len(x))) if len(x)>2 and x.std()>0 else np.nan
def cell(m,col):
    o=[]
    for mk in (tr,~tr):
        x=E[m&mk][col]; o.append(f'n{len(x):4d} {x.mean():+6.1f}(t{tt(x):+.1f}) w{(x>0).mean():.0%}' if len(x)>=8 else f'n{len(x):3d} few')
    return ' | '.join(o)
print('\nSTAGE 2 fade events',len(E),'using',best10); AT=E.X>=.9
for col in ('vwap','mid'):
    print('exit',col)
    for nm,m in (('X>=.9 ALL gamma',AT),('X>=.9 POS',AT&POS),('X>=.9 NEG',AT&NEG),('X>=.9 POS & REJ',AT&POS&E.rej),('X>=.9 NEG & REJ',AT&NEG&E.rej),('X>=.9 POS & ABS',AT&POS&E.ab),('X>=.9 NEG & ABS',AT&NEG&E.ab),('X .6-.9 POS & REJ',(E.X>=.6)&(E.X<.9)&POS&E.rej),('X<.6 POS & REJ (placebo)',(E.X<.6)&POS&E.rej)): print(f'  {nm:26} {cell(m,col)}')
E.to_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/e546.pkl')
