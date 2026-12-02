"""Report 596 (Dec 2 2026): Rey: run everything from the Fractal-X design. DECLARED BEFORE RESULTS.
A) WAVE AGE / ARRIVAL SPEED. Mechanism: a wave that reaches y ATR FAST (few bars after the flip) has participation behind it and continues; a slow grind to y is mostly spent. For rung pairs (1->2, 2->3, 3->5, 5->8) take the flips that reached y; age = bars from flip to first reaching y; outcome = reaches next rung before the vector exit. Terciles of age (train 2019-21), Brier on test (2022+) vs flat continuation rate. This is a probability input for the re-anchored ladder, NOT a time exit.
B) WEEKLY OVER DAILY. Mechanism: the same vector on a higher scale is the larger wave; a daily flip while the weekly vector is already BULL is a pullback re-entry inside a larger up-wave, a flip against a BEAR weekly is a counter-trend bounce. Tilt P(peak>=x ATR) by weekly state (last COMPLETED week before the flip), Brier vs FLAT, order must match train/test.
Saves features to scratch for 597."""
import pandas as pd, numpy as np, sys; sys.path.insert(0,'xs')
from vector_pine import run_state_machine
S='/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'; f=pd.read_pickle(S+'ext/flips517.pkl'); f['d']=pd.to_datetime(f.d); D=pd.read_pickle(S+'ext/wide_daily_ohlcv.pkl'); XS=[1,2,3,5,8,13]; rows=[]; cont=[]
for tk,g in f.groupby('tk'):
    q=D.get(tk)
    if q is None: continue
    q=q.dropna(subset=['close']).copy(); q.index=pd.DatetimeIndex(q.index)
    try:
        qq=q.reset_index().rename(columns={q.index.name or 'index':'datetime'}); reg,lev,atr,_=[np.asarray(z) for z in run_state_machine(qq)]
        w=q.resample('W-FRI').agg(dict(open='first',high='max',low='min',close='last',volume='sum')).dropna(); wr=np.asarray(run_state_machine(w.reset_index().rename(columns={w.index.name or 'index':'datetime'}))[0]); wser=pd.Series(wr,index=w.index)
    except Exception: continue
    pos={d:i for i,d in enumerate(q.index)}; hi=q.high.values; cl=q.close.values; vol=q.volume.values; op=q.open.values
    for _,r in g.iterrows():
        i=pos.get(r.d)
        if i is None or i<25 or not(atr[i]>0) or not(lev[i]==lev[i]): continue
        j=i+1
        while j<len(q) and reg[j]==1: j+= 1                                     # exit = first non-bull bar
        path=(np.maximum.accumulate(hi[i+1:j]) - cl[i])/atr[i] if j>i+1 else np.array([0.0]); pk=path.max()
        prior=w.index[w.index<r.d]; ws=wser.loc[prior[-1]] if len(prior) else np.nan
        a=atr[i]; vm=vol[i-20:i].mean()
        rows.append(dict(tk=tk,d=r.d,yr=r.yr,PA=r.PEAK/r.ATRP,PA2=pk,ATRP=a/cl[i],VOLR=vol[i]/vm if vm else np.nan,BODY=abs(cl[i]-op[i])/a,SPD1=(cl[i]-cl[i-1])/a,ACC=vol[i]/vol[i-3:i].mean(),DIST=(cl[i]-lev[i])/a,WK=1.0*(ws==1) if ws==ws else np.nan,r=r.r))
        for y,y2 in ((1,2),(2,3),(3,5),(5,8)):
            hit=np.where(path>=y)[0]
            if len(hit): cont.append(dict(yr=r.yr,y=y,age=hit[0]+1,nxt=float(pk>=y2)))
G=pd.DataFrame(rows); G.to_pickle(S+'feat596.pkl'); C=pd.DataFrame(cont); print('flips',len(G),' corr(my PA path peak, PEAK/ATRP) =',round(G[['PA','PA2']].corr().iloc[0,1],3),' median',G.PA.median().round(2),G.PA2.median().round(2))
print('\nA) continuation by arrival age (age terciles from train); P(next rung | reached y)')
tot0=tot1=0;n=0
for y,y2 in ((1,2),(2,3),(3,5),(5,8)):
    c=C[C.y==y]; tr=c[c.yr.between(2019,2021)]; te=c[c.yr>=2022]; cu=tr.age.quantile([1/3,2/3]).values; tr=tr.assign(t=np.searchsorted(cu,tr.age.values,side='right')); te=te.assign(t=np.searchsorted(cu,te.age.values,side='right'))
    p=tr.groupby('t').nxt.mean(); pr=te.t.map(p).fillna(tr.nxt.mean()).values; b1=((pr-te.nxt)**2).mean(); b0=((tr.nxt.mean()-te.nxt)**2).mean()
    print(f' {y}->{y2}: age cuts {cu.round(0)}  P(next) fast/mid/slow train '+'/'.join(f'{p.get(k,np.nan)*100:.0f}' for k in (0,1,2))+'  test '+'/'.join(f'{te[te.t==k].nxt.mean()*100:.0f}' for k in (0,1,2))+f'  n_te {len(te)}  Brier flat {b0:.4f} age {b1:.4f} ({(b1/b0-1)*100:+.1f}%)')
print('\nB) weekly vector state at the flip (1=bull)')
G=G.dropna(subset=['WK','PA']); tr=G[G.yr.between(2019,2021)]; te=G[G.yr>=2022]
def S_(df,x): return (df.PA>=x).mean() if len(df) else np.nan
def brier(key):
    t=0
    for x in XS:
        p={k:S_(tr[tr[key]==k],x) for k in tr[key].unique()}; pr=te[key].map(p).fillna(S_(tr,x)).values; t+=((pr-(te.PA.values>=x))**2).mean()
    return t
G['f']=0; tr=G[G.yr.between(2019,2021)]; te=G[G.yr>=2022]; b0=brier('f'); b1=brier('WK'); print(f' Brier FLAT {b0:.4f}  weekly {b1:.4f} ({(b1/b0-1)*100:+.2f}%)  share weekly-bull: train {tr.WK.mean():.0%} test {te.WK.mean():.0%}')
for v in (0.0,1.0): print(f'  weekly {"bull" if v else "bear"}: n {int((tr.WK==v).sum())}|{int((te.WK==v).sum())}  P(>=3ATR) {S_(tr[tr.WK==v],3)*100:.0f}|{S_(te[te.WK==v],3)*100:.0f}%  P(>=8ATR) {S_(tr[tr.WK==v],8)*100:.0f}|{S_(te[te.WK==v],8)*100:.0f}%  median r {tr[tr.WK==v].r.median():+.3f}|{te[te.WK==v].r.median():+.3f}')
