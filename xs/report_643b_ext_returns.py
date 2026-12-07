"""643b (declared before results): EXT/RNG effect on false% may be mechanical (a stretched flip close sits farther from the vector exit, so more room before exit). Test whether it is real by net vector-exit return of bull flips (entry next open, exit next open after first close reg!=1, 3bp cost) by EXT tercile (cuts from train 2019-21), in bp and in ATR units, train vs test (2018+2022+), per TF. Edge only if the low-false tercile also has higher net return."""
import os,numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
exec(open('xs/report_636_ladder_promotion.py').read().split("if __name__")[0])
rows=[]
for tk in sorted(f[:-8] for f in os.listdir(SP+'lse_5m') if f.endswith('.parquet')):
    try:R=frames(tk)
    except Exception:continue
    for tf in ('5m','15m','1h','4h','1D'):
        B=R[tf];reg=B.reg.values;op=B.open.values;cl=B.close.values;lv=B.lv.values;a=B.a.values;st=B.start.values;n=len(B)
        for i in np.where((reg[1:]==1)&(reg[:-1]!=1))[0]+1:
            if i<110 or i+2>=n or not a[i]>0:continue
            e=op[i+1];x=None
            for j in range(i+1,n):
                if reg[j]!=1:
                    x=op[j+1] if j+1<n else None;break
            if x is None:continue
            rows.append((tf,pd.Timestamp(st[i]),(cl[i]-lv[i])/a[i],(x/e-1)-.0003,(x-e)/a[i],a[i]/cl[i]))
E=pd.DataFrame(rows,columns=['tf','t','EXT','ret','ratr','atrp']);yr=E.t.dt.year;E['split']=np.where((yr>=2019)&(yr<=2021),'train','test');E['mon']=E.t.dt.to_period('M')
for tf in ('5m','15m','1h','4h','1D'):
    S=E[E.tf==tf];q=S[S.split=='train'].EXT.quantile([1/3,2/3]).values;S=S.assign(b=np.where(S.EXT<=q[0],'low',np.where(S.EXT>=q[1],'high','mid')))
    print(f'--- {tf} cuts {q.round(2)}');
    for sp in('train','test'):
        g=S[S.split==sp].groupby('b').agg(n=('ret','size'),bp=('ret',lambda x:x.mean()*1e4),atr=('ratr','mean'),win=('ret',lambda x:(x>0).mean()*100)).reindex(['low','mid','high']);print(sp,g.round(2).to_dict('index'))
