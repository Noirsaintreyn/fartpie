"""Report 642 (Dec 6 2026, Rey: 'which time frame has the most false closes'). DECLARED BEFORE RESULTS.
False close = a vector bull flip close (reg 0/-1 -> 1) that fails: reg leaves 1 before price traded +1 ATR above the flip close (ATR at flip). True = reaches +1 ATR first. Also report bear-side mirror and fast fails (exit within 3 bars is descriptive only). Per TF: n flips, % false, median bars alive, by era 18|19-21|22-23|24-26. Mechanism: lower TFs are noisier so a close through the level is less informative; expect false% to fall with TF. Descriptive, nothing fitted."""
import os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
exec(open('xs/report_636_ladder_promotion.py').read().split("if __name__")[0])
rows=[]
names=sorted(f[:-8] for f in os.listdir(SP+'lse_5m') if f.endswith('.parquet'))
for tk in names:
    try: R=frames(tk)
    except Exception as e: continue
    for tf,B in R.items():
        reg=B.reg.values; hi=B.high.values; lo=B.low.values; cl=B.close.values; a=B.a.values; st=B.start.values; n=len(B)
        for side in (1,-1):
            ids=np.where((reg[1:]==side)&(reg[:-1]!=side))[0]+1
            for i in ids:
                if i<30 or not a[i]>0: continue
                tgt=cl[i]+side*a[i]; res=None
                for j in range(i+1,n):
                    if reg[j]!=side: res=(0,j-i); break
                    if (side==1 and hi[j]>=tgt) or (side==-1 and lo[j]<=tgt): res=(1,j-i); break
                if res: rows.append((tk,tf,side,pd.Timestamp(st[i]),res[0],res[1]))
E=pd.DataFrame(rows,columns=['tk','tf','side','t','true','bars']); yr=E.t.dt.year
E['era']=np.select([yr<=2018,yr<=2021,yr<=2023],['18','19-21','22-23'],'24-26')
for side,nm in ((1,'BULL flips'),(-1,'BEAR flips')):
    print(f'\n##### {nm}: false = vector exits before +1 ATR from flip close')
    print('TF    n       false%  med bars  | false% by era 18 | 19-21 | 22-23 | 24-26')
    for tf in ['5m','15m','1h','4h','1D']:
        S=E[(E.tf==tf)&(E.side==side)]
        if len(S)<30: continue
        es=' | '.join(f'{(1-S[S.era==e].true.mean())*100:5.1f}' for e in ('18','19-21','22-23','24-26') if (S.era==e).sum()>=20)
        print(f'{tf:4s} {len(S):7d} {(1-S.true.mean())*100:6.1f}% {S.bars.median():7.0f}  | {es}')
