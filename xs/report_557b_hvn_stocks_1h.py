import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/claude/fartpie/xs'); sys.path.insert(0,'/home/claude/fartpie')
from vector_pine import run_state_machine
from scipy.ndimage import gaussian_filter1d
BW=0.002
def prof_day(g):
    lo_p=np.log(g.low.values); hi_p=np.log(g.high.values); v=g.volume.values
    i0=np.floor(lo_p/BW).astype(int); i1=np.floor(hi_p/BW).astype(int); lo=i0.min(); s=np.zeros(i1.max()-lo+1)
    for a,b,vv in zip(i0,i1,v): s[a-lo:b-lo+1]+=vv/(b-a+1)
    return lo,s
def comp(P,days,pos,n):
    ds=days[max(0,pos-n):pos]; lo=min(P[x][0] for x in ds); hi=max(P[x][0]+len(P[x][1]) for x in ds); c=np.zeros(hi-lo)
    for x in ds: l,s=P[x]; c[l-lo:l-lo+len(s)]+=s
    return lo,c
def hvns(lo,c):
    s=gaussian_filter1d(c,2); nz=s[s>0]; thr=1.4*np.median(nz); out=[]
    for j in range(1,len(s)-1):
        if s[j]>s[j-1] and s[j]>=s[j+1] and s[j]>thr: out.append(np.exp((lo+j+.5)*BW))
    return out
rows=[]
for f in sorted(glob.glob('/home/claude/fartpie/data/yahoo/h1/*.parquet')):
    tk=f.split('/')[-1][:-8]; d=pd.read_parquet(f).dropna(); d=d[d.volume>0]
    if len(d)<500: continue
    H=d.reset_index().rename(columns={'Datetime':'datetime'}); H.columns=[c.lower() for c in H.columns]
    reg,lv,atr,_=run_state_machine(H[['datetime','open','high','low','close']]); reg=np.asarray(reg)
    day=H.datetime.dt.normalize().values; days=np.unique(day); P={x:prof_day(H[day==x]) for x in days}
    cl=H.close.values; op=H.open.values; h=H.high.values; l=H.low.values; pc=np.r_[cl[0],cl[:-1]]
    a14=pd.Series(np.maximum.reduce([h-l,abs(h-pc),abs(l-pc)])).rolling(14).mean().values
    chg=np.flatnonzero((reg[1:]==1)&(reg[:-1]!=1))+1
    for i in chg:
        # exit = next bar where regime leaves +1
        j=i
        while j<len(reg) and reg[j]==1: j+=1
        if j+1>=len(reg) or i+1>=len(reg) or np.isnan(a14[i]): continue
        pos=np.searchsorted(days,day[i]); 
        if pos<20: continue
        px=cl[i]; a=a14[i]; near=lambda L:abs(px-L)<=a
        hv={n:hvns(*comp(P,days,pos,n)) for n in (1,5,20)}
        ret=op[j+1]/op[i+1]-1 if True else 0
        rows.append(dict(tk=tk,t=H.datetime.iloc[i],ret=ret,H1=any(near(x) for x in hv[1]),H5=any(near(x) for x in hv[5]),H20=any(near(x) for x in hv[20])))
R=pd.DataFrame(rows); R.to_pickle('/tmp/cyc/stk.pkl'); print(len(R),R.tk.nunique())
R['era']=np.where(R.t<'2025-01-01','2023-12..2024','2025-26'); R['n']=R[['H1','H5','H20']].sum(1)
rng=np.random.default_rng(3)
def line(m,nm):
    out=[]
    for era in ('2023-12..2024','2025-26'):
        g=R[m&(R.era==era)]; b=R[R.era==era]
        if len(g)<15: out.append(f'{era}: n={len(g)}'); continue
        null=np.array([b.ret.sample(len(g),random_state=int(s)).mean() for s in rng.integers(0,1e9,500)]); mu=g.ret.mean()
        p=(null>=mu).mean() if mu>b.ret.mean() else (null<=mu).mean()
        out.append(f'{era}: n={len(g):4d} mean {mu:+6.2%} med {g.ret.median():+6.2%} win {(g.ret>0).mean():4.0%} (all flips {b.ret.mean():+6.2%}) perm p {p:.3f}')
    print(f'{nm:<22}'+'  |  '.join(out))
line(R.ret.notna(),'all 1H flips')
for c in ('H1','H5','H20'): line(R[c],'at '+c+' HVN')
line(R.n>=2,'HVN on >=2 windows'); line(R.n==3,'HVN on all 3'); line(R.n==0,'no HVN near')
