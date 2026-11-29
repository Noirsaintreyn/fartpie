import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
d=pd.read_csv('/home/claude/nqdrive/NQ_1m_ETH.csv',parse_dates=['timestamp']).set_index('timestamp')
d=d[d.index>='2017-06-01']
b=d.resample('15min').agg(open=('open','first'),high=('high','max'),low=('low','min'),close=('close','last')).dropna()
G=pd.read_pickle('/tmp/cyc/reg.pkl').set_index('t'); b=b.join(G.reg,how='inner')
# RTH 1m for profiles
r=d.between_time('09:30','15:59'); r=r[r.volume>0]; BW=0.0005
lp=np.log(r.close.values); ix=np.floor(lp/BW).astype(int); day=r.index.normalize().values
prof={}; va={}
for dd in np.unique(day):
    m=day==dd; i=ix[m]; v=r.volume.values[m]; lo=i.min(); s=np.bincount(i-lo,weights=v); prof[dd]=(lo,s)
    k=int(s.argmax()); tot=s.sum(); a=k; z=k; acc=s[k]
    while acc<0.7*tot and (a>0 or z<len(s)-1):
        up=s[z+1:z+3].sum() if z<len(s)-1 else -1; dn=s[max(a-2,0):a].sum() if a>0 else -1
        if up>=dn: z=min(z+2,len(s)-1); acc=s[a:z+1].sum()
        else: a=max(a-2,0); acc=s[a:z+1].sum()
    va[dd]=(np.exp((lo+a)*BW),np.exp((lo+z+1)*BW))
days=np.array(sorted(prof)); print(len(days),'RTH sessions')
def comp(pos,n=5):
    ds=days[max(0,pos-n):pos]; lo=min(prof[x][0] for x in ds); hi=max(prof[x][0]+len(prof[x][1]) for x in ds); c=np.zeros(hi-lo)
    for x in ds: l,s=prof[x]; c[l-lo:l-lo+len(s)]+=s
    return lo,c
def va_of(lo,c):
    k=int(c.argmax()); tot=c.sum(); a=z=k; acc=c[k]
    while acc<0.7*tot and (a>0 or z<len(c)-1):
        up=c[z+1:z+3].sum() if z<len(c)-1 else -1; dn=c[max(a-2,0):a].sum() if a>0 else -1
        if up>=dn: z=min(z+2,len(c)-1)
        else: a=max(a-2,0)
        acc=c[a:z+1].sum()
    return np.exp((lo+a)*BW),np.exp((lo+z+1)*BW)
def lvns(lo,c):
    from scipy.ndimage import gaussian_filter1d
    s=gaussian_filter1d(c,3); nz=s[s>0]; thr=0.6*np.median(nz); out=[]
    for j in range(1,len(s)-1):
        if s[j]<s[j-1] and s[j]<=s[j+1] and s[j]<thr and s[j]>0: out.append(np.exp((lo+j+.5)*BW))
    return out
tr=b.close.rolling(2).apply(lambda x:0,raw=True)  # placeholder
h,l,cl=b.high.values,b.low.values,b.close.values; pc=np.r_[cl[0],cl[:-1]]
atr=pd.Series(np.maximum.reduce([h-l,abs(h-pc),abs(l-pc)])).rolling(14).mean().values
reg=b.reg.values; op=b.open.values; idx=b.index
chg=np.flatnonzero((reg[1:]!=reg[:-1])&(reg[1:]!=0)&(reg[:-1]!=0))+1
rows=[]
dpos={x:i for i,x in enumerate(days)}
for n_,i in enumerate(chg):
    if i+2>=len(b) or np.isnan(atr[i]): continue
    side=reg[i]; e=i+1; xx=chg[n_+1]+1 if n_+1<len(chg) else None
    if xx is None or xx>=len(b): continue
    pts=(op[xx]-op[e])*side
    dd=idx[i].normalize(); pos=np.searchsorted(days,np.datetime64(dd)); 
    if pos<5: continue
    pv=va[days[pos-1]]                              # prior session VA
    lo,c=comp(pos); cv=va_of(lo,c); lv=lvns(lo,c); px=cl[i]; a=atr[i]
    near=lambda lvl:abs(px-lvl)<=a
    rows.append(dict(t=idx[i],side=side,pts=pts,
        A_ext=(near(pv[0]) if side==1 else near(pv[1])),                 # long at prior-day VAL / short at VAH
        B_ext=(near(cv[0]) if side==1 else near(cv[1])),                 # 5-day composite VA
        LVN=any(near(x) for x in lv),
        A_in=(pv[0]<px<pv[1])))
R=pd.DataFrame(rows); R['era']=np.where((R.t.dt.year>=2019)&(R.t.dt.year<=2021),'A 2019-21','B 2017-18+2022-26'); R.to_pickle('/tmp/cyc/vaflip.pkl'); print(len(R),'flip trades')
rng=np.random.default_rng(1)
def line(m,nm):
    out=[]
    for era in ('A 2019-21','B 2017-18+2022-26'):
        g=R[m&(R.era==era)]; base=R[(R.era==era)]
        if len(g)<10: out.append(f'{era}: n={len(g)}'); continue
        t=g.pts.mean()/(g.pts.std()/np.sqrt(len(g))); 
        null=np.array([base.pts.sample(len(g),random_state=int(s)).mean() for s in rng.integers(0,1e9,500)]); p=(null>=g.pts.mean()).mean() if g.pts.mean()>base.pts.mean() else (null<=g.pts.mean()).mean()
        out.append(f'{era}: n={len(g):4d} mean {g.pts.mean():+7.1f} med {g.pts.median():+6.1f} win {(g.pts>0).mean():4.0%} t {t:+4.1f} (all flips {base.pts.mean():+6.1f}) perm p {p:.3f}')
    print(f'{nm:<26}'+'  |  '.join(out))
for sd,nm in ((1,'LONG'),(-1,'SHORT')):
    s=R.side==sd
    line(s,nm+' all flips'); line(s&R.A_ext,nm+' at prior-day VA edge'); line(s&R.B_ext,nm+' at 5d-comp VA edge'); line(s&R.LVN,nm+' at 5d LVN'); line(s&R.A_in,nm+' inside prior VA')
