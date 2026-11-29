import numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as swv
d=pd.read_csv('/home/claude/nqdrive/NQ_1m_ETH.csv',parse_dates=['timestamp']).set_index('timestamp')
c=d.close.resample('15min').last().dropna(); c=c[c.index>='2017-06-01']
r=c.diff().abs()/c; bad=(r>0.02).values; print(len(c),'15m bars', c.index[0],c.index[-1],' jumps>2%:',bad.sum())
x=c.values.astype(float); n=len(x); W=256; PMIN,PMAX=8,120
win=np.hanning(W); freqs=np.fft.rfftfreq(W); per=1/np.maximum(freqs,1e-9)
ok=(per>=PMIN)&(per<=PMAX)
step=4; idx=np.arange(W,n-40,step)
D=np.full(len(idx),np.nan); S=np.full(len(idx),np.nan)
for j in range(0,len(idx),20000):
    ii=idx[j:j+20000]; seg=swv(x,W)[ii-W]            # window ending at ii-1
    seg=seg-seg.mean(1,keepdims=True); t=np.arange(W); 
    # remove linear trend
    A=np.vstack([t,np.ones(W)]).T; coef=np.linalg.lstsq(A,seg.T,rcond=None)[0]; seg=seg-(A@coef).T
    P=np.abs(np.fft.rfft(seg*win,axis=1))**2; P[:,~ok]=0
    k1=P.argmax(1); D[j:j+20000]=per[k1]
    P2=P.copy()
    for m,k in enumerate(k1): P2[m,max(0,k-2):k+3]=0   # drop the dominant peak and its neighbours
    # sub-cycle: strongest remaining peak with period < dominant
    for m in range(len(ii)):
        msk=per<D[j+m]*0.9; row=np.where(msk,P2[m],0); S[j+m]=per[row.argmax()] if row.max()>0 else np.nan
ratio=S/D
# harmonic: nearest D/n (n=2..4), relative distance
ns=np.array([2,3,4]); H=D[:,None]/ns[None,:]; rel=(S[:,None]-H)/H; jn=np.abs(rel).argmin(1); dist=rel[np.arange(len(rel)),jn]
yes=np.abs(dist)<=0.11
print('P(harmonic yes, tol 11%, n=2..4):',np.nanmean(yes).round(3),' D median',np.nanmedian(D),' S median',np.nanmedian(S))
# forecast of next H=round(S/4) bars from sinusoid fit at period S over last L=3S bars
def fc(Pd,i):
    L=int(max(24,round(3*Pd))); 
    if i-L<0: return np.nan,0
    y=x[i-L:i]; t=np.arange(L); w=2*np.pi/Pd
    A=np.c_[np.cos(w*t),np.sin(w*t),t,np.ones(L)]; b=np.linalg.lstsq(A,y,rcond=None)[0]
    h=max(2,int(round(Pd/4))); f=lambda k:b[0]*np.cos(w*k)+b[1]*np.sin(w*k)
    return f(L-1+h)-f(L-1),h
out=[]
rng=np.random.default_rng(7); Ssh=S.copy(); rng.shuffle(Ssh)
for m,i in enumerate(idx):
    if np.isnan(S[m]): continue
    s,h=fc(S[m],i)
    sn,hn=fc(Ssh[m],i) if not np.isnan(Ssh[m]) else (np.nan,0)
    if i+h>=n or i+hn>=n: continue
    seg=bad[i:i+max(h,hn)+1].any()
    out.append((c.index[i],yes[m],D[m],S[m],np.sign(s),x[i+h-1]-x[i-1] if h else np.nan,np.sign(sn),x[i+hn-1]-x[i-1] if hn else np.nan,seg))
R=pd.DataFrame(out,columns=['t','yes','D','S','sg','real','sgn','realn','gap']); R=R[~R.gap]
R['yr']=R.t.dt.year; R['gain']=R.sg*R.real; R['gainn']=R.sgn*R.realn
R.to_pickle('/tmp/cyc/R.pkl'); print(len(R),'forecast points')
