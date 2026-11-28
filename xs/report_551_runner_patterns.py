"""Report 551 (Nov 28 2026): Rey: look at the huge plays (runner = peak >= +100% before the vector exit, n 197) for patterns we have NOT tested; news does not explain them. DECLARED BEFORE RESULTS (exploration with a confirm gate, because pattern-mining on 197 events overfits).
Untested pre-flip features, all known at the flip-day close, from daily bars only: PLOW = close / 252d low (how far off the bottom), DD252 = close / 252d high - 1, R60 / R20 = 60d / 20d return, COMP = ATR20 / ATR100 (volatility contraction), VDRY = mean volume 20d / mean volume 100d (dry-up), DVOL = 20d median dollar volume (liquidity), PX = price, SPIKE = max single-day volume in the prior 60d / 20d mean (did a catalyst spike already happen), BASE = days since the stock last closed >= 20% above its price (time in a base), GAPS = count of +10% close days in the prior 60d, WAVE = number of flips in the universe in the prior 5 sessions (speculative wave), SECT5 = other flips in the same sector in the prior 10 sessions.
Method: feature chosen as a candidate only if rank correlation with runner (0/1) has permutation p < .05 in TRAIN 2019-21 AND same sign; then confirmed on TEST 2022+ at p < .05 / (number of candidates) (Bonferroni). Also report top-third vs bottom-third runner rate and the case list of the 15 biggest runners. Descriptive: runner rate by sector and by month (clustering). Controls: partial out nothing here; ATRP / grade overlap reported as Spearman with ATRP.
"""
import pandas as pd, numpy as np
from scipy.stats import spearmanr
f=pd.read_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/flips517.pkl'); f['d']=pd.to_datetime(f.d); D=pd.read_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/wide_daily_ohlcv.pkl'); rows=[]
for tk,g in f.groupby('tk'):
    q=D.get(tk)
    if q is None: continue
    q=q.dropna(subset=['close']).copy(); q.index=pd.DatetimeIndex(q.index).astype('datetime64[ns]'); c=q.close; v=q.volume.astype(float); pc=c.shift(); tr_=pd.concat([q.high-q.low,(q.high-pc).abs(),(q.low-pc).abs()],axis=1).max(axis=1)
    F=pd.DataFrame(dict(PLOW=c/c.rolling(252,min_periods=120).min(),DD252=c/c.rolling(252,min_periods=120).max()-1,R60=c/c.shift(60)-1,R20=c/c.shift(20)-1,COMP=tr_.rolling(20).mean()/tr_.rolling(100).mean(),VDRY=v.rolling(20).mean()/v.rolling(100).mean(),DVOL=(c*v).rolling(20).median(),SPIKE=v.rolling(60).max().shift()/v.rolling(20).mean().shift(),GAPS=((c/pc-1)>=.10).rolling(60).sum().shift()))
    up=(c>=c.shift(1)*1.0)  # placeholder not used
    hh=c.expanding().max(); F['BASE']=[np.nan]*len(F)
    arr=c.values; base=np.full(len(arr),np.nan)
    for i in range(len(arr)):
        if i<60: continue
        w=arr[max(0,i-500):i+1]; ok=np.where(arr[max(0,i-500):i+1]>=arr[i]*1.2)[0]; base[i]=(len(w)-1-ok[-1]) if len(ok) else 500
    F['BASE']=base; rows.append(g.merge(F,left_on='d',right_index=True))
G=pd.concat(rows); G['run']=(G.PEAK>=1).astype(int); G['yr']=G.d.dt.year; G['PX']=G.px
fl=G.groupby('d').size(); alld=pd.DatetimeIndex(sorted(fl.index)); G['WAVE']=[fl[(fl.index<d)&(fl.index>=d-pd.Timedelta(days=7))].sum() for d in G.d]
G['SECT5']=[((G.sector==s)&(G.d<d)&(G.d>=d-pd.Timedelta(days=14))).sum() for s,d in zip(G.sector,G.d)]
trm=G.yr.between(2019,2021); tem=G.yr>=2022; feats=['PLOW','DD252','R60','R20','COMP','VDRY','DVOL','SPIKE','BASE','GAPS','PX','WAVE','SECT5']; rng=np.random.default_rng(11)
def rho_p(x,y,n=1500):
    ok=np.isfinite(x)&np.isfinite(y); x,y=x[ok],y[ok]; r=spearmanr(x,y).correlation; null=np.array([spearmanr(x,rng.permutation(y)).correlation for _ in range(n)]); return r,(np.abs(null)>=abs(r)).mean(),ok.sum()
print('flips',len(G),'runners',int(G.run.sum()),'| runner rate train',round(G[trm].run.mean(),3),'test',round(G[tem].run.mean(),3))
print('feature        TRAIN rho (p)   TEST rho (p)   | runner rate TOP third vs BOTTOM third (train cut) train | test   | corr with ATRP')
cand=[]
for ft in feats:
    a=rho_p(G.loc[trm,ft].values.astype(float),G.loc[trm,'run'].values.astype(float)); b=rho_p(G.loc[tem,ft].values.astype(float),G.loc[tem,'run'].values.astype(float)); lo,hi=G.loc[trm,ft].quantile([1/3,2/3]); o=[]
    for mk in (trm,tem): x=G[mk]; o.append(f"{x[x[ft]>hi].run.mean()*100:3.0f}% vs {x[x[ft]<=lo].run.mean()*100:3.0f}%")
    ca=spearmanr(G[ft],G.ATRP,nan_policy='omit').correlation; flag='  <-- candidate' if a[1]<.05 and np.sign(a[0])==np.sign(b[0]) else ''
    if flag: cand.append((ft,b[1]))
    print(f'  {ft:7} {a[0]:+.3f} ({a[1]:.3f})  {b[0]:+.3f} ({b[1]:.3f})  | {o[0]} | {o[1]} | {ca:+.2f}{flag}')
print('candidates',[c[0] for c in cand],'confirm threshold p <',round(.05/max(len(cand),1),4),'->',[c[0] for c in cand if c[1]<.05/max(len(cand),1)])
print('\nRunner rate by sector:',G.groupby('sector').run.agg(['size','mean']).round(2).T.to_dict())
m=G.groupby(G.d.dt.to_period('Q')).run.agg(['size','mean']); print('runner rate by quarter (n>=25):',{str(k):f'{v["mean"]:.0%}' for k,v in m[m['size']>=25].iterrows()})
R=G[G.run==1].nlargest(15,'PEAK'); print('\nTop 15 runners:'); print(R[['tk','d','px','PEAK','r','sector','PLOW','DD252','R60','VDRY','SPIKE','BASE']].round(2).to_string(index=False))
