"""Report 553 (Nov 28 2026): Rey: (A) is there a better volatility measure than ATRP for the small-cap flips; (B) we have a health strategy (R&D intensity) - is there one for ENERGY and MINING. DECLARED BEFORE RESULTS.
(A) Estimators at the flip-day close, all from daily bars: ATR14/price (baseline), ATR60/price (slower), RV20 and RV60 (std of daily log returns), YZ20 (Yang-Zhang 20d), PARK20 (Parkinson high-low 20d), RNG252 ((252d high - 252d low)/price), BLEND (mean rank of ATR14, ATR60, YZ20). Mechanism: runner odds scale with the vol expected over the next weeks; the more efficient and slower-moving estimator should predict better. Outcomes: runner (peak >= +100%), reach +50%, rank corr with PEAK. Metric: AUC for runner and reach+50 by era 2019-21 | 2022+, chosen on TRAIN; incremental: average within-ATR14-tercile rho of each alternative with runner. Pass: an alternative beats ATR14 AUC in BOTH eras by >= .01 with the within-tercile rho positive both eras.
(B) Hypothesis (mechanism: a commodity-price regime drives the sector's small caps, the way R&D intensity drives health catalysts): ENERGY flips (n123) with the oil-and-gas ETF XOP (XLE as a check) and MINING flips (n146) with XME: trailing 20d ETF return at the flip close (top vs bottom third, train cuts) and ETF above its 50d mean. Gold/copper/oil futures data only start 2024 (cannot split), so ETFs are the proxy. Outcomes by era: runner rate, reach +50, mean/median r, perm p vs random same-size draws within the sector (3000). R&D-style company fundamentals (reserves, capex, exploration spend) are not in our data (stated). 4 sector tests x 1 metric family; Bonferroni .0125 on the main reach+50 contrast.
"""
import pandas as pd, numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
f=pd.read_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/flips517.pkl'); f['d']=pd.to_datetime(f.d); D=pd.read_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/wide_daily_ohlcv.pkl'); rows=[]
for tk,g in f.groupby('tk'):
    q=D.get(tk)
    if q is None: continue
    q=q.dropna(subset=['close']).copy(); q.index=pd.DatetimeIndex(q.index).astype('datetime64[ns]'); c=q.close; pc=c.shift(); tr_=pd.concat([q.high-q.low,(q.high-pc).abs(),(q.low-pc).abs()],axis=1).max(axis=1); lr=np.log(c/pc)
    on=np.log(q.open/pc); oc=np.log(c/q.open); hh=np.log(q.high/q.open); ll=np.log(q.low/q.open); rs=hh*(hh-oc)+ll*(ll-oc); n=20; kk=.34/(1.34+(n+1)/(n-1))
    F=pd.DataFrame(dict(ATR14=tr_.rolling(14).mean()/c,ATR60=tr_.rolling(60).mean()/c,RV20=lr.rolling(20).std(),RV60=lr.rolling(60).std(),YZ20=np.sqrt((on.rolling(n).var()+kk*oc.rolling(n).var()+(1-kk)*rs.rolling(n).mean()).clip(lower=1e-12)),PARK20=np.sqrt((np.log(q.high/q.low)**2).rolling(20).mean()/(4*np.log(2))),RNG252=(c.rolling(252,min_periods=120).max()-c.rolling(252,min_periods=120).min())/c))
    rows.append(g.merge(F,left_on='d',right_index=True))
G=pd.concat(rows).dropna(subset=['ATR14','ATR60','RV20','RV60','YZ20','PARK20','RNG252']); G['run']=(G.PEAK>=1).astype(int); G['r50']=(G.PEAK>=.5).astype(int); G['yr']=G.d.dt.year; trm=G.yr.between(2019,2021); tem=G.yr>=2022
G['BLEND']=G[['ATR14','ATR60','YZ20']].rank(pct=True).mean(axis=1); ests=['ATR14','ATR60','RV20','RV60','YZ20','PARK20','RNG252','BLEND']; G['t3']=pd.qcut(G.ATR14.rank(method='first'),3,labels=False)
print('flips',len(G),'| AUC for runner (peak>=+100%) and reach +50%, train 2019-21 | test 2022+ ; within-ATR14-tercile rho with runner')
for e in ests:
    o=[]
    for mk in (trm,tem): x=G[mk]; o.append((roc_auc_score(x.run,x[e]),roc_auc_score(x.r50,x[e])))
    wr=[np.mean([spearmanr(G[mk&(G.t3==k)][e],G[mk&(G.t3==k)].run).correlation for k in range(3)]) for mk in (trm,tem)]
    print(f'  {e:7} runner AUC {o[0][0]:.3f} | {o[1][0]:.3f}   reach50 AUC {o[0][1]:.3f} | {o[1][1]:.3f}   within-tercile rho {wr[0]:+.3f} | {wr[1]:+.3f}')
print('\n(B) sector commodity regime')
ETF={}
for k in ('XOP','XLE','XME'):
    e=D[k].copy(); e.index=pd.DatetimeIndex(e.index).astype('datetime64[ns]'); ETF[k]=pd.DataFrame(dict(R20=e.close/e.close.shift(20)-1,A50=(e.close>e.close.rolling(50).mean()).astype(float)))
rng=np.random.default_rng(13)
def block(sec,etf):
    S=G[G.sector==sec].copy(); E=ETF[etf].reindex(S.d,method='ffill'); S['R20']=E.R20.values; S['A50']=E.A50.values; st=S.yr.between(2019,2021); se=S.yr>=2022
    print(f'\n{sec} (n{len(S)}) vs {etf}: runner rate train {S[st].run.mean():.0%} | test {S[se].run.mean():.0%}; reach50 {S[st].r50.mean():.0%} | {S[se].r50.mean():.0%}')
    lo,hi=S.loc[st,'R20'].quantile([1/3,2/3])
    for lab,m in (('ETF 20d return TOP third',S.R20>hi),('ETF 20d return BOT third',S.R20<=lo),('ETF above 50d',S.A50==1),('ETF below 50d',S.A50==0)):
        o=[]
        for nm,mk in (('tr',st),('te',se)):
            x=S[m&mk]; b=S[mk]
            if len(x)<8: o.append(f'n{len(x)} few'); continue
            null=np.array([b.sample(len(x),random_state=int(rng.integers(1e9))).r50.mean() for _ in range(1500)]); o.append(f'n{len(x):3d} runner {x.run.mean()*100:3.0f}% reach50 {x.r50.mean()*100:3.0f}% (p {(null>=x.r50.mean()).mean():.2f}) mean r {x.r.mean()*100:+5.0f}% med {x.r.median()*100:+4.0f}%')
        print(f'  {lab:26} '+' | '.join(o))
block('ENERGY','XOP'); block('ENERGY','XLE'); block('MINING','XME')
