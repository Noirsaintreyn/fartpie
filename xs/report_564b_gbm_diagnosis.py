import sys; sys.path.insert(0,'xs'); sys.path.insert(0,'.')
import numpy as np, pandas as pd, lightgbm as lgb, statsmodels.api as sm
import report_564_breakout_ranker_models as M
from brk_feats import BRK
D,X,base=M.load_small(); D=D.reset_index(drop=True); tr=(D.d<'2022-01-01').values; te=~tr; y=D.lab.values
Z=M.prep(D,base+BRK,tr); g=lgb.LGBMClassifier(num_leaves=7,n_estimators=200,learning_rate=.03,min_child_samples=40,subsample=.8,subsample_freq=1,colsample_bytree=.8,verbose=-1,random_state=1).fit(Z[tr],y[tr])
s=g.predict_proba(Z)[:,1]; cuts=np.quantile(s[tr],[1/3,2/3]); D['s']=s; D['g']=np.where(s>=cuts[1],'top',np.where(s<=cuts[0],'bot','mid')); T=D[te].copy()
T['win20']=(T.y_raw>.2).astype(float); T['lose20']=(T.y_raw<=-.2).astype(float)
print('test groups (cuts from train):'); 
for era,sel in (('test 2022+',T.d>='2022-01-01'),('2022-23',T.d.dt.year<=2023),('2024-26',T.d.dt.year>=2024)):
    for gname in ('top','mid','bot'):
        a=T[sel&(T.g==gname)]
        if len(a)==0: continue
        print(f'  {era:<11}{gname}: n={len(a):4d} mean win r {a.out.mean()*100:+6.2f}%  median r {a.y_raw.median()*100:+6.2f}%  raw mean {a.y_raw.mean()*100:+7.1f}%  r50 {a.r50.mean():.1%}  r>+20% {a.win20.mean():.1%}  r<=-20% {a.lose20.mean():.1%}  mean ATRP {a.ATRP.mean():.3f}')
imp=pd.Series(g.booster_.feature_importance('gain'),index=base+BRK).sort_values(ascending=False); print('top gain features:',', '.join(f'{k} {v/imp.sum():.0%}' for k,v in imp.head(10).items()))
# does it survive controlling ATRP (the frozen live selector)?
T2=T.copy(); T2['top']=(T2.g=='top').astype(float); T2['atrz']=(T2.ATRP-D.ATRP[tr].mean())/D.ATRP[tr].std()
f=sm.OLS(T2.out,sm.add_constant(T2[['top','atrz']])).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(T2.d)[0]}); print('OLS out ~ top + ATRP z (test, date-clustered): top',round(f.params['top']*100,2),'pp t',round(f.tvalues['top'],1),'| ATRP t',round(f.tvalues['atrz'],1))
print('corr(score, ATRP) test', round(np.corrcoef(T.s,T.ATRP)[0,1],2))
