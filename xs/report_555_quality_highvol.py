"""Nov 28 2026 (Rey): does company quality (fundamentals) separate good high-vol sub-$5 flips from bad ones?
Hypothesis: a violent move in a financially sound company skews up (real repricing), in a broke one it skews down (dilution/collapse), so quality should raise
P(reach +50%) and cut the share of deep losers, MOST among high-ATRP flips. Mechanism: solvency and cash generation limit dilution and distress selling.
Declared tags (point in time: latest annual with filed <= flip date, end within 18 months): NI>0, CFO>0, EQ>0, REVG (revenue up vs prior FY). QS = count true of the tags available.
Declared trials: 4 tags + QS>=3 vs QS<=1 = 5 (Bonferroni alpha .01). Train 2019-21, test 2022+. Outcomes from flip_history.csv: reach +50% (PEAK), runner (PEAK>=1), r at vector exit, share r<=-20%."""
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
S='/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad'
F=pd.read_csv('flip_history.csv',parse_dates=['d'])
x=pd.read_parquet(S+'/sec_small.parquet'); x=x[(x.fp=='FY')&x.kind.isin(['ni','cfo','eq','rev'])].copy()
x['end']=pd.to_datetime(x.end); x['filed']=pd.to_datetime(x.filed)
x=x.sort_values('filed').drop_duplicates(['tk','kind','end']).rename(columns={'val':'v'})[['tk','kind','end','filed','v']]
A=pd.read_parquet(S+'/sec_annual.parquet'); A['end']=pd.to_datetime(A.end); A['filed']=pd.to_datetime(A.filed)
a=A.melt(id_vars=['ticker','end','filed'],value_vars=['ni','cfo','eq','rev'],var_name='kind',value_name='v').dropna(subset=['v']).rename(columns={'ticker':'tk'})
X=pd.concat([x,a]).sort_values('filed').drop_duplicates(['tk','kind','end']).reset_index(drop=True)
rows=[]
for tk,d in zip(F.tk,F.d):
    g=X[(X.tk==tk)&(X.filed<=d)&(X.end>=d-pd.Timedelta(days=548))]; r={}
    for k in ('ni','cfo','eq'):
        h=g[g.kind==k].sort_values('end')
        r[k]=(h.v.iloc[-1]>0) if len(h) else np.nan
    h=g[g.kind=='rev'].sort_values('end')
    r['rev']=(h.v.iloc[-1]>h.v.iloc[-2]) if len(h)>1 else np.nan
    rows.append(r)
Q=pd.DataFrame(rows); F=pd.concat([F.reset_index(drop=True),Q],axis=1)
F['n_av']=Q.notna().sum(1); F['QS']=Q.sum(1,skipna=True); F=F[F.n_av>=2].copy()
F['era']=np.where(F.d<'2022-01-01','2019-21','2022-26'); F['hv']=F.ATRP>=F[F.era=='2019-21'].ATRP.quantile(2/3)   # high-ATRP cut frozen on train
F['r50']=F.PEAK>=.5; F['run']=F.PEAK>=1; F['deep']=F.r<=-.2
print(f'flips with >=2 quality fields: {len(F)} of 1504 ({F.tk.nunique()} names); high-ATRP cut {F[F.era=="2019-21"].ATRP.quantile(2/3):.4f}')
def tab(m,nm):
    out=[]
    for era in ('2019-21','2022-26'):
        z=F[m&(F.era==era)]
        out.append(f'{era}: n={len(z):4d} r50={z.r50.mean():5.1%} run={z.run.mean():5.1%} meanr={z.r.mean():+6.1%} medr={z.r.median():+6.1%} deep={z.deep.mean():5.1%}')
    print(f'  {nm:<26}'+' | '.join(out))
for scope,m0 in (('ALL flips',F.d>'2000'),('HIGH-ATRP flips',F.hv)):
    print('\n'+scope)
    tab(m0,'all')
    for k,nm in (('ni','NI>0'),('cfo','CFO>0'),('eq','EQ>0'),('rev','REV up')):
        tab(m0&(F[k]==True),nm+' true'); tab(m0&(F[k]==False),nm+' false')
    tab(m0&(F.QS>=3),'QS>=3'); tab(m0&(F.QS<=1),'QS<=1')
print('\nsignificance of r50 difference, QS>=3 vs QS<=1, by era (two-prop z, alpha .01):')
for sc,m0 in (('all',F.d>'2000'),('high-ATRP',F.hv)):
    for era in ('2019-21','2022-26'):
        a_=F[m0&(F.era==era)&(F.QS>=3)].r50; b_=F[m0&(F.era==era)&(F.QS<=1)].r50
        p=(a_.sum()+b_.sum())/(len(a_)+len(b_)); z=(a_.mean()-b_.mean())/np.sqrt(p*(1-p)*(1/len(a_)+1/len(b_))) if len(a_) and len(b_) else np.nan
        print(f'  {sc:<10}{era}: {a_.mean():.1%} (n {len(a_)}) vs {b_.mean():.1%} (n {len(b_)})  z={z:+.2f}')
