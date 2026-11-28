"""Report 549 (Nov 28 2026): Rey: grade each small-cap flip by how many supporting tags it has (A = most). DECLARED BEFORE RESULTS.
Tags (cuts from train 2019-21, flip day): HA = ATRP top third; V = flip-day volume / 20d mean top third; F = candle body / ATR14 top third; HR = HEALTH with R&D/assets top group (RND_hi). Score = HA+V+F+HR (0-4); grade A >=3, B =2, C <=1. Compare: (1) outcome by grade, both eras; (2) the incremental tags: within HA / not HA, does the count of V+F+HR add (Spearman vs PEAK, month-clustered-free simple perm p)? Pass: monotonic A>B>C in peak>=50%/100% rate and mean/median r in BOTH eras AND the non-ATRP tags add inside ATRP strata. Outcomes: PEAK>=20/50/100%, mean and median r to vector exit, by era 2019-21 | 2022+.
"""
import pandas as pd, numpy as np
from scipy.stats import spearmanr
f=pd.read_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/flips517.pkl'); f['d']=pd.to_datetime(f.d); D=pd.read_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/wide_daily_ohlcv.pkl'); rows=[]
for tk,g in f.groupby('tk'):
    q=D.get(tk)
    if q is None: continue
    q=q.dropna(subset=['close']).copy(); q.index=pd.DatetimeIndex(q.index).astype('datetime64[ns]'); pc=q.close.shift(); a=pd.concat([q.high-q.low,(q.high-pc).abs(),(q.low-pc).abs()],axis=1).max(axis=1).rolling(14).mean()
    rows.append(g.merge(pd.DataFrame(dict(VOLR=q.volume/q.volume.shift().rolling(20).mean(),SB=(q.close-q.open).abs()/a)),left_on='d',right_index=True))
G=pd.concat(rows).dropna(subset=['VOLR','SB']); tr=G.yr.between(2019,2021); te=G.yr>=2022
G['HA']=(G.ATRP>G.loc[tr,'ATRP'].quantile(2/3)).astype(int); G['V']=(G.VOLR>G.loc[tr,'VOLR'].quantile(2/3)).astype(int); G['F']=(G.SB>G.loc[tr,'SB'].quantile(2/3)).astype(int); G['HR']=((G.sector=='HEALTH')&(G.RND_hi==1)).astype(int)
G['score']=G.HA+G.V+G.F+G.HR; G['grade']=np.where(G.score>=3,'A',np.where(G.score==2,'B','C'))
print('flips',len(G),'| score dist',G.score.value_counts().sort_index().to_dict(),'| tag shares',G[['HA','V','F','HR']].mean().round(2).to_dict())
def row(l,m):
    o=[]
    for nm,mk in (('tr',tr),('te',te)):
        x=G[m&mk]
        o.append(f'n{len(x):4d} peak20/50/100 {(x.PEAK>=.2).mean()*100:3.0f}/{(x.PEAK>=.5).mean()*100:3.0f}/{(x.PEAK>=1).mean()*100:3.0f}% mean {x.r.mean()*100:+5.0f} med {x.r.median()*100:+4.0f}' if len(x)>=8 else f'n{len(x):3d} few')
    print(f'  {l:26} '+' | '.join(o))
print('BY GRADE (2019-21 | 2022+)')
for gd in 'ABC': row('grade '+gd,G.grade==gd)
print('BY SCORE')
for s in range(5): row(f'score {s}',G.score==s)
print('\nATRP ONLY vs GRADE (is the grade better than top-ATRP alone?)'); row('top-ATRP (HA=1)',G.HA==1); row('grade A',G.grade=='A'); row('HA=1 & grade not A',(G.HA==1)&(G.grade!='A')); row('HA=0',G.HA==0)
print('\nINCREMENTAL: count of V+F+HR inside ATRP strata (Spearman with PEAK; perm p)')
rng=np.random.default_rng(5)
for lab,m in (('top-ATRP',G.HA==1),('not top-ATRP',G.HA==0)):
    for nm,mk in (('tr',tr),('te',te)):
        x=G[m&mk]; c=(x.V+x.F+x.HR).values; r=spearmanr(c,x.PEAK).correlation; null=[spearmanr(rng.permutation(c),x.PEAK).correlation for _ in range(1000)]
        print(f'  {lab:13} {nm} n{len(x):4d} rho {r:+.3f} perm p(rho>=) {(np.array(null)>=r).mean():.3f} | mean PEAK by count',{k:round(v*100) for k,v in x.groupby(c).PEAK.mean().items()})
