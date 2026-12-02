"""Report 599 (Dec 2 2026): Rey: test high-volume flips after drops, or high buy volume. DECLARED BEFORE RESULTS.
Hypothesis (capitulation absorbed): a flip that comes after a deep drop (DROP = (20-day high - flip close)/ATR, top third by train) on high volume (VOLR top third) means forced selling was absorbed and shorts cover, so the wave reaches further than the pooled ladder. 'Buy volume' has no tape on daily bars; proxies: BUYV = VOLR x CLV, CLV=(close-low)/(high-low) (up-volume share of the day's range); CMF3 = 3-day sum(vol*CLV)/sum(vol). Cells (top third cut on train 2019-21): V (VOLR), B (BUYV), A (DROP), V&A, B&A, B&V&A. Metrics vs the rest: P(>=3 ATR), P(>=8 ATR), win share and median/mean r (vector exit), by era 2019-21 | 2022-23 | 2024+; Brier of a cell-specific ladder (fit train) vs flat on test. A lead needs the same sign vs the rest in all three eras and test Brier < flat.
"""
import pandas as pd, numpy as np
S='/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'; G=pd.read_pickle(S+'feat596.pkl'); D=pd.read_pickle(S+'ext/wide_daily_ohlcv.pkl'); rows=[]
for tk,g in G.groupby('tk'):
    q=D[tk].dropna(subset=['close']).copy(); q.index=pd.DatetimeIndex(q.index); pc=q.close.shift(); atr=pd.concat([q.high-q.low,(q.high-pc).abs(),(q.low-pc).abs()],axis=1).max(axis=1).rolling(14).mean()
    clv=((q.close-q.low)/(q.high-q.low).replace(0,np.nan)).clip(0,1); mf=(q.volume*clv).rolling(3).sum()/q.volume.rolling(3).sum()
    x=pd.DataFrame(dict(DROP=(q.high.rolling(20).max()-q.close)/atr,CLV=clv,CMF3=mf),index=q.index); rows.append(g.merge(x,left_on='d',right_index=True))
G=pd.concat(rows).dropna(subset=['DROP','CLV','CMF3','VOLR','PA']); G['BUYV']=G.VOLR*G.CLV; tr0=G[G.yr.between(2019,2021)]
hi=lambda c:G[c]>=tr0[c].quantile(2/3); G['V']=hi('VOLR'); G['B']=hi('BUYV'); G['A']=hi('DROP'); G['C']=hi('CMF3'); G['VA']=G.V&G.A; G['BA']=G.B&G.A; G['BVA']=G.B&G.V&G.A; G['CA']=G.C&G.A
G['era']=np.where(G.yr<=2021,'19-21',np.where(G.yr<=2023,'22-23','24+')); print(f'flips {len(G)}  train cut DROP>={tr0.DROP.quantile(2/3):.1f} ATR, VOLR>={tr0.VOLR.quantile(2/3):.2f}, BUYV>={tr0.BUYV.quantile(2/3):.2f}; corr(DROP,VOLR) {G.DROP.corr(G.VOLR):.2f}')
def line(m):
    out=[]
    for e in ('19-21','22-23','24+'):
        a=G[(G.era==e)&m]; b=G[(G.era==e)&~m]
        out.append(f'{e}: n {len(a):3d} P3 {(a.PA>=3).mean()*100:3.0f}/{(b.PA>=3).mean()*100:3.0f} P8 {(a.PA>=8).mean()*100:3.0f}/{(b.PA>=8).mean()*100:3.0f} win {(a.r>0).mean()*100:3.0f}/{(b.r>0).mean()*100:3.0f} med r {a.r.median()*100:+5.1f}/{b.r.median()*100:+5.1f} mean r {a.r.mean()*100:+5.1f}/{b.r.mean()*100:+5.1f}')
    return '\n    '.join(out)
for c,nm in (('V','V high volume'),('B','B high buy-vol proxy'),('A','A after a drop'),('C','C CMF3 high'),('VA','V&A volume after drop'),('BA','B&A buy-vol after drop'),('CA','C&A'),('BVA','B&V&A')): print(f' {nm}  (cell/rest)\n    '+line(G[c]))
tr=G[G.yr.between(2019,2021)]; te=G[G.yr>=2022]; XS=[1,2,3,5,8,13]
def brier(key):
    t=0
    for x in XS:
        p={k:(tr[tr[key]==k].PA>=x).mean() for k in tr[key].unique()}; pr=te[key].map(p).fillna((tr.PA>=x).mean()).values; t+=((pr-(te.PA.values>=x))**2).mean()
    return t
G['f']=False; tr=G[G.yr.between(2019,2021)]; te=G[G.yr>=2022]; b0=brier('f'); print(f'\nBrier test FLAT {b0:.4f}: '+'  '.join(f'{k} {brier(k):.4f} ({(brier(k)/b0-1)*100:+.1f}%)' for k in ('V','B','A','C','VA','BA','CA','BVA')))
