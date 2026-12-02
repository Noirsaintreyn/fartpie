"""Report 595 (Dec 2 2026): Rey: analyse Fractal-X's DESIGN for ideas to improve our model. DECLARED BEFORE RESULTS.
Two borrowable design features testable on daily flips:
 A) Scale-free tail. His targets are percentiles of a heavy-tailed peak distribution redrawn from the pivot as the wave progresses. If S(x)~x^-a (Pareto), P(reach 1.5y | reached y) is constant in y, so the ladder should be RE-ANCHORED to progress (remaining targets = current peak * k) rather than fixed at entry; and a<1 means the mean is tail-dominated, so a fixed take-profit is wrong (consistent with vector-exit-only). Test: fit a by era (train 2019-21, test 2022+) with the Hill/log-log slope on x in 1..13; check ratio S(2y)/S(y) flat in y within each era.
 B) Pivot-relative position = risk. His pivot is the reference all levels hang from; our pivot is the vector level, and entry-to-level distance DIST=(close-lev)/ATR is the vector-exit risk. Hypothesis: small DIST (tight stop, fresh flip right at the level) reaches more ATR than a stretched flip (mechanism: extension = late entry, wave partly spent). Also LEG = length of the bear run just before the flip (fix of the 593 NaN bug): long bear leg = more coiled. Tercile tilt, fit train, Brier on test vs FLAT; keep only if Brier < FLAT and train/test order agree.
"""
import pandas as pd, numpy as np, sys; sys.path.insert(0,'.')
from vector_pine import run_state_machine
S='/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'; f=pd.read_pickle(S+'flips517.pkl'); f['d']=pd.to_datetime(f.d); D=pd.read_pickle(S+'wide_daily_ohlcv.pkl'); XS=[1,2,3,5,8,13]; rows=[]
for tk,g in f.groupby('tk'):
    q=D.get(tk)
    if q is None: continue
    q=q.dropna(subset=['close']).copy(); q.index=pd.DatetimeIndex(q.index)
    try: reg,lev,atr,_=[np.asarray(z) for z in run_state_machine(q.reset_index().rename(columns={q.index.name or 'index':'datetime'}))]
    except Exception: continue
    runid=np.r_[0,np.cumsum(reg[1:]!=reg[:-1])]; size=pd.Series(runid).map(pd.Series(runid).value_counts()).values
    pos={d:i for i,d in enumerate(q.index)}
    for _,r in g.iterrows():
        i=pos.get(r.d)
        if i is None or i<2 or not(atr[i]>0) or not(lev[i]==lev[i]): continue
        prev=size[i-1] if reg[i-1]!=1 else np.nan
        rows.append(dict(tk=tk,yr=r.yr,PA=r.PEAK/r.ATRP,DIST=(q.close.iloc[i]-lev[i])/atr[i],LEG=prev))
G=pd.DataFrame(rows).dropna(subset=['PA','DIST']); tr=G[G.yr.between(2019,2021)]; te=G[G.yr>=2022]
print(f'rows train {len(tr)} test {len(te)}; LEG non-null {G.LEG.notna().mean():.0%}')
def S_(df,x): return (df.PA>=x).mean()
print('\nA) tail: S(x) and slope a (log-log, x=1..13); ratio S(2y)/S(y) for y=1,2.5,4 (Pareto -> constant = 2^-a)')
for nm,df in (('train',tr),('test',te)):
    s=np.array([S_(df,x) for x in XS]); a=-np.polyfit(np.log(XS),np.log(s),1)[0]; print(f' {nm}: S='+' '.join(f'{v:.2f}' for v in s)+f'  a={a:.2f}  2^-a={2**-a:.2f}  S(2)/S(1)={s[1]/s[0]:.2f}  S(5)/S(2.5)={S_(df,5)/S_(df,2.5):.2f}  S(8)/S(4)={S_(df,8)/S_(df,4):.2f}  S(13)/S(6.5)={S_(df,13)/S_(df,6.5):.2f}')
def terc(col,df=tr): c=df[col].quantile([1/3,2/3]).values; return np.searchsorted(c,G[col].values,side='right')
G['t_flat']=0; G['t_DIST']=terc('DIST'); 
if G.LEG.notna().mean()>.5: G['t_LEG']=np.where(G.LEG.isna(),-1,terc('LEG',tr.dropna(subset=['LEG'])))
tr=G[G.yr.between(2019,2021)]; te=G[G.yr>=2022]
def brier(key):
    tot=0
    for x in XS:
        p={k:S_(tr[tr[key]==k],x) for k in tr[key].unique()}; pr=te[key].map(p).fillna(S_(tr,x)).values; tot+=((pr-(te.PA.values>=x))**2).mean()
    return tot
base=brier('t_flat'); print(f'\nB) Brier vs FLAT {base:.4f}')
for k in [c for c in G.columns if c.startswith('t_') and c!='t_flat']: b=brier(k); print(f'  {k[2:]}: {b:.4f} ({(b/base-1)*100:+.2f}%)')
for k in [c for c in G.columns if c.startswith('t_') and c!='t_flat']:
    print(f' {k[2:]} P(>=3ATR) train|test by tercile:','  '.join(f'{v}: {S_(tr[tr[k]==v],3)*100:3.0f}|{S_(te[te[k]==v],3)*100:3.0f}%' for v in sorted(G[k].unique()) if (tr[k]==v).sum()>20))
print(' DIST tercile cuts (ATR):',tr.DIST.quantile([1/3,2/3]).round(2).tolist(),' median DIST train/test',round(tr.DIST.median(),2),round(te.DIST.median(),2))
