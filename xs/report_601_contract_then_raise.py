"""Report 601 (Dec 2 2026): Rey: 'contracted penny stocks like MAIA' (agreement headline pop, then a raise). Report 600 was underpowered (CON n 42) and its 8-K file misses most raises (3.02 only). This one pulls the full EDGAR filing index (form types + 8-K item codes, all pages) for every flip ticker. DECLARED BEFORE RESULTS.
Flags per sub-$5 flip (flips517, 1,504): CON = 8-K item 1.01 filed within the 5 days up to the flip day WITHOUT 3.02 in that window; RAISE_POST = a 424B1-5 prospectus or 8-K 3.02 filed within 10 days AFTER the flip (look-ahead: a diagnostic of the pattern, not tradable); RAISE_PRE = a raise filed in the 10 days BEFORE the flip (known at the flip: 'already raised' / supply already sold).
H1 (MAIA pattern): CON flips are followed by a raise more often than other flips (pop into strength -> sell stock).
H2: flips with RAISE_PRE (cash just raised, overhang cleared) keep more than flips without; flips followed by a raise (POST) have worse median r (the pop is sold) - diagnostic.
Pass bar: same sign in all three eras and |diff| > 2 SE. Coverage caveat: SEC maps only CURRENT tickers, so delisted names are missing (survivor bias, reported as % of flips covered).
"""
import pandas as pd, numpy as np, json, os, time, requests, sys; sys.path.insert(0,'.')
import catalysts as C
S='/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'; G=pd.read_pickle(S+'feat596.pkl'); H=C.H; CF=S+'edgar_idx.json'; IDX=json.load(open(CF)) if os.path.exists(CF) else {}
def pull(tk):
    try: c=C._cik(tk)
    except Exception: return None
    if not c: return None
    j=requests.get(f'https://data.sec.gov/submissions/CIK{c:010d}.json',headers=H,timeout=30).json(); fl=j['filings']; rows=[]
    def add(x): rows.extend(zip(x['filingDate'],x['form'],x.get('items',['']*len(x['form']))))
    add(fl['recent'])
    for f in fl.get('files',[]):
        time.sleep(.12); add(requests.get('https://data.sec.gov/submissions/'+f['name'],headers=H,timeout=30).json())
    return rows
t0=time.time(); tks=sorted(G.tk.unique()); n=0
for tk in tks:
    if tk in IDX: continue
    try: IDX[tk]=pull(tk)
    except Exception as e: IDX[tk]=None
    n+=1; time.sleep(.12)
    if n%50==0: json.dump(IDX,open(CF,'w')); print('pulled',n,'of',len(tks),f'{time.time()-t0:.0f}s',flush=True)
    if time.time()-t0>520: print('time budget hit, rerun to continue'); json.dump(IDX,open(CF,'w')); sys.exit(0)
json.dump(IDX,open(CF,'w')); print('index complete',sum(v is not None for v in IDX.values()),'of',len(IDX))
rows=[]
for _,r in G.iterrows():
    v=IDX.get(r.tk)
    if not v: rows.append((np.nan,)*3); continue
    f=pd.DataFrame(v,columns=['d','form','items']); f['d']=pd.to_datetime(f.d); f['it']=f['items'].fillna('').astype(str).str.split(',')
    w=f[(f.d<=r.d)&(f.d>=r.d-pd.Timedelta(days=5))&(f.form=='8-K')]; i=set(x for l in w.it for x in l); fin='3.02' in i; con=('1.01' in i) and not fin
    isr=lambda g:(g.form.str.startswith('424B')|((g.form=='8-K')&g['it'].apply(lambda l:'3.02' in l)))
    post=isr(f[(f.d>r.d)&(f.d<=r.d+pd.Timedelta(days=10))]).any(); pre=isr(f[(f.d<r.d)&(f.d>=r.d-pd.Timedelta(days=10))]).any(); rows.append((con,post,pre))
G[['CON','POST','PRE']]=pd.DataFrame(rows,index=G.index); G=G.dropna(subset=['CON']).copy(); G[['CON','POST','PRE']]=G[['CON','POST','PRE']].astype(bool); G['era']=np.where(G.yr<=2021,'19-21',np.where(G.yr<=2023,'22-23','24+'))
print(f'\ncovered flips {len(G)} of 1504 ({len(G)/1504:.0%}); CON {G.CON.sum()}, PRE {G.PRE.sum()}, POST {G.POST.sum()} ({G.POST.mean():.0%} of flips are followed by a raise within 10d)')
def block(m,nm,outcome=None):
    print(f' {nm}')
    for e in ('19-21','22-23','24+','ALL'):
        a=G[(G.era==e)&m] if e!='ALL' else G[m]; b=G[(G.era==e)&~m] if e!='ALL' else G[~m]
        if len(a)<5: print(f'   {e}: n {len(a)}'); continue
        p,q=(a.PA>=3).mean(),(b.PA>=3).mean(); se=np.sqrt(p*(1-p)/len(a)+q*(1-q)/len(b)); pp,qq=a.POST.mean(),b.POST.mean(); se2=np.sqrt(pp*(1-pp)/len(a)+qq*(1-qq)/len(b))
        print(f'   {e:5} n {len(a):3d}  P3 {p*100:3.0f}/{q*100:3.0f} (z {(p-q)/se:+.1f})  win {(a.r>0).mean()*100:3.0f}/{(b.r>0).mean()*100:3.0f}  med r {a.r.median()*100:+5.1f}/{b.r.median()*100:+5.1f}  mean r {a.r.mean()*100:+6.1f}/{b.r.mean()*100:+6.1f}  loss<-20% {(a.r<-.2).mean()*100:3.0f}/{(b.r<-.2).mean()*100:3.0f}  raise-after {pp*100:3.0f}/{qq*100:3.0f}% (z {(pp-qq)/se2:+.1f})')
block(G.CON,'CON (contract 8-K w/o financing, 5d before flip) vs rest'); block(G.PRE,'PRE (raise in the 10d before the flip) vs rest'); block(G.POST,'POST (raise in the 10d after the flip; look-ahead diagnostic) vs rest')
