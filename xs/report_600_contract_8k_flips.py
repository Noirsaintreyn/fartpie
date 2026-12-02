"""Report 600 (Dec 2 2026): Rey: 'contracted penny stocks like MAIA' (agreement/contract headline pops, then raises money) - check it. DECLARED BEFORE RESULTS.
Data: SEC 8-K item codes (xs/ext/8k_wide.csv, 2018-2026, filed date). Item 1.01 = entry into a material definitive agreement (the contract/partnership/supply deal); 3.02 = unregistered equity sale (private placements, PIPEs) = the dilution; 8.01/7.01 = PR. No headline text, so a 1.01 says an agreement exists, not that it is good (same limit as the earlier report on px<$10).
Flags on sub-$5 daily flips (flips517, 1,504): CON = 1.01 filed in the 5 calendar days up to and including the flip day WITHOUT a 3.02 in the same window (a contract, not a financing); FIN = 3.02 in the window (a financing, incl. 1.01+3.02 combos); ANY = either. Outcome diagnostics: P(>=3, >=8 ATR), win, median/mean r (vector exit) by era 19-21|22-23|24+, and POST = a 3.02 filed in the 10 days AFTER the flip (the raise-into-strength pattern) for CON vs rest.
Hypothesis (mechanism): a bare contract (CON) is an information catalyst: reach up, return up. A financing (FIN) is supply: pops fade, so reach may rise but median r and the keep are worse. Pass bar (earlier lead was t 0.78): same sign vs rest in all three eras AND |diff in P3| > 2 SE pooled.
"""
import pandas as pd, numpy as np
S='/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'; G=pd.read_pickle(S+'feat596.pkl'); K=pd.read_csv(S+'ext/8k_wide.csv'); K['filed']=pd.to_datetime(K.filed); K['it']=K['items'].fillna('').astype(str).str.split(',')
cov=set(K.ticker); print(f'flips {len(G)}; with any 8-K history for the ticker: {G.tk.isin(cov).mean():.0%}')
by={t:g for t,g in K.groupby('ticker')}; rows=[]
for _,r in G.iterrows():
    g=by.get(r.tk)
    if g is None: rows.append((0,0,0)); continue
    w=g[(g.filed<=r.d)&(g.filed>=r.d-pd.Timedelta(days=5))]; a=g[(g.filed>r.d)&(g.filed<=r.d+pd.Timedelta(days=10))]
    i=set(x for l in w.it for x in l); fin='3.02' in i; con=('1.01' in i) and not fin; post=any('3.02' in l for l in a.it); rows.append((con,fin,post))
G[['CON','FIN','POST']]=pd.DataFrame(rows,index=G.index).astype(bool); G=G[G.tk.isin(cov)].copy(); G['era']=np.where(G.yr<=2021,'19-21',np.where(G.yr<=2023,'22-23','24+')); G['ANY']=G.CON|G.FIN
print(f'covered flips {len(G)}: CON {G.CON.sum()}, FIN {G.FIN.sum()}, ANY {G.ANY.sum()}; POST(raise within 10d after) base {G.POST.mean():.1%}')
def line(m,nm):
    out=[]
    for e in ('19-21','22-23','24+'):
        a=G[(G.era==e)&m]; b=G[(G.era==e)&~m]
        out.append(f'{e}: n {len(a):3d} P3 {(a.PA>=3).mean()*100:3.0f}/{(b.PA>=3).mean()*100:3.0f} P8 {(a.PA>=8).mean()*100:3.0f}/{(b.PA>=8).mean()*100:3.0f} win {(a.r>0).mean()*100:3.0f}/{(b.r>0).mean()*100:3.0f} med {a.r.median()*100:+5.1f}/{b.r.median()*100:+5.1f} mean {a.r.mean()*100:+6.1f}/{b.r.mean()*100:+6.1f} loss<-20% {(a.r<-.2).mean()*100:3.0f}/{(b.r<-.2).mean()*100:3.0f}')
    a,b=G[m],G[~m]; p,q=(a.PA>=3).mean(),(b.PA>=3).mean(); se=np.sqrt(p*(1-p)/max(len(a),1)+q*(1-q)/len(b)); out.append(f'ALL: n {len(a)} P3 diff {(p-q)*100:+.1f} pts (z {(p-q)/se:+.1f})  mean r diff {(a.r.mean()-b.r.mean())*100:+.1f} pts  POST raise-within-10d {a.POST.mean()*100:.0f}% vs {b.POST.mean()*100:.0f}%')
    print(f' {nm} (cell/rest)\n    '+'\n    '.join(out))
for c,nm in (('CON','CON contract 1.01 w/o 3.02, 5d'),('FIN','FIN financing 3.02, 5d'),('ANY','ANY of both')): line(G[c],nm)
