"""Report 554 (Nov 28 2026): Rey: look at news / filings around the big moves; news did not explain them. DECLARED BEFORE RESULTS. Source: SEC EDGAR submissions (8-K items, offering forms S-1/S-3/424B, 13D/13G); current-ticker CIK map only (delisted names missing: coverage reported). 
Runner = peak >= +100% before the vector exit. Controls = non-runner flips in the same ATRP top third (volatility held constant), same eras. Windows relative to the flip day d (info BEFORE the flip = potentially predictive; AFTER = explains the move but cannot be traded): PRE30 [d-30,d-1]; EARLY [d+1,d+5]; RUN [d+1, peak day]; PEAKZONE [peak-3, peak+3] (is dilution filed into the top?). Flags: any 8-K; 8-K item 1.01 (agreement), 2.02 (earnings), 3.02 (unregistered equity), 5.02 (officers), 7.01 (Reg FD), 8.01 (other / press release); OFFER (S-1, S-3, S-3ASR, 424B*, F-1/F-3); 13D / 13G. Fisher exact p runners vs controls per flag per window, Bonferroni over flags x windows (about 10 x 3 = 30 -> p < .0017); eras reported separately. PRE30 flags are re-checks of earlier tags (DEAL7, PR7, EARN7, E14) with controlled volatility; the new content is EARLY / RUN / PEAKZONE and the case list.
"""
import sys, os, json, time, requests, pandas as pd, numpy as np; sys.path.insert(0,'xs'); from vector_pine import run_state_machine
from scipy.stats import fisher_exact
S='/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'; UA={'User-Agent':'research rey@example.com'}
f=pd.read_pickle(S+'ext/flips517.pkl'); f['d']=pd.to_datetime(f.d); D=pd.read_pickle(S+'ext/wide_daily_ohlcv.pkl')
ct=json.load(open('/tmp/ct.json')); T2C={v['ticker'].upper():int(v['cik_str']) for v in ct.values()}
# peak day per flip
rows=[]
for tk,g in f.groupby('tk'):
    q=D.get(tk)
    if q is None: continue
    q=q.dropna(subset=['close']).copy(); q.index=pd.DatetimeIndex(q.index).astype('datetime64[ns]')
    try: reg,lev,atr,fl=run_state_machine(q.assign(datetime=q.index))
    except Exception: continue
    hi=q.high.values; pos={d:i for i,d in enumerate(q.index)}
    for _,r in g.iterrows():
        i=pos.get(r.d)
        if i is None: continue
        j=next((ii for ii,dd in fl if ii>i and dd==-1),None)
        if j is None or j<=i: continue
        rows.append(dict(tk=tk,d=r.d,yr=r.d.year,ATRP=r.ATRP,PEAK=r.PEAK,r=r.r,sector=r.sector,peakd=q.index[i+1+int(np.argmax(hi[i+1:j+1]))],exitd=q.index[j]))
X=pd.DataFrame(rows); X['run']=(X.PEAK>=1).astype(int); X['cik']=X.tk.str.upper().map(T2C)
print('flips',len(X),'with CIK',int(X.cik.notna().sum()),f'({X.cik.notna().mean():.0%})','| runners with CIK',int(X[X.run==1].cik.notna().sum()),'of',int(X.run.sum()))
def fetch(cik):
    fn=S+f'sec_sub/{cik}.json'
    if os.path.exists(fn): return json.load(open(fn))
    out=[]; 
    try:
        j=requests.get(f'https://data.sec.gov/submissions/CIK{cik:010d}.json',headers=UA,timeout=30).json(); time.sleep(.12)
        def add(rc): out.extend(zip(rc['filingDate'],rc['form'],rc.get('items',['']*len(rc['form']))))
        add(j['filings']['recent'])
        for fi in j['filings'].get('files',[]):
            rc=requests.get('https://data.sec.gov/submissions/'+fi['name'],headers=UA,timeout=30).json(); time.sleep(.12); add(rc)
    except Exception as e: print('  ! fetch',cik,str(e)[:60]); return None
    json.dump(out,open(fn,'w')); return out
C=sorted(X.cik.dropna().astype(int).unique()); print('fetching',len(C),'ciks',flush=True); FIL={}
for k,c in enumerate(C):
    FIL[c]=fetch(c)
    if k%100==0: print('  ',k,flush=True)
def flags(fil,a,b):
    o={k:0 for k in ('K8','I101','I202','I302','I502','I701','I801','OFFER','D13','G13')}
    for fd,form,items in fil:
        d=pd.Timestamp(fd)
        if d<a or d>b: continue
        fu=form.upper()
        if fu.startswith('8-K'):
            o['K8']=1; its=set((items or '').split(','))
            for k,code in (('I101','1.01'),('I202','2.02'),('I302','3.02'),('I502','5.02'),('I701','7.01'),('I801','8.01')):
                if code in its: o[k]=1
        if fu.startswith(('S-1','S-3','424B','F-1','F-3')): o['OFFER']=1
        if 'SC 13D' in fu or fu.startswith('SCHEDULE 13D'): o['D13']=1
        if 'SC 13G' in fu or fu.startswith('SCHEDULE 13G'): o['G13']=1
    return o
R=[]
for _,r in X[X.cik.notna()].iterrows():
    fil=FIL.get(int(r.cik))
    if not fil: continue
    d=r.d
    for w,(a,b) in {'PRE30':(d-pd.Timedelta(days=30),d-pd.Timedelta(days=1)),'EARLY':(d+pd.Timedelta(days=1),d+pd.Timedelta(days=5)),'RUN':(d+pd.Timedelta(days=1),r.peakd),'PEAKZ':(r.peakd-pd.Timedelta(days=3),r.peakd+pd.Timedelta(days=3))}.items():
        o=flags(fil,a,b); o.update(tk=r.tk,d=d,yr=r.yr,run=r.run,ATRP=r.ATRP,w=w,sector=r.sector); R.append(o)
W=pd.DataFrame(R); q3=X.ATRP.quantile(2/3); W=W[W.ATRP>q3]; print('top-ATRP flips with filings data:',W.groupby('run').d.nunique().to_dict() if False else (W[W.w=="PRE30"].run.value_counts().to_dict()))
print('\nrate (share of flips with the filing in the window): runners vs non-runner controls (top-third ATRP), fisher p; * = p<.0017 Bonferroni')
fl=['K8','I101','I202','I302','I502','I701','I801','OFFER','D13','G13']
for w in ('PRE30','EARLY','RUN','PEAKZ'):
    x=W[W.w==w]; a=x[x.run==1]; b=x[x.run==0]; print(f'\n{w} (runners n{len(a)}, controls n{len(b)})')
    for k in fl:
        ta=np.array([[a[k].sum(),len(a)-a[k].sum()],[b[k].sum(),len(b)-b[k].sum()]]); p=fisher_exact(ta)[1]
        er=[]
        for lab,mk in (('19-21',x.yr<=2021),('22+',x.yr>=2022)):
            aa,bb=x[mk&(x.run==1)],x[mk&(x.run==0)]; er.append(f'{lab} {aa[k].mean()*100:3.0f}% vs {bb[k].mean()*100:3.0f}%')
        print(f'  {k:6} runners {a[k].mean()*100:3.0f}%  controls {b[k].mean()*100:3.0f}%  p {p:.4f}{"*" if p<.0017 else ""}   | '+' | '.join(er))
# case list
print('\nCASE LIST: 15 biggest runners with filings from d-10 to peak day (form/items)')
for _,r in X[(X.run==1)&X.cik.notna()].nlargest(15,'PEAK').iterrows():
    fil=FIL.get(int(r.cik)) or []; ev=sorted([(fd,fm,it) for fd,fm,it in fil if r.d-pd.Timedelta(days=10)<=pd.Timestamp(fd)<=r.peakd+pd.Timedelta(days=1) and (fm.upper().startswith(('8-K','S-1','S-3','424B','SC 13')))])
    print(f' {r.tk} flip {r.d:%Y-%m-%d} peak {r.peakd:%Y-%m-%d} ({r.PEAK:+.0%}):',' ; '.join(f"{fd[5:]} {fm}{('['+it+']') if it else ''}" for fd,fm,it in ev[:10]) or 'no 8-K/offering/13D filings in window')
