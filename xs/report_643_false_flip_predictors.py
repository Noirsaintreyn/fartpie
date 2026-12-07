"""Report 643 (Dec 7 2026, Rey: go back over each flip and all excess rules, find anything that leads to false breaks). DECLARED BEFORE RESULTS.
Target = false flip as in 642 (vector exits before +1 ATR from flip close), BULL flips, per TF 5m/15m/1h/4h/1D (bear mirrored as check). Features, all known at flip close:
 EXT  (close-lv)/ATR signed to side: close already stretched from the level -> chasing, mechanism: little room left, quick giveback.
 RNG  flip bar range/ATR: climactic bar -> exhaustion.   BODY close-location/body share: weak close near level = marginal break.
 VOL  volume / 20-bar mean: low-volume break = no acceptance.   PLEN length of the previous opposite regime (bars): long regime = real trend change, short = chop whipsaw.
 CHOP count of flips in prior 20 bars: whipsaw environment.   HTF  next-higher TF regime agrees (bull for bull flip): trapped against bigger trend if not.
 HDIST HTF close distance to HTF level in HTF ATR.   VOLR a/close rank in prior 100 bars (vol regime).   TREND (close - 50-bar mean)/ATR signed.   TOD hour bucket (intraday TFs).
Test: tercile of each feature, false% top vs bottom. Fit on TRAIN 2019-21 only; check TEST 2018+2022+ same sign and month-clustered t of the top-minus-bottom spread (test). Then a combined logistic fit on train -> test AUC and false% of worst/best test tercile. Pass = same sign in train and test, |t_test|>=2. 
No option/earnings features here (daily-only table, separate run). Exploratory screen, many cells -> treat |t|<3 as Lead at best."""
import os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
exec(open('xs/report_636_ladder_promotion.py').read().split("if __name__")[0])
HI={'5m':'15m','15m':'1h','1h':'4h','4h':'1D'}
def feats(tk):
    R=frames(tk); out=[]
    for tf,B in R.items():
        reg=B.reg.values; hi=B.high.values; lo=B.low.values; cl=B.close.values; op=B.open.values; lv=B.lv.values; a=B.a.values; vo=B.volume.values.astype(float); st=B.start.values; n=len(B)
        vm=pd.Series(vo).rolling(20).mean().shift(1).values; ar=(pd.Series(a/cl).rolling(100).apply(lambda x:(x[-1]>=x).mean(),raw=True)).values
        m50=pd.Series(cl).rolling(50).mean().shift(1).values
        flips=np.where(reg[1:]!=reg[:-1])[0]+1; fl=np.zeros(n,bool); fl[flips]=True; cs=np.cumsum(fl)
        if tf in HI: H=R[HI[tf]]; he=H.end.values; hr=H.reg.values; hc=H.close.values; hl=H.lv.values; ha=H.a.values; ends=B.end.values
        for side in (1,-1):
            for i in np.where((reg[1:]==side)&(reg[:-1]!=side))[0]+1:
                if i<110 or not a[i]>0 or not vm[i]>0: continue
                tgt=cl[i]+side*a[i]; res=None
                for j in range(i+1,n):
                    if reg[j]!=side: res=0; break
                    if (side==1 and hi[j]>=tgt) or (side==-1 and lo[j]<=tgt): res=1; break
                if res is None: continue
                k=np.where(fl[:i])[0]; plen=i-k[-1] if len(k) else np.nan
                rec=dict(tk=tk,tf=tf,side=side,t=pd.Timestamp(st[i]),false=1-res,
                  EXT=side*(cl[i]-lv[i])/a[i],RNG=(hi[i]-lo[i])/a[i],BODY=side*(cl[i]-op[i])/max(hi[i]-lo[i],1e-9),VOL=vo[i]/vm[i],
                  PLEN=plen,CHOP=cs[i]-cs[max(i-20,0)],VOLR=ar[i],TREND=side*(cl[i]-m50[i])/a[i],TOD=pd.Timestamp(st[i]).hour+pd.Timestamp(st[i]).minute/60 if tf in('5m','15m','1h') else np.nan)
                if tf in HI:
                    j=np.searchsorted(he,ends[i],side='right')-1
                    if j>=30: rec['HTF']=1.0*(hr[j]==side); rec['HDIST']=side*(hc[j]-hl[j])/ha[j]
                out.append(rec)
    return out
if __name__=='__main__':
    names=sorted(f[:-8] for f in os.listdir(SP+'lse_5m') if f.endswith('.parquet')); rows=[]
    for tk in names:
        try: rows+=feats(tk)
        except Exception as e: print('skip',tk,e)
    E=pd.DataFrame(rows); E.to_pickle(SP+'e643.pkl'); yr=E.t.dt.year; E['split']=np.where((yr>=2019)&(yr<=2021),'train','test'); E['mon']=E.t.dt.to_period('M')
    FE=['EXT','RNG','BODY','VOL','PLEN','CHOP','VOLR','TREND','HDIST','TOD','HTF']
    def spread(S,f,cuts=None):
        x=S[f]
        if f=='HTF': hi_=S[x==1]; lo_=S[x==0]
        else:
            q=cuts if cuts is not None else x.quantile([1/3,2/3]).values; hi_=S[x>=q[1]]; lo_=S[x<=q[0]]
        if len(hi_)<50 or len(lo_)<50: return None
        d=hi_.false.mean()-lo_.false.mean(); 
        g=pd.concat([hi_.assign(s=1),lo_.assign(s=-1)]); gm=g.groupby('mon').apply(lambda y:pd.Series(dict(a=(y.s==1).sum(),b=(y.s==-1).sum(),sa=(y.false[y.s==1]-hi_.false.mean()).sum(),sb=(y.false[y.s==-1]-lo_.false.mean()).sum())))
        se=np.sqrt(((gm.sa/len(hi_)-gm.sb/len(lo_))**2).sum()); return d,(d/se if se>0 else np.nan),len(hi_),len(lo_)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    for side,nm in ((1,'BULL'),(-1,'BEAR')):
        print(f'\n########## {nm} flips: false% (top tercile of feature) minus (bottom tercile), pp. train 2019-21 | test 2018+2022+ [t]. * = same sign and |t_test|>=2')
        for tf in ['5m','15m','1h','4h','1D']:
            S=E[(E.tf==tf)&(E.side==side)]; tr=S[S.split=='train']; te=S[S.split=='test']; print(f'\n--- {tf}: n train {len(tr)}, test {len(te)}; false% train {tr.false.mean()*100:.1f} test {te.false.mean()*100:.1f}')
            for f in FE:
                if f not in S or S[f].notna().sum()<300: continue
                cuts=None if f=='HTF' else tr[f].quantile([1/3,2/3]).values
                a=spread(tr.dropna(subset=[f]),f,cuts); b=spread(te.dropna(subset=[f]),f,cuts)
                if not a or not b: continue
                star='*' if np.sign(a[0])==np.sign(b[0]) and abs(b[1])>=2 else ' '
                print(f'{star} {f:6s} train {a[0]*100:+6.1f}  test {b[0]*100:+6.1f} [{b[1]:+5.1f}]  (n test top {b[2]}/bot {b[3]})')
            fs=[f for f in FE if f in S and S[f].notna().mean()>.9]; D=S.dropna(subset=fs); tr=D[D.split=='train']; te=D[D.split=='test']
            if len(tr)>300 and te.false.nunique()>1:
                mu=tr[fs].mean(); sd=tr[fs].std()+1e-9; m=LogisticRegression(C=.1,max_iter=500).fit((tr[fs]-mu)/sd,tr.false); p=m.predict_proba((te[fs]-mu)/sd)[:,1]
                te=te.assign(p=p); q=te.p.quantile([1/3,2/3]).values
                print(f'  LOGIT train->test AUC {roc_auc_score(te.false,p):.3f}; test false% best tercile {te[te.p<=q[0]].false.mean()*100:.1f} worst tercile {te[te.p>=q[1]].false.mean()*100:.1f}; coefs '+', '.join(f'{f}{c:+.2f}' for f,c in zip(fs,m.coef_[0])))
