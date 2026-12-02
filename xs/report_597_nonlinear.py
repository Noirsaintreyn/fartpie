"""Report 597 (Dec 2 2026): Rey: model it non-linearly, may unlock leads. DECLARED BEFORE RESULTS.
Hypothesis: the single-feature tilts (592/593/595) are each ~0.3-0.8% because the signal is an INTERACTION (e.g. big body AND volume AND wide-range name) that terciles dilute. Test: heavily regularised GBM (depth 2, 60 trees, lr .05, subsample .7, min_leaf 25) vs linear logistic vs FLAT, on the ladder targets PA>=x (x=1,2,3,5,8,13) plus win (r>0). Features: ATRP, VOLR, BODY, SPD1, ACC, DIST, weekly state (all known at the flip close). Strict forward split (train 2019-21, test 2022+) AND reverse (train 2022+ -> test 2019-21) so one era's pattern cannot masquerade; permutation importance on the test; partial dependence of P(PA>=3) on the top feature. Keep a lead only if GBM beats FLAT AND linear in BOTH directions.
"""
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import GradientBoostingClassifier as GB; from sklearn.linear_model import LogisticRegression as LR; from sklearn.preprocessing import StandardScaler
S='/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'; G=pd.read_pickle(S+'feat596.pkl'); FE=['ATRP','VOLR','BODY','SPD1','ACC','DIST','WK']; G=G.dropna(subset=FE+['PA','r']); G['win']=(G.r>0).astype(int)
for c in ('ATRP','VOLR','ACC'): G[c]=np.log(G[c].clip(lower=1e-3))
XS=[1,2,3,5,8,13]; T=[('PA>=%g'%x,(G.PA>=x).astype(int)) for x in XS]+[('win',G.win)]
def run(tr,te,label):
    print(f'\n{label}: train {len(tr)} test {len(te)}'); sc=StandardScaler().fit(tr[FE]); res={}; imps=np.zeros(len(FE)); tot={'flat':0,'lin':0,'gbm':0}
    for nm,y in T:
        ytr,yte=y.loc[tr.index],y.loc[te.index]; p0=np.full(len(te),ytr.mean()); lin=LR(C=.3,max_iter=500).fit(sc.transform(tr[FE]),ytr); pl=lin.predict_proba(sc.transform(te[FE]))[:,1]
        gb=GB(max_depth=2,n_estimators=60,learning_rate=.05,subsample=.7,min_samples_leaf=25,random_state=0).fit(tr[FE],ytr); pg=gb.predict_proba(te[FE])[:,1]
        b=[((p-yte)**2).mean() for p in (p0,pl,pg)]; 
        for k,v in zip(('flat','lin','gbm'),b): tot[k]+=v
        print(f'  {nm:8} Brier flat {b[0]:.4f}  linear {b[1]:.4f} ({(b[1]/b[0]-1)*100:+.1f}%)  GBM {b[2]:.4f} ({(b[2]/b[0]-1)*100:+.1f}%)')
        if nm in ('PA>=3','win'):
            for k,fn in enumerate(FE):
                te2=te.copy(); rs=[]
                for s in range(5): te2[fn]=np.random.RandomState(s).permutation(te2[fn].values); rs.append(((gb.predict_proba(te2[FE])[:,1]-yte)**2).mean()-b[2])
                imps[k]+=np.mean(rs)
    print(f'  SUM      flat {tot["flat"]:.4f}  linear {tot["lin"]:.4f} ({(tot["lin"]/tot["flat"]-1)*100:+.2f}%)  GBM {tot["gbm"]:.4f} ({(tot["gbm"]/tot["flat"]-1)*100:+.2f}%)')
    print('  permutation importance (Brier up when shuffled; PA>=3 + win):',', '.join(f'{f} {v:+.4f}' for f,v in sorted(zip(FE,imps),key=lambda z:-z[1])))
    return tot
a=run(G[G.yr.between(2019,2021)],G[G.yr>=2022],'FORWARD (train 2019-21 -> test 2022+)'); b=run(G[G.yr>=2022],G[G.yr.between(2019,2021)],'REVERSE (train 2022+ -> test 2019-21)')
# partial dependence shape on full-data fit for P(PA>=3)
gb=GB(max_depth=2,n_estimators=60,learning_rate=.05,subsample=.7,min_samples_leaf=25,random_state=0).fit(G[FE],(G.PA>=3).astype(int)); print('\nPartial dependence P(PA>=3) (full-data fit, shape only):')
for fn in ('BODY','VOLR','SPD1','ATRP'):
    qs=G[fn].quantile([.1,.3,.5,.7,.9]).values; out=[]
    for v in qs: X=G[FE].copy(); X[fn]=v; out.append(gb.predict_proba(X)[:,1].mean())
    print(f'  {fn:5} at deciles 10/30/50/70/90:','  '.join(f'{o*100:.0f}%' for o in out))
