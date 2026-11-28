"""Report 550 (Nov 28 2026): Rey: PGEN's Jul 2025 flip (1.5 -> 5, peak +225%, exit +103%) is the kind of trade that makes the vector worth running; quantify which flips are real runners. DESCRIPTIVE + ONE DECLARED TEST. Runner = PEAK >= +100% before the vector exit (13% of flips). (A) how much of the total return the runners carry and how much of the peak the vector exit keeps (capture = r/PEAK); (B) runner rate by price-tag grade (report 549 tags) both eras; (C) declared hypothesis: a stock that produced a runner on a previous flip is more likely to produce one again (retail/story stocks repeat; mechanism = persistent speculative following): P(runner | prior flip on same stock was a runner) vs not, 2019-21 | 2022+, flips with >=1 earlier flip."""
import pandas as pd, numpy as np
H=pd.read_csv('flip_history_tags.csv',parse_dates=['d']).sort_values(['tk','d']); H['yr']=H.d.dt.year; H['run']=(H.PEAK>=1).astype(int)
R=H[H.run==1]; print('flips',len(H),'runners',len(R),f'{len(R)/len(H):.1%}')
print('(A) runners carry',f'{R.r.sum()/H.r.sum():.0%}','of the SUM of exit returns; mean r all',f'{H.r.mean():+.1%}','without runners',f'{H[H.run==0].r.mean():+.1%}','; median r runners',f'{R.r.median():+.0%}','median peak',f'{R.PEAK.median():+.0%}','; capture r/PEAK median',f'{(R.r/R.PEAK).median():.2f}','; share of runners whose exit >= +50%',f'{(R.r>=.5).mean():.0%}')
print('top 10 runners carry',f'{R.nlargest(10,"r").r.sum()/H.r.sum():.0%}','of the sum of exit returns')
print('(B) runner rate by grade (pts) 2019-21 | 2022+')
for k in range(4):
    x=H[H.pts==k]; print(f'  pts {k}: n{len(x):4d} runner {x[x.yr<=2021].run.mean():.0%} | {x[x.yr>=2022].run.mean():.0%}   share of all runners captured {x.run.sum()/H.run.sum():.0%}')
H['prior_n']=H.groupby('tk').cumcount(); H['prior_run']=H.groupby('tk').run.transform(lambda s: s.shift().cumsum().fillna(0)); H['prev_run']=H.groupby('tk').run.shift()
X=H[H.prior_n>=1]; rng=np.random.default_rng(7)
print('(C) P(runner | PREVIOUS flip on the same stock was a runner) vs not')
for nm,m in (('2019-21',X.yr<=2021),('2022+',X.yr>=2022)):
    x=X[m]; a=x[x.prev_run==1]; b=x[x.prev_run==0]; diff=a.run.mean()-b.run.mean(); null=[]; v=x.run.values; pr=x.prev_run.values
    for _ in range(3000): pp=rng.permutation(pr); null.append(v[pp==1].mean()-v[pp==0].mean())
    print(f'  {nm}: prev runner n{len(a)} -> {a.run.mean():.0%} | prev not n{len(b)} -> {b.run.mean():.0%}  diff {diff*100:+.1f}pp perm p {(np.array(null)>=diff).mean():.3f}')
x=X[X.yr>=2022]; print('  any earlier runner on the stock (2022+):',f"{x[x.prior_run>=1].run.mean():.0%} (n{(x.prior_run>=1).sum()}) vs none {x[x.prior_run==0].run.mean():.0%} (n{(x.prior_run==0).sum()})")
