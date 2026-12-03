"""Report 630 (Dec 3 2026, Rey: 'yes and anything to add'). DECLARED BEFORE RESULTS. Tail check on the flags that stuck in 629 (HOT, TINV, XSKEWHI, CHMLO, HISTRXLO): do they cut the mean by cutting the big winners? 575 found the best entry days are macro-shock relief rallies and TINV marks stress days.
For each flag x book: (a) share of the book's top-5% and top-1% trades (by net return) that are FLAGGED vs the flagged share of all trades (equal = winners are not concentrated in the flag; lower = the cut keeps the winners; higher = the cut throws winners away); (b) mean of the flagged vs kept groups after winsorizing both tails at the 1st/99th book percentile (outlier-robust mean) and medians; (c) total net (sum) of kept vs all and by era = what you actually lose in aggregate return by skipping the flagged trades (cutting never adds PnL, so the question is the trade-off: aggregate return given up vs mean per trade gained, i.e. per-trade-slot efficiency).
ADD (declared): STRESS = count of the four options-state flags TINV + HOT-implied + XSKEWHI + CHMLO is NOT used (selected on the same data); instead a clean a-priori composite: SCORE = number of {TINV, XSKEWHI, CHMLO, GEXHI} flags (the four independent options-state leads, HOT excluded since it contains TINV), mean by SCORE 0/1/2/3+ per book and era to see monotonicity. In-sample caveat as in 629."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
src = open('xs/report_629_all_leads_all_books.py').read().split('ALL = {}')[0]; exec(src)
y_ = lambda D: D.t.dt.year; ERA = ['18-21', '22-23', '24-26']
def prep_books():
    B = {}
    Wt = pd.read_parquet(UP + 'xs/ext/wide_T.parquet'); Wt = Wt[Wt.sp & (Wt.ratio >= 1.5)].copy(); Wt['t'] = pd.to_datetime(Wt.entry); Wt['y'] = Wt.ret
    RXL = {tk: rxtab(R.daily_large(tk)['close'].dropna(), lload(tk)) for tk in Wt.tk.unique()}
    for tf, h in (('LARGE-15m', False), ('LARGE-1h', True)): B[tf] = (build(Wt[Wt.h1 == h][['tk', 't', 'y']], RXL), 'bp')
    T = pd.read_pickle(SC + 't626.pkl'); T['y'] = T.gross - .0003; T = T[T.t < '2026-03-20']
    for tf in ('4h', '1D'): B['LARGE-' + tf] = (build(T[T.tf == tf][['tk', 't', 'y']], RXL), 'pp')
    return B
B = prep_books()
for name, (D, unit) in B.items():
    sc = 1e4 if unit == 'bp' else 100; y = D.t.dt.year; D['era'] = np.select([y <= 2021, y <= 2023], ERA[:2], ERA[2]); lo, hi = D.y.quantile(.01), D.y.quantile(.99); D['yw'] = D.y.clip(lo, hi); t5 = D.y >= D.y.quantile(.95); t1 = D.y >= D.y.quantile(.99)
    print(f'\n##### {name}: {len(D)} trades, base {D.y.mean()*sc:+.1f}{unit}, sum {D.y.sum()*100:+.0f}% ')
    print(f'{"flag":9s} {"flag%":>6s} | top5% flagged % | top1% flagged % | winsor mean flag/kept | median flag/kept | sum kept/all (era: 18-21 22-23 24-26)')
    for f in ('HOT', 'TINV', 'XSKEWHI', 'CHMLO', 'HISTRXLO'):
        m = D[f] == 1; k = D[f] == 0; ok = D[f].notna()
        if m.sum() < 20: continue
        sh = m[ok].mean(); s5 = m[ok & t5].mean() if (ok & t5).sum() else np.nan; s1 = m[ok & t1].mean() if (ok & t1).sum() else np.nan
        er = ' '.join(f'{D[k & (D.era==e)].y.sum()/D[ok & (D.era==e)].y.sum()*100:3.0f}%' for e in ERA)
        print(f'{f:9s} {sh*100:5.0f}% | {s5*100:12.0f}% {"(<)" if s5 < sh else "(>)"} | {s1*100:11.0f}% {"(<)" if s1 < sh else "(>)"} | {D[m].yw.mean()*sc:+7.1f}/{D[k].yw.mean()*sc:+7.1f} | {D[m].y.median()*sc:+7.1f}/{D[k].y.median()*sc:+7.1f} | {D[k].y.sum()/D[ok].y.sum()*100:4.0f}%  ({er})')
    sc4 = D[['TINV', 'XSKEWHI', 'CHMLO', 'GEXHI']].sum(axis=1, min_count=4); D['SCORE'] = sc4.clip(upper=3)
    print('  SCORE (TINV+XSKEWHI+CHMLO+GEXHI) mean by count: ' + ' | '.join(f'{int(s)}{"+" if s == 3 else ""}: {D[D.SCORE==s].y.mean()*sc:+.1f}{unit} (n {int((D.SCORE==s).sum())})' for s in (0, 1, 2, 3) if (D.SCORE == s).sum() >= 20))
    print('   by era: ' + ' || '.join(e + ' ' + ' '.join(f'{int(s)}:{D[(D.SCORE==s)&(D.era==e)].y.mean()*sc:+.0f}' for s in (0, 1, 2, 3) if ((D.SCORE == s) & (D.era == e)).sum() >= 20) for e in ERA))
