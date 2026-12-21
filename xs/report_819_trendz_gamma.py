"""819: TRENDZ drift by QQQ dealer gamma (IDEOLOGY 819)."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import spearmanr
G = pd.read_csv('/home/claude/wt_main/live_data/gex/QQQ.csv', parse_dates=['date']).set_index('date').sort_index()
G['NEG'] = (G.net_gex < 0).astype(int); G['RANK'] = G.net_gex.rolling(252, min_periods=120).apply(lambda v: (v[:-1] < v[-1]).mean(), raw=True)
G['RT'] = np.where(G.RANK <= 1 / 3, 'LOW', np.where(G.RANK >= 2 / 3, 'HIGH', 'MID')); G.loc[G.RANK.isna(), 'RT'] = None
prior = G[['NEG', 'RT', 'RANK']].shift(1)                                     # state at the PRIOR close, keyed to the trading day
R = pd.read_pickle('/home/claude/data808/r818.pkl')
ERS = ('2018', '19-21', '22-23', '24-26')
for tf, X in R.items():
    X = X.dropna(subset=['TRENDZ', 'CONT']).copy(); X['day'] = X.index.normalize()
    X = X.join(prior, on='day', how='inner'); X = X[X.day <= '2026-10-08']
    X['era'] = np.select([X.index.year == 2018, X.index.year <= 2021, X.index.year <= 2023], ['2018', '19-21', '22-23'], '24-26'); X['split'] = np.where(X.era == '19-21', 'train', 'test')
    q = X[X.split == 'train'].TRENDZ.quantile(.8); T5 = X[X.TRENDZ >= q]
    print(f"\n================ {tf}: {len(X):,} bars, {X.day.nunique():,} days, top-fifth TRENDZ bars {len(T5):,} (cut {q:.2f}) ================")
    for cut, a, bb in (('RANK', 'LOW', 'HIGH'), ('NEG', 1, 0)):
        lab = {'RANK': ('LOW rank (short gamma for its own history)', 'HIGH rank'), 'NEG': ('net GEX < 0', 'net GEX >= 0')}[cut]
        col = 'RT' if cut == 'RANK' else 'NEG'
        print(f"  --- {cut}: {lab[0]} vs {lab[1]}")
        res = {}
        for g, m in [('ALL', T5.index == T5.index), ('train', T5.split == 'train'), ('test', T5.split == 'test')] + [(e, T5.era == e) for e in ERS]:
            A_, B_ = T5[m & (T5[col] == a)], T5[m & (T5[col] == bb)]
            da, db = A_.groupby('day').CONT.mean(), B_.groupby('day').CONT.mean(); nd = (A_.day.nunique(), B_.day.nunique())
            diff = da.mean() - db.mean(); se = np.sqrt(da.var() / max(len(da), 1) + db.var() / max(len(db), 1)); t = diff / se if se > 0 else np.nan
            res[g] = (diff, t, nd, A_.RUN.mean(), B_.RUN.mean())
            print(f"    {g:6s} CONT {A_.CONT.mean():+5.1f} vs {B_.CONT.mean():+5.1f} pt (diff {diff:+5.1f}, day-t {t:+.1f}, days {nd[0]}/{nd[1]}) | RUN {A_.RUN.mean():.1%} vs {B_.RUN.mean():.1%} | REL {A_.REL.median():.2f}x vs {B_.REL.median():.2f}x")
        te = [e for e in ('2018', '22-23', '24-26') if min(res[e][2]) >= 30 and res[e][0] > 0]; tc = [e for e in ('2018', '22-23', '24-26') if min(res[e][2]) >= 30]
        ok = res['train'][0] > 0 and res['test'][0] > 0 and len(te) >= min(2, len(tc)) and len(tc) >= 2 and abs(res['test'][1]) >= 2
        trade = res['train'][3] > 1 / 3 and res['test'][3] > 1 / 3
        print(f"    -> mechanism {'PASS' if ok else 'fail'} (test eras with contrast {tc}, positive {te}); short-gamma side RUN above breakeven train & test: {'YES' if trade else 'no'}")
        # rho of TRENDZ with CONT on ALL bars by state
        print("    rho(TRENDZ, CONT) all bars: " + ' | '.join(f"{s_} train {spearmanr(X[(X[col] == s_) & (X.split == 'train')].TRENDZ, X[(X[col] == s_) & (X.split == 'train')].CONT)[0]:+.3f} test {spearmanr(X[(X[col] == s_) & (X.split == 'test')].TRENDZ, X[(X[col] == s_) & (X.split == 'test')].CONT)[0]:+.3f}" for s_ in (a, bb)))
