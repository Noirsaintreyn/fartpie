"""Report 744 (IDEOLOGY 744): CSCV probability of backtest overfitting per family of variants (740 / 741 / 743 / 739b / 742 / 745), and deflated Sharpe of the live books."""
import sys, itertools, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from scipy.stats import norm, skew, kurtosis
from report_689_reversal_regime import SP

def sr(x): s = x.std(axis=0); return np.where(s > 0, x.mean(axis=0) / s, 0.0)

def pbo(M, S=16):
    M = M.dropna(how='all').fillna(0.0).values; n = len(M) // S * S; B = np.array_split(M[-n:], S); lam = []
    for IS in itertools.combinations(range(S), S // 2):
        OS = [i for i in range(S) if i not in IS]; a, b = np.vstack([B[i] for i in IS]), np.vstack([B[i] for i in OS])
        best = np.argmax(sr(a)); r = (np.argsort(np.argsort(sr(b)))[best] + 1) / (M.shape[1] + 1); lam.append(np.log(r / (1 - r)))
    lam = np.array(lam); return (lam <= 0).mean(), np.median(lam)

def dsr(r, n_trials, var_sr_daily):
    r = np.asarray(r); T = len(r); s = r.mean() / r.std(); g3, g4 = skew(r), kurtosis(r, fisher=False); em = 0.5772156649
    sr0 = np.sqrt(var_sr_daily) * ((1 - em) * norm.ppf(1 - 1 / n_trials) + em * norm.ppf(1 - 1 / (n_trials * np.e)))
    return norm.cdf((s - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * s + (g4 - 1) / 4 * s ** 2))

if __name__ == '__main__':
    fam = {}
    for f, pre in (('r740_lc.pkl', ''), ):
        try:
            for k, v in pd.read_pickle(SP + f).items(): fam[k] = v
        except Exception as e: print('missing', f, e)
    for f, k in (('r740_hp.pkl', 'HIGHPROB'), ('r742.pkl', 'DOLLAR_BARS'), ('r745.pkl', 'ALLOCATION')):
        try: fam[k] = pd.read_pickle(SP + f)
        except Exception as e: print('missing', f, e)
    allsr = []
    print('744 CSCV probability of backtest overfitting (16 blocks): chance the in-sample best variant lands in the bottom half out of sample')
    for k, M in fam.items():
        if M.shape[1] < 3: continue
        p, lm = pbo(M); s = np.sqrt(252) * sr(M.fillna(0).values); allsr += list(s / np.sqrt(252))
        print(f"  {k:12s} {M.shape[1]} variants, {len(M)} days: PBO {p:.0%} (median logit {lm:+.2f}); Sharpes " + ', '.join(f"{c} {x:.2f}" for c, x in zip(M.columns, s)))
    v = np.var(allsr); print(f"  trial-Sharpe variance (daily units) across all families: {v:.2e} (annualised sd {np.sqrt(v * 252):.2f})")
    B = pd.read_pickle(SP + 'r745_books.pkl'); P = pd.read_pickle(SP + 'r745.pkl'); live = {'LARGE': B.LARGE, 'HIGHPROB': B.HIGHPROB, 'EW_LIVE (50/50)': P.EW_LIVE}
    print('\n744 deflated Sharpe of the live books (probability the true Sharpe > 0 after N trials):')
    for nm, r in live.items():
        print(f"  {nm:16s} Sharpe {np.sqrt(252) * r.mean() / r.std():.2f}: " + ', '.join(f"N={n} DSR {dsr(r, n, v):.0%}" for n in (50, 200, 700)))
