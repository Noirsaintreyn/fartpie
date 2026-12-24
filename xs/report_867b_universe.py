"""867 part 2: 1999-2018 sector/regime hypothesis tested 2019-2026 on the sector ETFs, the large-cap book candidates and the channel flips (IDEOLOGY 867)."""
import json, pickle, numpy as np, pandas as pd, statsmodels.api as sm, warnings; warnings.filterwarnings('ignore')
R = pd.read_pickle('/home/claude/data867/regimes_sectors.pkl'); R = R[R.index >= '1999-01-01']
SEC = {'XLK': 'Tech', 'XLF': 'Financials', 'XLE': 'Energy', 'XLV': 'Health Care', 'XLY': 'Cons Disc', 'XLP': 'Cons Staples', 'XLI': 'Industrials', 'XLB': 'Materials', 'XLU': 'Utilities', 'XLRE': 'Real Estate', 'XLC': 'Comm Svcs'}
GICS = {'Information Technology': 'Tech', 'Financials': 'Financials', 'Energy': 'Energy', 'Health Care': 'Health Care', 'Consumer Discretionary': 'Cons Disc', 'Consumer Staples': 'Cons Staples',
        'Industrials': 'Industrials', 'Materials': 'Materials', 'Utilities': 'Utilities', 'Real Estate': 'Real Estate', 'Communication Services': 'Comm Svcs'}
sec = {k: GICS.get(v) for k, v in json.load(open('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/sectors667.json')).items()}
FWS = {'QUAD': ['GOLDILOCKS', 'REFLATION', 'STAGFLATION', 'SLOWDOWN'], 'FED': ['HIKING', 'HOLD', 'CUTTING'], 'CURVE': ['NORMAL', 'INVERTED'], 'SLOPE': ['STEEPENING', 'FLATTENING'], 'CREDIT': ['TIGHTENING', 'WIDENING']}
def nw(x):
    x = x.dropna(); return np.nan if len(x) < 12 else sm.OLS(x.values, np.ones(len(x))).fit(cov_type='HAC', cov_kwds={'maxlags': 3}).tvalues[0]
# hypothesis from 1999-2018 only
H = {}
tr = R[R.index.year <= 2018]
for fw, states in FWS.items():
    for s in states:
        for e, nm in SEC.items():
            x = (tr[e] - tr.SPY)[tr[fw] == s].dropna() * 100
            if len(x) < 12: continue
            t = nw(x); H[(fw, s, nm)] = 'good' if (x.mean() > 0 and t >= 1.5) else 'bad' if (x.mean() < 0 and t <= -1.5) else 'neutral'
print("HYPOTHESIS (1999-2018): " + ' | '.join(f"{fw} {s}: good {[k[2] for k, v in H.items() if k[:2] == (fw, s) and v == 'good']} bad {[k[2] for k, v in H.items() if k[:2] == (fw, s) and v == 'bad']}" for fw, st in FWS.items() for s in st))
reg = R[list(FWS)]
def tag(df, tcol):
    df = df.copy(); m = pd.to_datetime(df[tcol]).dt.to_period('M').dt.to_timestamp(); df = df.join(reg, on=m.rename('m')) if False else pd.concat([df.reset_index(drop=True), reg.reindex(m.values).reset_index(drop=True)], axis=1)
    for fw in FWS: df[f'H_{fw}'] = [H.get((fw, s, se), None) if isinstance(se, str) else None for s, se in zip(df[fw], df.sector)]
    return df
def test(name, df, val, per):
    print(f"\n== {name}: {len(df):,} trades with a sector")
    for fw in FWS:
        g = df.dropna(subset=[f'H_{fw}']); m = g.groupby(f'H_{fw}')[val].mean(); c = g[f'H_{fw}'].value_counts()
        pp = sorted(g[per].unique()); bp = g.groupby([per, f'H_{fw}'])[val].mean().unstack()
        wins = sum(1 for p in pp if p in bp.index and 'good' in bp and 'bad' in bp and bp.loc[p, 'good'] == bp.loc[p, 'good'] and bp.loc[p, 'bad'] == bp.loc[p, 'bad'] and bp.loc[p, 'good'] > bp.loc[p, 'bad'])
        npp = sum(1 for p in pp if p in bp.index and 'good' in bp and 'bad' in bp and bp.loc[p, 'good'] == bp.loc[p, 'good'] and bp.loc[p, 'bad'] == bp.loc[p, 'bad'])
        print(f"   {fw:6s} good {m.get('good', np.nan):+.2%} (n {c.get('good', 0):,}) | neutral {m.get('neutral', np.nan):+.2%} (n {c.get('neutral', 0):,}) | bad {m.get('bad', np.nan):+.2%} (n {c.get('bad', 0):,}) | good > bad in {wins}/{npp} {per}s")
# (c) the ETFs themselves 2019-26
te = R[R.index.year >= 2019]; rows = []
for e, nm in SEC.items():
    for m_, r_ in te.iterrows():
        if r_[e] == r_[e]: rows.append(dict(t=m_, sector=nm, ex=r_[e] - r_.SPY))
E = tag(pd.DataFrame(rows), 't'); E['yr'] = pd.to_datetime(E.t).dt.year; test('SECTOR ETFs 2019-2026 (monthly excess over SPY)', E, 'ex', 'yr')
# (a) large-cap book candidates
F = pd.read_pickle('/home/claude/data772/f782.pkl'); F['sector'] = F.tk.map(sec); F = tag(F, 'entry'); F['yr'] = pd.to_datetime(F.entry).dt.year; test('LARGE-CAP BOOK candidates (f782, trade return)', F, 'ret', 'yr')
print("   large-cap book candidates by sector x QUAD, mean trade return (n):")
print(F.pivot_table(index='sector', columns='QUAD', values='ret', aggfunc=lambda x: f"{x.mean():+.2%} ({len(x)})").to_string())
# (b) channel flips
for book, tf in (('lc', '15m'), ('lc', '1h'), ('sc', '1h'), ('sc', '4h')):
    Z = pickle.load(open(f'/home/claude/data833/r857_{book}_{tf}.pkl', 'rb')); Z['sector'] = Z.tk.map(sec); Z = Z.dropna(subset=['sector'])
    Z = tag(Z, 't'); Z['yr'] = pd.to_datetime(Z.t).dt.year
    test(f'CHANNEL FLIPS {book} {tf} (all flips, money at the flip)', Z, 'net', 'per')
    T = Z[Z.top]; test(f'CHANNEL FLIPS {book} {tf} (top fifth)', T, 'net', 'per')
pd.to_pickle(dict(H=H), '/home/claude/data867/hyp.pkl')
