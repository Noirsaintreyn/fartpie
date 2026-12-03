"""Report 622 (Dec 3 2026, Rey: 'test everything we know or are sure works, even things that work only now or do the OPPOSITE; break them down later'). SCREEN, not admission: nothing is dropped for failing the old both-halves rule; every look is printed with sign and era so regime stories can be built afterwards (then re-tested on fresh data).
Universe: xs/ext/wide_T.parquet flips (vector flips, S&P members, options ratio >= 1.5 as live; the 'known to work' gate) on the 23 names with theta_feat2 option features (9,868 flips: 15m 6,977 / 1h 2,891; 2019-Sep 2026). ret = flip return (vector exit, as the file). All features are the PRIOR close (shift 1d).
Part A (single features, high tercile vs low tercile of own trailing-252d PIT rank, both signs reported): gex, short_share, vanna, charm, vega, dex, pc_oi, pc_vol, tot_vol, iv30, iv_short, iv_long, term, skew, pc_vol 5d change; plus sign tests gex<0, gex_short<0, gex_long<0, term inverted; plus flip ratio (high vs low tercile).
Part B (flow x positioning, 2x2): flow states PCV_hi, PCV_lo, TOTV_hi, PCOI_hi, PCVchg_hi x positioning states NEG, SNEG, SSH_hi, CHM_hi, VAN_hi, DEX_lo, DEX_hi, TERMINV, SKW_hi, IV_hi, IV_lo, VEGA_hi. For each pair: cell (flow & positioning) vs all other flips; and flow LIFT inside the positioning state = (flow & pos) - (~flow & pos).
Reading: month-paired diff in bp, t, by era 2019-21 | 2022 | 2023-24 | 2025-26 (>=30 flips each side else blank). ~ (19 + 60) x 2 timeframes = ~160 primary looks: at |t|>=2 expect ~8 false by chance per 160; the summary counts them. Pairs are overlapping, not independent.
"""
import pandas as pd, numpy as np, os, warnings; warnings.filterwarnings('ignore')
UP = '/mnt/user-data/uploads/fartpie/'
W = pd.read_parquet(UP + 'xs/ext/wide_T.parquet'); W = W[W.sp & (W.ratio >= 1.5)].copy(); TK = [f[:-4] for f in os.listdir(UP + 'data/theta_feat2')]; W = W[W.tk.isin(TK)].reset_index(drop=True)
W['entry'] = pd.to_datetime(W.entry); W['day'] = W.entry.dt.normalize(); W['mon'] = W.entry.dt.strftime('%Y-%m')
y = W.entry.dt.year; W['era'] = np.select([y <= 2021, y == 2022, y <= 2024], ['19-21', '22', '23-24'], '25-26'); ERAS = ['19-21', '22', '23-24', '25-26']
def prep(tk):
    X = pd.read_csv(UP + f'data/theta_feat2/{tk}.csv', parse_dates=['date']).set_index('date').sort_index()
    rk = lambda s: s.rolling(252, min_periods=60).apply(lambda a: (a[:-1] < a[-1]).mean() if len(a) > 1 else np.nan, raw=True)
    F = pd.DataFrame(index=X.index)
    for c in ['gex', 'short_share', 'vanna', 'charm', 'vega', 'dex', 'pc_oi', 'pc_vol', 'tot_vol', 'iv30', 'iv_short', 'iv_long', 'term', 'skew']: F['r_' + c] = rk(X[c])
    F['pcv_chg'] = rk(X.pc_vol.rolling(3).mean() - X.pc_vol.rolling(20).mean()); F['gex'] = X.gex; F['gex_short'] = X.gex_short; F['gex_long'] = X.gex_long; F['term'] = X.term
    return F.shift(1)
FE = pd.concat({tk: prep(tk) for tk in TK}, names=['tk', 'day']).reset_index(); W = W.merge(FE, on=['tk', 'day'], how='left'); W['r_ratio'] = W.ratio.rank(pct=True)
def paired(a, b, min_n=30):
    if len(a) < min_n or len(b) < min_n: return np.nan, np.nan
    d = (a.groupby('mon').ret.mean() - b.groupby('mon').ret.mean()).dropna()
    return (d.mean() * 1e4, d.mean() / (d.std() / np.sqrt(len(d)))) if len(d) > 3 and d.std() > 0 else (np.nan, np.nan)
def row(D, a, b, label):
    d, t = paired(a, b); out = dict(label=label, na=len(a), nb=len(b), ma=a.ret.mean() * 1e4, mb=b.ret.mean() * 1e4, d=d, t=t)
    for e in ERAS: out['d_' + e], out['t_' + e] = paired(a[a.era == e], b[b.era == e])
    return out
def hi(D, c): return D[c] >= 2 / 3
def lo(D, c): return D[c] <= 1 / 3
def run(tf, D):
    A = []
    for c in ['gex', 'short_share', 'vanna', 'charm', 'vega', 'dex', 'pc_oi', 'pc_vol', 'tot_vol', 'iv30', 'iv_short', 'iv_long', 'term', 'skew']:
        k = 'r_' + c; A.append(row(D, D[hi(D, k) & D[k].notna()], D[lo(D, k) & D[k].notna()], f'{c} high vs low'))
    A.append(row(D, D[hi(D, 'pcv_chg')], D[lo(D, 'pcv_chg')], 'pc_vol 3d-vs-20d change high vs low')); A.append(row(D, D[hi(D, 'r_ratio')], D[lo(D, 'r_ratio')], 'options ratio high vs low'))
    for nm, c in (('gex<0', 'gex'), ('gex_short<0', 'gex_short'), ('gex_long<0', 'gex_long'), ('term inverted', 'term')):
        a = D[D[c] < 0] if c != 'term' else D[D[c] < 0]; b = D[D[c] >= 0]; A.append(row(D, a, b, f'{nm} vs not'))
    FL = {'PCV_hi': hi(D, 'r_pc_vol'), 'PCV_lo': lo(D, 'r_pc_vol'), 'TOTV_hi': hi(D, 'r_tot_vol'), 'PCOI_hi': hi(D, 'r_pc_oi'), 'PCVchg_hi': hi(D, 'pcv_chg')}
    PO = {'NEG': D.gex < 0, 'SNEG': D.gex_short < 0, 'SSH_hi': hi(D, 'r_short_share'), 'CHM_hi': hi(D, 'r_charm'), 'VAN_hi': hi(D, 'r_vanna'), 'DEX_lo': lo(D, 'r_dex'), 'DEX_hi': hi(D, 'r_dex'), 'TERMINV': D.term < 0, 'SKW_hi': hi(D, 'r_skew'), 'IV_hi': hi(D, 'r_iv30'), 'IV_lo': lo(D, 'r_iv30'), 'VEGA_hi': hi(D, 'r_vega')}
    B = []; L = []
    for fn, fm in FL.items():
        for pn, pm in PO.items():
            ok = D[fn.split('_')[0].lower() if False else 'ret'].notna(); cell = fm & pm
            B.append(row(D, D[cell], D[~cell], f'{fn} & {pn} vs rest')); L.append(row(D, D[cell], D[(~fm) & pm], f'{fn} LIFT inside {pn}'))
    return pd.DataFrame(A), pd.DataFrame(B), pd.DataFrame(L)
def show(T, title, top=None):
    print(f'\n--- {title} ---'); print(f'{"":44s} {"n":>11s} {"mean a/b bp":>14s} {"all d bp (t)":>15s} | ' + ' | '.join(f'{e:>13s}' for e in ERAS))
    for _, r in (T if top is None else T.head(top)).iterrows():
        f = lambda e: f'{r["d_"+e]:+6.0f} ({r["t_"+e]:+4.1f})' if not np.isnan(r['d_' + e]) else '      --     '
        print(f'{r.label:44s} {int(r.na):5d}/{int(r.nb):5d} {r.ma:+6.0f}/{r.mb:+6.0f} {r.d:+7.0f} ({r.t:+5.1f}) | ' + ' | '.join(f(e) for e in ERAS))
allr = []
for tf, h in (('15m', False), ('1h', True)):
    D = W[W.h1 == h].copy(); print(f'\n=========== {tf}: {len(D)} flips, base {D.ret.mean()*1e4:+.1f}bp; by era ' + ' '.join(f'{e} {D[D.era==e].ret.mean()*1e4:+.0f}bp (n{int((D.era==e).sum())})' for e in ERAS))
    A, B, L = run(tf, D); show(A, f'{tf} PART A single features (a = first group)')
    for nm, T in (('B cell vs rest', B), ('B flow lift inside positioning', L)):
        T = T.copy(); T['absr'] = T.t.abs(); show(T.sort_values('absr', ascending=False), f'{tf} PART {nm}: sorted by |t| pooled, top 25', 25)
        T['tf'] = tf; T['part'] = nm; allr.append(T)
    A['tf'] = tf; A['part'] = 'A'; allr.append(A)
R_ = pd.concat(allr); R_ = R_[R_.t.notna()]; n = len(R_)
print(f'\n===== SUMMARY: {n} looks; |t|>=2 pooled: {(R_.t.abs()>=2).sum()} (chance ~{0.05*n:.0f}); |t|>=3: {(R_.t.abs()>=3).sum()}')
E4 = R_.dropna(subset=['t_' + e for e in ERAS]); sg = np.sign(E4[['d_' + e for e in ERAS]].values); cons = E4[(abs(sg.sum(1)) == 4)]
print(f'looks with all 4 eras populated: {len(E4)}; same sign in all 4 eras: {len(cons)}; of those pooled |t|>=2: {(cons.t.abs()>=2).sum()}')
if len(cons): show(cons.assign(absr=cons.t.abs()).sort_values('absr', ascending=False), 'same sign in all 4 eras (top 20 by |t|)', 20)
R_['now'] = R_['t_25-26']; nw = R_[(R_['t_25-26'].abs() >= 2) & (R_[['d_19-21', 'd_22', 'd_23-24']].abs().max(1) >= 0) ]
print('\nWORKS NOW (2025-26 |t|>=2) but earlier eras opposite sign or ~0:'); x = R_[(R_['t_25-26'].abs() >= 2)].copy(); x['early'] = x[['d_19-21', 'd_22', 'd_23-24']].apply(lambda r: np.nansum(np.sign(r.values) * np.sign(x.loc[r.name, 'd_25-26']) if False else 0), axis=1)
for _, r in x.sort_values('t_25-26', key=abs, ascending=False).head(25).iterrows():
    same = [np.sign(r['d_' + e]) == np.sign(r['d_25-26']) for e in ['19-21', '22', '23-24'] if not np.isnan(r['d_' + e])]
    print(f'  {r.tf} {r.label:44s} 25-26 {r["d_25-26"]:+5.0f} (t{r["t_25-26"]:+4.1f}) | earlier same-sign {sum(same)}/{len(same)} | all d {r.d:+5.0f} t{r.t:+4.1f}')
