"""Report 629 (Dec 3 2026, Rey: 'ignore [the bar]; test everything that was positive today or leads on ALL books and see which sticks, or cut off a clear bottom'). DECLARED BEFORE RESULTS. NO significance bar; this is a stickiness / bottom-cut screen.
Flags = the BAD side of each of today's leads (declared directions from 622-628): GEXHI (net-gamma rank top tercile, bad), TINV (term inverted, bad), HOT (tot_vol top tercile AND term inverted, bad), PCVLO (put/call volume bottom tercile, bad; PCV high was the + lead), CHMLO (charm bottom tercile, bad), XSKEWHI (cross-sectional skew top tercile vs the 22 other names, bad), OWNSKEWLO (own-rank skew bottom tercile, bad; own high was +), HISTRXLO (mean day-0 reaction of the previous 4 earnings reports, bottom tercile, bad; high was +), EARNUP20 (an UP earnings reaction in the last ~20 sessions, bad: 620 small-cap direction, opposite of the 'same direction' hypothesis), NOBUY (no insider open-market buy in 90d, bad), SELLCLUS (>= 3 insiders selling in 30d, neutral-to-bad). 
Books (all vector flips, entry next open, vector-only exit): LARGE-15m and LARGE-1h (wide_T, S&P ratio>=1.5; options flags on the 23 theta names only), LARGE-4h and LARGE-1D (t626, 54 names, 3bp), SMALL-1D (flips517, 1,504 sub-$5 flips, net r). Options flags exist only where theta data exist (NaN elsewhere); insider/earnings flags exist in every book.
Measures per flag x book: n flagged, mean flagged, mean KEPT (flag removed) minus mean ALL (improvement from cutting it), same by era 2018-21 | 22-23 | 24-26, and whether the flagged group's mean is below the kept mean in each era. STICKS = cutting the flag improves the mean in every era in every book where >=20 flagged trades exist per era. BOTTOM = count of bad flags (0 / 1 / 2+) monotone? Also report cut-all-flagged (>=1 bad flag) and cut-2+ rules. Thresholds (terciles) use each book's own sample (mild look-ahead, said plainly). ~11 flags x 5 books = ~50 looks; no p-values asserted."""
import sys, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); import report_561_anchored_vwap_flips as R
UP = '/mnt/user-data/uploads/fartpie/'; SC = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
THETA = [f[:-4] for f in os.listdir(UP + 'data/theta_feat2') if f[:-4] not in ('QQQ', 'SPY', 'IWM', 'DIA')]
rk = lambda s: s.rolling(252, min_periods=60).apply(lambda a: (a[:-1] < a[-1]).mean() if len(a) > 1 else np.nan, raw=True)
rows = []
for tk in THETA:
    X = pd.read_csv(UP + f'data/theta_feat2/{tk}.csv', parse_dates=['date']).set_index('date').sort_index()
    f = pd.DataFrame({'tk': tk, 'gex_r': rk(X['gex']), 'charm_r': rk(X['charm']), 'pcv_r': rk(X['pc_vol']), 'totv_r': rk(X['tot_vol']), 'term': X['term'], 'skew': X['skew'], 'skew_own': rk(X['skew'])}, index=X.index); rows.append(f.reset_index().rename(columns={'date': 'day'}))
S = pd.concat(rows); S['n'] = S.groupby('day').tk.transform('count'); S['skew_xs'] = S.groupby('day')['skew'].rank(pct=True); S.loc[S.n < 15, 'skew_xs'] = np.nan; S = S.sort_values(['tk', 'day'])
for c in ('gex_r', 'charm_r', 'pcv_r', 'totv_r', 'term', 'skew_xs', 'skew_own'): S[c] = S.groupby('tk')[c].shift(1)
I = pd.read_pickle(SC + 'ext/insider_PS_all.pkl'); I = I[I.TRANS_CODE.isin(['S', 'P'])].copy(); I['f'] = pd.to_datetime(I.FILING_DATE, errors='coerce'); I['tk'] = I.ISSUERTRADINGSYMBOL.str.upper(); I = I.dropna(subset=['f', 'tk']); IG = {k: g.sort_values('f') for k, g in I[['tk', 'f', 'TRANS_CODE', 'RPTOWNERCIK']].groupby('tk')}
def ins(tk, d):
    g = IG.get(tk)
    if g is None: return np.nan, np.nan
    f = g.f.values; d64 = np.datetime64(d); a = np.searchsorted(f, d64 - np.timedelta64(30, 'D'), 'left'); b = np.searchsorted(f, d64 - np.timedelta64(90, 'D'), 'left'); h = np.searchsorted(f, d64, 'left')
    return float(g.iloc[a:h][g.iloc[a:h].TRANS_CODE == 'S'].RPTOWNERCIK.nunique() >= 3), float((g.iloc[b:h].TRANS_CODE == 'P').any())
def rxtab(close, ev):
    if ev is None or close is None or len(close) < 100: return None
    ix = close.index; C = close.values; out = []
    for ts, est, rep in ev:
        ts = pd.Timestamp(ts); ts = ts.tz_convert('America/New_York').tz_localize(None) if ts.tzinfo is not None else ts; day = ts.normalize(); k = ix.searchsorted(day, 'left')
        if ts.hour >= 15 and k < len(ix) and ix[k] == day: k += 1
        if 0 < k < len(ix) and not (np.isnan(est) or np.isnan(rep)): out.append((ix[k], C[k] / C[k - 1] - 1))
    return pd.DataFrame(out, columns=['dt', 'r']).sort_values('dt') if out else None
def lload(tk):
    f = f'data/fund/earn/{tk}.parquet'
    if not os.path.exists(f): return None
    e = pd.read_parquet(f); e = e[e.rep.notna() & e.est.notna()]; return list(zip(e.when, e.est, e.rep))
def sload(tk):
    f = f'data/fund/yf_small/{tk}_earn.parquet'
    if not os.path.exists(f): return None
    e = pd.read_parquet(f); e = e[e['Reported EPS'].notna() & e['EPS Estimate'].notna()]; return list(zip(e.index, e['EPS Estimate'], e['Reported EPS']))
def eh(rx, d):
    if rx is None: return np.nan, np.nan
    p = rx[rx.dt < d - pd.Timedelta(days=1)]
    if len(p) < 4: return np.nan, np.nan
    last = p.iloc[-1]; return p.r.tail(4).mean(), float(last['r'] >= 0 and (d - last['dt']).days <= 28)
def build(D, rxmap, tkcol='tk'):
    D = D.copy().reset_index(drop=True); D['day'] = D.t.dt.normalize(); a = [ins(tk, d) for tk, d in zip(D.tk, D.day)]; D[['SELLCLUS', 'BUY']] = pd.DataFrame(a); b = [eh(rxmap.get(tk), d) for tk, d in zip(D.tk, D.day)]; D[['hx', 'EARNUP20']] = pd.DataFrame(b)
    D = D.merge(S[['tk', 'day', 'gex_r', 'charm_r', 'pcv_r', 'totv_r', 'term', 'skew_xs', 'skew_own']], on=['tk', 'day'], how='left')
    o = lambda m, x: np.where(x.notna(), m.astype(float), np.nan)
    D['GEXHI'] = o(D.gex_r >= 2 / 3, D.gex_r); D['TINV'] = o(D.term < 0, D.term); D['HOT'] = o((D.totv_r >= 2 / 3) & (D.term < 0), D.term); D['PCVLO'] = o(D.pcv_r <= 1 / 3, D.pcv_r); D['CHMLO'] = o(D.charm_r <= 1 / 3, D.charm_r); D['XSKEWHI'] = o(D.skew_xs >= 2 / 3, D.skew_xs); D['OWNSKEWLO'] = o(D.skew_own <= 1 / 3, D.skew_own)
    q = D['hx'].quantile(1 / 3); D['HISTRXLO'] = o(D['hx'] <= q, D['hx']); D['NOBUY'] = o(D.BUY == 0, D.BUY); return D
FLAGS = ['GEXHI', 'TINV', 'HOT', 'PCVLO', 'CHMLO', 'XSKEWHI', 'OWNSKEWLO', 'HISTRXLO', 'EARNUP20', 'NOBUY', 'SELLCLUS']; ERA = ['18-21', '22-23', '24-26']
def report(D, name, unit):
    sc = 1e4 if unit == 'bp' else 100; y = D.t.dt.year; D['era'] = np.select([y <= 2021, y <= 2023], ERA[:2], ERA[2]); print(f'\n##### {name}: {len(D)} trades, base {D.y.mean()*sc:+.1f}{unit}, median {D.y.median()*sc:+.1f}{unit}')
    print(f'{"flag":11s} {"n flag":>7s} {"flagged":>9s} {"kept":>9s} {"cut gain":>9s} | ' + ' | '.join(f'{e} gain (flag<kept?)' for e in ERA)); res = {}
    for f in FLAGS:
        m = D[f] == 1; k = D[f] == 0
        if m.sum() < 20: print(f'{f:11s} n/a ({int(m.sum())})'); continue
        base = D[D[f].notna()].y.mean(); gain = D[k].y.mean() - base; s = f'{f:11s} {int(m.sum()):7d} {D[m].y.mean()*sc:+9.1f} {D[k].y.mean()*sc:+9.1f} {gain*sc:+9.1f} |'; eg = []
        for e in ERA:
            mm = m & (D.era == e); kk = k & (D.era == e); ba = D[D[f].notna() & (D.era == e)].y.mean()
            if mm.sum() < 20: s += f' {"--":>22s} |'; eg.append(np.nan); continue
            g = (D[kk].y.mean() - ba) * sc; eg.append(g); s += f' {g:+8.1f} ({"Y" if D[mm].y.mean() < D[kk].y.mean() else "n"}) {int(mm.sum()):4d}   |'
        print(s); res[f] = (gain * sc, eg)
    nb = sum(D[f] == 1 for f in FLAGS if f in D and f not in ('SELLCLUS',)).astype(float) if False else None
    bad = D[[f for f in FLAGS if f != 'SELLCLUS']].fillna(0).sum(axis=1); print(f'  bad-flag count -> mean: ' + ' | '.join(f'{lab}: {D[sel].y.mean()*sc:+.1f}{unit} (n {int(sel.sum())})' for lab, sel in (('0', bad == 0), ('1', bad == 1), ('2+', bad >= 2))))
    for lab, keep in (('cut >=1 bad flag', bad == 0), ('cut >=2 bad flags', bad < 2)): print(f'  {lab}: kept {int(keep.sum())}/{len(D)} mean {D[keep].y.mean()*sc:+.1f}{unit} vs all {D.y.mean()*sc:+.1f} | by era gain ' + ' '.join(f'{e} {(D[keep & (D.era==e)].y.mean()-D[D.era==e].y.mean())*sc:+.1f}' for e in ERA))
    return res
ALL = {}
Wt = pd.read_parquet(UP + 'xs/ext/wide_T.parquet'); Wt = Wt[Wt.sp & (Wt.ratio >= 1.5)].copy(); Wt['t'] = pd.to_datetime(Wt.entry); Wt['y'] = Wt.ret
RXL = {tk: rxtab(R.daily_large(tk)['close'].dropna(), lload(tk)) for tk in Wt.tk.unique()}
for tf, h in (('LARGE-15m', False), ('LARGE-1h', True)): ALL[tf] = report(build(Wt[Wt.h1 == h][['tk', 't', 'y']], RXL), tf, 'bp')
T = pd.read_pickle(SC + 't626.pkl'); T['y'] = T.gross - .0003; T = T[(T.t < '2026-03-20')]
for tf in ('4h', '1D'): ALL['LARGE-' + tf] = report(build(T[T.tf == tf][['tk', 't', 'y']], RXL), 'LARGE-' + tf, 'pp')
F = pd.read_pickle(SC + 'ext/flips517.pkl'); F['t'] = pd.to_datetime(F.d); F['y'] = F.r; W = pd.read_pickle(SC + 'ext/wide_daily_ohlcv.pkl'); RXS = {tk: rxtab(W[tk]['close'].dropna() if tk in W else None, sload(tk)) for tk in F.tk.unique()}
ALL['SMALL-1D'] = report(build(F[['tk', 't', 'y']], RXS), 'SMALL-1D', 'pp')
print('\n===== STICK TABLE: cut gain by book (unit: bp for 15m/1h, pp for others); era signs in brackets (+ = cutting helped)')
print(f'{"flag":11s} ' + ' '.join(f'{b:>22s}' for b in ALL))
for f in FLAGS:
    s = f'{f:11s} '; pos = 0; tot = 0; ep = 0; et = 0
    for b, r in ALL.items():
        if f not in r: s += f'{"--":>22s} '; continue
        g, eg = r[f]; sg = ''.join('+' if x > 0 else '-' if x < 0 else '0' if x == x else '.' for x in eg); s += f'{g:+9.1f} [{sg}]'.rjust(22) + ' '; tot += 1; pos += g > 0; ep += sum(x > 0 for x in eg if x == x); et += sum(x == x for x in eg)
    print(s + f' | books+ {pos}/{tot}, era-cells+ {ep}/{et}')
