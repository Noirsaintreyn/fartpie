"""Report 689 (declared in IDEOLOGY.md 689): do high-vol, high-volume (or low-turnover) daily bull flips reverse the next session / earn less?
Lead: Novy-Marx & Velikov, reversals as a return to liquidity provision. Flips = the 677/687 daily set; Rey's fills; R = net / ATRP."""
import json, numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings('ignore')
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
ERAS = (('17-18', lambda y: y <= 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))

def clean(q):
    q = q.dropna(subset=['open', 'high', 'low', 'close']).copy(); q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index); return q

def cl(z, ind, col):
    ok = ind.notna() & z[col].notna(); z, ind = z[ok], ind[ok]
    if (ind == 1).sum() < 15 or (ind == 0).sum() < 15: return np.nan, np.nan, int((ind == 1).sum()), int((ind == 0).sum())
    m = sm.OLS(z[col].values, sm.add_constant(ind.values.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(z.mon)[0]})
    return m.params[1], m.tvalues[1], int((ind == 1).sum()), int((ind == 0).sum())

def contrast(Z, ind, lab, sgn):
    """ind: 1 = group A, 0 = group B, NaN = not in contrast. sgn = hypothesised sign of A - B."""
    tr = Z.y.between(2019, 2021); res = {}
    for col in ('NEXT', 'R'):
        a = cl(Z, ind, col); x = cl(Z[tr], ind[tr], col); t = cl(Z[~tr], ind[~tr], col); er = [cl(Z[g(Z.y)], ind[g(Z.y)], col)[0] for _, g in ERAS]
        ok = (np.sign(x[0]) == sgn) and (np.sign(t[0]) == sgn) and abs(t[1]) >= 3 and sum(np.sign(e) == sgn for e in er if e == e) >= 3
        print(f"  {lab} [{col}] A {Z[ind == 1][col].mean():+.3f} (n {a[2]}) vs B {Z[ind == 0][col].mean():+.3f} (n {a[3]}) | diff {a[0]:+.3f} [t {a[1]:+.1f}] | train {x[0]:+.3f} [t {x[1]:+.1f}] | test {t[0]:+.3f} [t {t[1]:+.1f}] | eras "
              + ' '.join(f'{e:+.3f}' for e in er) + f" | hyp sign {'+' if sgn > 0 else '-'} -> {'PASS' if ok else 'fail'}")
        res[col] = ok
    return res

def grid(Z, a, b, la, lb, sub=None):
    S = Z if sub is None else Z[sub]
    for col in ('NEXT', 'R'):
        print(f"  grid {la} (rows low/mid/high) x {lb} (cols low/mid/high), mean {col}  [n]")
        for i in range(3):
            cells = [S[(S[a] == i) & (S[b] == j)] for j in range(3)]
            print('    ' + ' | '.join(f"{c[col].mean():+.3f} [{len(c)}]" for c in cells))

def terc(Z, col):
    tr = Z.y.between(2019, 2021); c = Z.loc[tr, col].quantile([1 / 3, 2 / 3]).values
    return pd.Series(np.where(Z[col].isna(), np.nan, np.where(Z[col] >= c[1], 2, np.where(Z[col] <= c[0], 0, 1))), index=Z.index), c

if __name__ == '__main__':
    Z = pd.read_pickle(SP + 'e687a.pkl'); RAW = pd.read_pickle(SP + 'daily660.pkl')
    sh = pd.read_pickle(SP + 'shares689.pkl'); sh['end'] = pd.to_datetime(sh.end); ck = json.load(open(SP + 'cik689.json'))['cik']
    SH = {c: g.sort_values('end').drop_duplicates('end', keep='last').set_index('end').val for c, g in sh.groupby('cik')}
    feats = []
    for tk, z in Z.groupby('tk'):
        q = clean(RAW[tk]); o, h, l, c, v = (q[k].values.astype(float) for k in ('open', 'high', 'low', 'close', 'volume'))
        pc = np.r_[np.nan, c[:-1]]; tr_ = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1); atr = pd.Series(tr_).ewm(alpha=1 / 14, adjust=False).mean().values
        pos = {d: k for k, d in enumerate(q.index)}; s = SH.get(ck.get(tk))
        for k, t in z.t.items():
            i = pos.get(t)
            if i is None or i < 60 or i + 1 >= len(c): continue
            p50 = v[i - 50:i].mean(); vol20 = v[i - 19:i + 1].mean(); turn = np.nan
            if s is not None:
                ss = s[s.index <= t - pd.Timedelta(days=60)]
                if len(ss) and ss.iloc[-1] > 0: turn = vol20 / ss.iloc[-1]
            feats.append(dict(k=k, NEXT=(c[i + 1] - c[i]) / atr[i], ABVOL=v[i] / p50 if p50 > 0 else np.nan, TURN=turn, DVOL=np.mean(c[i - 19:i + 1] * v[i - 19:i + 1])))
    Z = Z.drop(columns=['RVOL'], errors='ignore').join(pd.DataFrame(feats).set_index('k'), how='inner').replace([np.inf, -np.inf], np.nan)
    Z['ATRP'] = Z.atrp
    print(f"689: {len(Z)} daily bull flips; TURN available on {Z.TURN.notna().mean():.0%} ({Z.TURN.notna().sum()}); median TURN {Z.TURN.median():.4f}/day")
    print(f"All flips: NEXT mean {Z.NEXT.mean():+.3f} ATR (share negative {np.mean(Z.NEXT < 0):.0%}), R mean {Z.R.mean():+.2f}; train NEXT {Z[Z.y.between(2019, 2021)].NEXT.mean():+.3f} | test {Z[~Z.y.between(2019, 2021)].NEXT.mean():+.3f}")
    for f in ('ATRP', 'ABVOL', 'TURN'):
        Z[f + '_g'], cuts = terc(Z, f)
        print(f"  {f} terciles (train cuts {cuts[0]:.4g} / {cuts[1]:.4g}): NEXT " + ' / '.join(f"{Z[Z[f + '_g'] == g].NEXT.mean():+.3f}" for g in range(3))
              + ' | R ' + ' / '.join(f"{Z[Z[f + '_g'] == g].R.mean():+.2f}" for g in range(3)))
    print('\nH1 (lead): high ATRP & high ABVOL (A) vs low ATRP & low ABVOL (B); hypothesis A - B < 0')
    ind = pd.Series(np.where((Z.ATRP_g == 2) & (Z.ABVOL_g == 2), 1.0, np.where((Z.ATRP_g == 0) & (Z.ABVOL_g == 0), 0.0, np.nan)), index=Z.index)
    h1 = contrast(Z, ind, 'H1', -1)
    print('  also high ATRP & high ABVOL vs all other flips:')
    contrast(Z, pd.Series(np.where((Z.ATRP_g == 2) & (Z.ABVOL_g == 2), 1.0, 0.0), index=Z.index), 'H1b', -1)
    print('\nH2 (paper): inside the top ATRP third, LOW TURN (A) vs HIGH TURN (B); hypothesis A - B < 0')
    ind2 = pd.Series(np.where((Z.ATRP_g == 2) & (Z.TURN_g == 0), 1.0, np.where((Z.ATRP_g == 2) & (Z.TURN_g == 2), 0.0, np.nan)), index=Z.index)
    h2 = contrast(Z, ind2, 'H2', -1)
    tr = Z.y.between(2019, 2021)
    print('\nGrids, TEST (2018 + 2022+):'); grid(Z, 'ATRP_g', 'ABVOL_g', 'ATRP', 'ABVOL', ~tr); grid(Z, 'ATRP_g', 'TURN_g', 'ATRP', 'TURN', ~tr)
    print('Grids, TRAIN (2019-21):'); grid(Z, 'ATRP_g', 'ABVOL_g', 'ATRP', 'ABVOL', tr); grid(Z, 'ATRP_g', 'TURN_g', 'ATRP', 'TURN', tr)
    print(f"\nVERDICT 689: H1 NEXT {'PASS' if h1['NEXT'] else 'fail'}, H1 R {'PASS' if h1['R'] else 'fail'}, H2 NEXT {'PASS' if h2['NEXT'] else 'fail'}, H2 R {'PASS' if h2['R'] else 'fail'}")
    Z.to_pickle(SP + 'e689.pkl')
