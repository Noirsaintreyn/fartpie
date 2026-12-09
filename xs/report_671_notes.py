"""Report 671 (declared in IDEOLOGY.md 671). Usage: python3 xs/report_671_notes.py A|B|C|D|E|F"""
import sys, json, numpy as np, pandas as pd, warnings, statsmodels.api as sm
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
PART = sys.argv[1]
ERAS = (('18', lambda y: y <= 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))

def cdiff(y, g, mon, w=None):
    """mean(y|g=1) - mean(y|g=0) with month-clustered t; w = optional weights (WLS)."""
    ok = ~(np.isnan(y) | np.isnan(g)); y, g, mon = y[ok], g[ok], mon[ok]
    if (g == 1).sum() < 5 or (g == 0).sum() < 5: return np.nan, np.nan, int((g == 1).sum()), int((g == 0).sum())
    X = sm.add_constant(g.astype(float))
    m = (sm.WLS(y, X, weights=w[ok]) if w is not None else sm.OLS(y, X)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(mon)[0]})
    return m.params[1], m.tvalues[1], int((g == 1).sum()), int((g == 0).sum())

def report(lab, df, gcol, ycol='R', w=None, out=print):
    """train | test diff with t, and eras; df has split, era, mon, gcol in {1,0,nan}."""
    s = []
    for part in ('train', 'test'):
        z = df[df.split == part]; d, t, na, nb = cdiff(z[ycol].values.astype(float), z[gcol].values.astype(float), z.mon.values, None if w is None else z[w].values)
        s.append((d, t, na, nb))
    er = []
    for e, f in ERAS:
        z = df[f(df.t.dt.year)]; d, t, na, nb = cdiff(z[ycol].values.astype(float), z[gcol].values.astype(float), z.mon.values, None if w is None else z[w].values); er.append(d)
    sign_eras = sum(np.sign(x) == np.sign(s[1][0]) for x in er if x == x)
    out(f"  {lab:34s} train {s[0][0]:+.2f} [t {s[0][1]:+.1f}] n {s[0][2]}/{s[0][3]} | test {s[1][0]:+.2f} [t {s[1][1]:+.1f}] n {s[1][2]}/{s[1][3]} | eras " + ' '.join(f'{x:+.2f}' for x in er) + f" ({sign_eras}/4 same sign as test)")
    return s, er

E = pd.read_pickle(SP + 'e669.pkl').reset_index(drop=True)
E['mon'] = E.t.dt.to_period('M').astype(str); E['REACH3'] = (E.PK >= 3).astype(float)
if PART in ('A', 'B', 'B2', 'D', 'F'):
    RAW = pd.read_pickle(SP + 'daily660.pkl')
    for k, q in RAW.items(): q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index)

# ---------------------------------------------------------------- A: VWAP sigma bands
if PART == 'A':
    feats = {}
    for tk, ev in E.groupby('tk'):
        q = RAW[tk].dropna(subset=['close']); tp = (q.high + q.low + q.close) / 3; v = q.volume.astype(float).fillna(0)
        res = {}
        for a, per, mn in (('W', 'W', 3), ('M', 'M', 10), ('Q', 'Q', 10), ('Y', 'Y', 10)):
            key = q.index.to_period(per)
            cv = v.groupby(key).cumsum(); cpv = (tp * v).groupby(key).cumsum(); cp2v = (tp * tp * v).groupby(key).cumsum(); cnt = v.groupby(key).cumcount() + 1
            vw = cpv / cv; sd = np.sqrt((cp2v / cv - vw * vw).clip(lower=0))
            z = (q.close - vw) / sd; z[(cnt < mn) | (sd <= 0)] = np.nan; res[a] = z
        Z = pd.DataFrame(res)
        for k, r in ev.iterrows():
            if r.t in Z.index: feats[k] = Z.loc[r.t].to_dict()
    F = pd.DataFrame.from_dict(feats, orient='index'); E = E.join(F.add_prefix('z'))
    # session anchor from 1h bars (2024-26 only, where 1h exists)
    H = pd.read_pickle(SP + 'h1_660.pkl'); zd = {}
    for k, r in E[E.t >= '2024-01-11'].iterrows():
        h = H.get(r.tk)
        if h is None: continue
        d = h[h.index.normalize() == r.t.normalize()]
        if len(d) < 4: continue
        tp = (d.high + d.low + d.close) / 3; v = d.volume.astype(float);
        if v.sum() <= 0: continue
        vw = (tp * v).sum() / v.sum(); sd = np.sqrt(((tp - vw) ** 2 * v).sum() / v.sum())
        if sd > 0: zd[k] = (d.close.iloc[-1] - vw) / sd
    E['zD'] = pd.Series(zd)
    E.to_pickle(SP + 'e671A.pkl')
    bins = [-np.inf, -2, -1, 0, 1, 2, np.inf]; lab = ['<=-2', '-2..-1', '-1..0', '0..1', '1..2', '>2']
    for setn, S in (('ALL', E), ('HV', E[E.hv])):
        print(f'\n=== A {setn}: flips by VWAP z band (mean R | REACH3 %, n), train | test')
        for a in ('W', 'M', 'Q', 'Y', 'D'):
            c = S[f'z{a}']; b = pd.cut(c, bins, labels=lab)
            line = f'  {a}: '
            for part in ('train', 'test'):
                z = S[S.split == part]; bb = b[z.index]
                line += part + ' ' + ' '.join(f"{l} {z.R[bb == l].mean():+.2f}|{z.REACH3[bb == l].mean()*100:.0f}% n{int((bb == l).sum())}" for l in lab) + ' || '
            print(line)
        print(f'--- A tests {setn} (T1 above minus below VWAP, hyp +; T2 z<=-1 minus z>-1, hyp -)')
        for a in ('W', 'M', 'Q', 'Y', 'D'):
            S = S.copy(); c = S[f'z{a}']
            S['g1'] = np.where(c.isna(), np.nan, (c > 0).astype(float)); S['g2'] = np.where(c.isna(), np.nan, (c <= -1).astype(float))
            report(f'{a} T1 above-below', S, 'g1'); report(f'{a} T2 below-1sd minus rest', S, 'g2')
            report(f'{a} T1 REACH3 above-below', S, 'g1', 'REACH3')
        S = E[E.hv] if setn == 'HV' else E

# ---------------------------------------------------------------- B: volume profile nodes + placebo levels
if PART == 'B':
    NB, W, ND = 40, 60, 100; rng = np.random.default_rng(671)
    SH = rng.integers(5, 36, size=ND)
    def feats(hist, edges, c, A):
        """hist: (k, NB) array of profiles (row 0 real, others shifted). returns NODE, AHEAD, OUTVA, POCD per row."""
        tot = hist.sum(1); w = edges[1] - edges[0]; b = min(max(int((c - edges[0]) / w), 0), NB - 1)
        node = ((hist < hist[:, [b]]).sum(1) + 0.5 * (hist == hist[:, [b]]).sum(1)) / NB
        lo, hi = c, c + 2 * A; ov = np.clip(np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo), 0, None) / w
        ahead = (hist * ov).sum(1) / tot
        poc = hist.argmax(1); pocd = (c - (edges[poc] + w / 2)) / A
        outva = np.zeros(len(hist))
        for r in range(len(hist)):
            h = hist[r]; L = R = poc[r]; acc = h[L]
            while acc < 0.7 * tot[r]:
                up = h[R + 1] if R + 1 < NB else -1; dn = h[L - 1] if L - 1 >= 0 else -1
                if up < 0 and dn < 0: break
                if up >= dn: R += 1; acc += up
                else: L -= 1; acc -= -dn
            vah, val = edges[R + 1], edges[L]
            outva[r] = 1 if c > vah else (-1 if c < val else 0)
        return node, ahead, outva, pocd
    rows = {}
    for tk, ev in E.groupby('tk'):
        q = RAW[tk].dropna(subset=['close']); ix = q.index; H, L, V, C = q.high.values, q.low.values, q.volume.astype(float).fillna(0).values, q.close.values
        for k, r in ev.iterrows():
            if r.t not in ix: continue
            i = ix.get_loc(r.t)
            if i < W: continue
            h, l, v = H[i - W + 1:i + 1], L[i - W + 1:i + 1], V[i - W + 1:i + 1]; c = C[i]; A = r.atrp * c
            e = np.linspace(l.min(), h.max(), NB + 1); rngd = np.where(h - l > 0, h - l, np.nan)
            ov = np.clip(np.minimum(h[:, None], e[None, 1:]) - np.maximum(l[:, None], e[None, :-1]), 0, None) / rngd[:, None]
            ov = np.where(np.isnan(ov), 0, ov)
            flat = np.isnan(rngd)
            if flat.any():
                for j in np.where(flat)[0]: ov[j, min(int((h[j] - e[0]) / (e[1] - e[0])), NB - 1)] = 1
            hist = (ov * v[:, None]).sum(0)
            if hist.sum() <= 0: continue
            HS = np.vstack([hist] + [np.roll(hist, s) for s in SH])
            rows[k] = feats(HS, e, c, A)
    K = sorted(rows); E = E.loc[K].copy()
    for j, f in enumerate(('NODE', 'AHEAD', 'OUTVA', 'POCD')):
        M = np.vstack([rows[k][j] for k in K]); E[f] = M[:, 0]; E[f + '_P'] = list(M[:, 1:])
    E.to_pickle(SP + 'e671B.pkl')
    hyp = dict(NODE=-1, AHEAD=-1, POCD=-1)
    for setn, S in (('ALL', E), ('HV', E[E.hv])):
        print(f'\n=== B {setn} volume profile (60 sessions, 40 bins), better minus worse side')
        for f in ('NODE', 'AHEAD', 'OUTVA', 'POCD'):
            S = S.copy()
            if f == 'OUTVA':
                S['g'] = np.where(S.OUTVA == 1, 1.0, np.where(S.OUTVA == 0, 0.0, np.nan)); P = np.vstack(S.OUTVA_P.values)
                gp = np.where(P == 1, 1.0, np.where(P == 0, 0.0, np.nan))
            else:
                x = S[f] * hyp[f]; cut = x[S.split == 'train'].quantile([1 / 3, 2 / 3]).values
                S['g'] = np.where(x >= cut[1], 1.0, np.where(x <= cut[0], 0.0, np.nan))
                P = np.vstack(S[f + '_P'].values) * hyp[f]; tr = (S.split == 'train').values
                gp = np.full(P.shape, np.nan)
                for d in range(P.shape[1]):
                    cc = np.quantile(P[tr, d], [1 / 3, 2 / 3]); gp[:, d] = np.where(P[:, d] >= cc[1], 1.0, np.where(P[:, d] <= cc[0], 0.0, np.nan))
            s, _ = report(f, S, 'g'); report(f + ' REACH3', S, 'g', 'REACH3')
            te = (S.split == 'test').values; R = S.R.values
            pd_ = [np.nanmean(np.where(gp[te, d] == 1, R[te], np.nan)) - np.nanmean(np.where(gp[te, d] == 0, R[te], np.nan)) for d in range(gp.shape[1])]
            p95 = np.nanpercentile(pd_, 95); p5 = np.nanpercentile(pd_, 5)
            print(f'      placebo levels (100 shifted profiles) test spread mean {np.nanmean(pd_):+.2f}, 5-95% {p5:+.2f}..{p95:+.2f}; real {s[1][0]:+.2f} -> beats 95th: {s[1][0] > p95}; share of OUTVA=1 {np.mean(S.OUTVA == 1):.0%}' if f == 'OUTVA' else
                  f'      placebo levels (100 shifted profiles) test spread mean {np.nanmean(pd_):+.2f}, 5-95% {p5:+.2f}..{p95:+.2f}; real {s[1][0]:+.2f} -> beats 95th: {s[1][0] > p95}')
        S = E[E.hv] if setn == 'HV' else E

# ---------------------------------------------------------------- B2: overhead volume, no sign assumed, by subgroup (amendment)
if PART == 'B2':
    NB, W = 40, 60; rows = {}
    for tk, ev in E.groupby('tk'):
        q = RAW[tk].dropna(subset=['close']); ix = q.index; H, L, V, C = q.high.values, q.low.values, q.volume.astype(float).fillna(0).values, q.close.values
        dvol = (q.close * q.volume).rolling(20).median().values
        for k, r in ev.iterrows():
            if r.t not in ix: continue
            i = ix.get_loc(r.t)
            if i < W: continue
            h, l, v = H[i - W + 1:i + 1], L[i - W + 1:i + 1], V[i - W + 1:i + 1]; c = C[i]; A = r.atrp * c
            e = np.linspace(l.min(), h.max(), NB + 1); w = e[1] - e[0]
            if w <= 0: continue
            rg = np.where(h - l > 0, h - l, np.nan)
            ov = np.nan_to_num(np.clip(np.minimum(h[:, None], e[None, 1:]) - np.maximum(l[:, None], e[None, :-1]), 0, None) / rg[:, None])
            for j in np.where(np.isnan(rg))[0]: ov[j, min(int((h[j] - e[0]) / w), NB - 1)] = 1
            hist = (ov * v[:, None]).sum(0); tot = hist.sum()
            if tot <= 0: continue
            above = np.clip(e[1:] - np.maximum(e[:-1], c), 0, None) / w; near = np.clip(np.minimum(e[1:], c + 2 * A) - np.maximum(e[:-1], c), 0, None) / w
            rows[k] = dict(OVH=(hist * above).sum() / tot, AHEAD=(hist * near).sum() / tot, DV=dvol[i])
    E = E.join(pd.DataFrame.from_dict(rows, orient='index')).dropna(subset=['OVH'])
    SEC = json.load(open(SP + 'sectors667.json')); E['sector'] = E.tk.map(SEC)
    dq = E.loc[E.split == 'train', 'DV'].quantile([.2, .4, .6, .8]).values; E['Q'] = np.digitize(E.DV, dq) + 1
    bl = E.loc[E.split == 'train', 'BEARLEN'].median()
    E.to_pickle(SP + 'e671B2.pkl')
    groups = [('ALL', E.index == E.index), ('HV', E.hv), ('non-HV', ~E.hv), ('$vol Q1-2', E.Q <= 2), ('$vol Q3', E.Q == 3), ('$vol Q4-5', E.Q >= 4),
              ('Health Care', E.sector == 'Health Care'), ('Info Tech', E.sector == 'Information Technology'), ('rest sectors', ~E.sector.isin(['Health Care', 'Information Technology'])),
              (f'bear run > {bl:.0f}d', E.BEARLEN > bl), (f'bear run <= {bl:.0f}d', E.BEARLEN <= bl), ('below 200d avg', E.D200 < 0), ('above 200d avg', E.D200 >= 0)]
    print('OVH (share of 60d profile volume above the close) median', round(E.OVH.median(), 3), '| AHEAD (within +2 ATR) median', round(E.AHEAD.median(), 3))
    for f in ('OVH', 'AHEAD'):
        cut = E.loc[E.split == 'train', f].quantile([1 / 3, 2 / 3]).values
        E['g'] = np.where(E[f] >= cut[1], 1.0, np.where(E[f] <= cut[0], 0.0, np.nan))
        print(f'\n=== B2 {f}: MORE overhead (top tercile) minus LESS (bottom), sign not assumed; cuts {cut[0]:.3f}/{cut[1]:.3f}')
        for lab, m in groups:
            S = E[m]; s, _ = report(lab + ' R', S, 'g'); report(lab + ' REACH3', S, 'g', 'REACH3')
            if lab == 'ALL': continue
            it = []
            for part in ('train', 'test'):
                z = E[(E.split == part) & E.g.notna()]; s_ = np.asarray(m[z.index] if hasattr(m, 'loc') else m, dtype=float) if False else np.asarray(pd.Series(m, index=E.index)[z.index], dtype=float); gg = z.g.values
                X = sm.add_constant(np.column_stack([gg, s_, gg * s_])); mm = sm.OLS(z.R.values, X).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(z.mon)[0]}); it.append((mm.params[3], mm.tvalues[3]))
            ok = np.sign(s[0][0]) == np.sign(s[1][0]) and abs(s[1][1]) >= 3 and abs(it[1][1]) >= 2.5
            print(f'      interaction (subgroup x more-overhead) train {it[0][0]:+.2f} [t {it[0][1]:+.1f}] test {it[1][0]:+.2f} [t {it[1][1]:+.1f}]  COUNTS={ok}')

# ---------------------------------------------------------------- C: sector fit of the leads
if PART == 'C':
    FZ = json.load(open('xs/HOLDOUT_669_frozen.json')); cx = FZ['cox']
    E['lp'] = sum(((E[k] - cx['mu'][k]) / cx['sd'][k]) * b for k, b in zip(cx['cols'], cx['beta']))
    E['sess'] = [max(1, np.busday_count(a.date(), b.date())) for a, b in zip(E.t, E.exit)]
    SEC = json.load(open(SP + 'sectors667.json')); E['sector'] = E.tk.map(SEC).fillna('?')
    try: SIC = json.load(open(SP + 'sic671.json'))
    except FileNotFoundError: SIC = {}
    def sub(t):
        s = SIC.get(t, [None])[0]
        try: s = int(s)
        except (TypeError, ValueError): return None
        return 'biopharma' if 2833 <= s <= 2836 else 'semis' if s == 3674 else 'software' if 7370 <= s <= 7379 else None
    E['subind'] = E.tk.map(sub)
    rc = FZ['resmom_cuts']; xc = E.loc[E.split == 'train', 'XH'].quantile([1 / 3, 2 / 3]).values; lc = FZ['cox']['lp_cuts']
    E['gH1'] = np.where(E.RESMOM >= rc[1], 1.0, np.where(E.RESMOM <= rc[0], 0.0, np.nan))
    E['gH2'] = np.where(E.hv & (E.PRET20 < FZ['hv_loser_pret20_median']), np.where(E.ID20 <= -0.10, 1.0, np.where(E.ID20 >= 0, 0.0, np.nan)), np.nan)
    E['gH3'] = np.where(E.lp <= lc[0], 1.0, np.where(E.lp >= lc[1], 0.0, np.nan)); E['R100ud'] = E.R / E.sess * 100
    E['gXH'] = np.where(E.XH >= xc[1], 1.0, np.where(E.XH <= xc[0], 0.0, np.nan))
    print('sector counts (flips):', E.sector.value_counts().to_dict()); print('sub-industry counts:', E.subind.value_counts().to_dict())
    L = [('H1 RESMOM top-bottom, R', 'gH1', 'R', None), ('H2 continuous-discrete loser (HV), R', 'gH2', 'R', None),
         ('H3 long-short predicted hold, R/100ud', 'gH3', 'R100ud', 'sess'), ('XH top-bottom, R', 'gXH', 'R', None), ('XH top-bottom, REACH3', 'gXH', 'REACH3', None)]
    for name, g, y, w in L:
        print(f'\n=== C {name}')
        for lab, m in (('ALL', E.index == E.index), ('Health Care', E.sector == 'Health Care'), ('Info Tech', E.sector == 'Information Technology'),
                       ('rest', ~E.sector.isin(['Health Care', 'Information Technology'])), ('biopharma (SIC)', E.subind == 'biopharma'), ('semis (SIC)', E.subind == 'semis'), ('software (SIC)', E.subind == 'software')):
            report(lab, E[m], g, y, w)
        for sec in ('Health Care', 'Information Technology'):
            out = []
            for part in ('train', 'test'):
                z = E[(E.split == part) & E[g].notna()]; s_ = (z.sector == sec).astype(float).values; gg = z[g].values
                X = sm.add_constant(np.column_stack([gg, s_, gg * s_]))
                mm = (sm.WLS(z[y].values, X, weights=z[w].values) if w else sm.OLS(z[y].values, X)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(z.mon)[0]})
                out.append((mm.params[3], mm.tvalues[3]))
            print(f'  interaction lead x {sec:24s} train {out[0][0]:+.2f} [t {out[0][1]:+.1f}] | test {out[1][0]:+.2f} [t {out[1][1]:+.1f}]  PASS={np.sign(out[0][0]) == np.sign(out[1][0]) and abs(out[1][1]) >= 3}')

# ---------------------------------------------------------------- D: liquidity buckets and cost
if PART == 'D':
    dv, ar, mae = {}, {}, {}
    for tk, ev in E.groupby('tk'):
        q = RAW[tk].dropna(subset=['close']); ix = q.index; dvol = (q.close * q.volume).rolling(20).median().values
        lc, lh, ll = np.log(q.close.values), np.log(q.high.values), np.log(q.low.values); eta = (lh + ll) / 2
        s2 = 4 * (lc[:-1] - eta[:-1]) * (lc[:-1] - eta[1:])                 # pair (t, t+1) stored at t
        s2c = pd.Series(np.append(s2, np.nan)).rolling(60, min_periods=40).mean().shift(1).values   # pairs ending at or before i
        op, lo = q.open.values, q.low.values
        for k, r in ev.iterrows():
            if r.t not in ix: continue
            i = ix.get_loc(r.t); dv[k] = dvol[i]; ar[k] = np.sqrt(max(s2c[i], 0)) if s2c[i] == s2c[i] else np.nan
            x = ix.searchsorted(r.exit)
            if i + 1 < len(ix) and x > i + 1: mae[k] = (lo[i + 1:x].min() / op[i + 1] - 1) / r.atrp
    E['DV'] = pd.Series(dv); E['AR'] = pd.Series(ar).clip(lower=0.0002); E['MAE'] = pd.Series(mae)
    cut = E.loc[E.split == 'train', 'DV'].quantile([.2, .4, .6, .8]).values
    E['Q'] = np.digitize(E.DV, cut) + 1; E.loc[E.DV.isna(), 'Q'] = np.nan
    E['Rg'] = E.R + 0.0008 / E.atrp; E['Rn'] = E.Rg - (E.AR + 0.001) / E.atrp
    E.to_pickle(SP + 'e671D.pkl')
    print('$vol quintile cuts (train, $M):', [f'{c/1e6:.1f}' for c in cut])
    for setn, S in (('ALL', E), ('HV', E[E.hv])):
        print(f'\n=== D {setn}: by 20d median $vol quintile (1 = least liquid)')
        for qn in (1, 2, 3, 4, 5):
            z = S[S.Q == qn]
            if len(z) < 20: continue
            line = f'  Q{qn} n {len(z):5d} AR spread med {z.AR.median()*1e4:5.0f}bp, cost/ATR {((z.AR + 0.001) / z.atrp).median():.2f} | '
            for part in ('train', 'test'):
                y = z[z.split == part]
                line += f"{part} gross {y.Rg.mean():+.2f} net {y.Rn.mean():+.2f} win {np.mean(y.Rn > 0):.0%} reach3 {y.REACH3.mean():.0%} MAE {y.MAE.mean():+.2f} | "
            line += 'eras net ' + ' '.join(f"{z[f(z.t.dt.year)].Rn.mean():+.2f}" for _, f in ERAS)
            print(line)
    # 20-slot RAND book restricted by liquidity (670 engine)
    OP = pd.DataFrame({t: RAW[t].open for t in E.tk.unique()}); CLp = pd.DataFrame({t: RAW[t].close for t in E.tk.unique()}); idx = CLp.index.sort_values(); OP, CLp = OP.reindex(idx), CLp.reindex(idx)
    E['ent'] = [idx[min(idx.searchsorted(d) + 1, len(idx) - 1)] for d in E.t.dt.normalize()]
    tks, exits, ent = E.tk.values, E.exit.values, E.ent.values
    def book(order, allowed, cost=0.001, w0=0.05, slots=20):
        byent = {}
        for k in np.where(allowed)[0]: byent.setdefault(pd.Timestamp(ent[k]), []).append(k)
        cash, pos, eq = 1.0, {}, []
        for d in idx[idx >= '2017-06-01']:
            for k in list(pos):
                p = pos[k]; c = CLp.at[d, p['tk']]
                if pd.Timestamp(exits[k]) == d: o = OP.at[d, p['tk']]; cash += p['v'] * (o / p['last']) * (1 - cost); del pos[k]; continue
                if c == c: p['v'] *= c / p['last']; p['last'] = c
            V = cash + sum(p['v'] for p in pos.values()); cand = byent.get(d, [])
            if cand:
                free = slots - len(pos)
                for k in sorted(cand, key=lambda k: order[k])[:max(free, 0)]:
                    o = OP.at[d, tks[k]]
                    if not o == o or o <= 0: continue
                    w = min(w0, 1.0 - sum(p['v'] for p in pos.values()) / V)
                    if w <= 0: break
                    v = V * w; cash -= v; c = CLp.at[d, tks[k]]; pos[k] = dict(tk=tks[k], v=v * (1 - cost) * (c / o if c == c else 1), last=c if c == c else o)
            eq.append((d, cash + sum(p['v'] for p in pos.values())))
        return pd.Series(dict(eq))
    def st(s):
        out = {}; ix = s.index
        for lab, sel in (('train', (ix.year >= 2019) & (ix.year <= 2021)), ('test', ~((ix.year >= 2019) & (ix.year <= 2021))), ('18', ix.year <= 2018), ('19-21', (ix.year >= 2019) & (ix.year <= 2021)), ('22-23', (ix.year >= 2022) & (ix.year <= 2023)), ('24-26', ix.year >= 2024)):
            r = s.pct_change().fillna(0)[sel]; e = (1 + r).cumprod(); out[lab] = ((e.iloc[-1] ** (252 / len(r)) - 1) * 100, (e / e.cummax() - 1).min() * 100, r.mean() / r.std() * np.sqrt(252))
        return out
    print('\n=== D 20-slot RAND book (20 seeds, 10bp/side), by allowed liquidity')
    for lab, al in (('all flips', np.ones(len(E), bool)), ('top 3 $vol quintiles', (E.Q >= 3).values), ('top 2 $vol quintiles', (E.Q >= 4).values), ('bottom 2 quintiles', (E.Q <= 2).values)):
        RR = []
        for sd in range(20):
            o = np.random.default_rng(sd).random(len(E)); RR.append(st(book(o, al)))
        m = {k: tuple(np.mean([r[k][j] for r in RR]) for j in range(3)) for k in RR[0]}
        print(f'  {lab:22s} ' + ' | '.join(f"{k} CAGR {v[0]:+.1f}% DD {v[1]:.0f}% Sh {v[2]:.2f}" for k, v in m.items()) + f" | test Sh seed range {min(r['test'][2] for r in RR):.2f}..{max(r['test'][2] for r in RR):.2f}")

# ---------------------------------------------------------------- E: out-of-universe payoff shape
if PART == 'E':
    O = pd.read_pickle(SP + 'oou671.pkl'); rng = np.random.default_rng(671); rows = []
    for tk, (cls, q) in O.items():
        q = q[q.index.dayofweek < 5].dropna(subset=['open', 'high', 'low', 'close']); q = q[(q.high >= q.low) & (q.close > 0) & (q.open > 0)]
        if len(q) < 400: continue
        reg, lv, atr, _ = run_state_machine(q[['high', 'low', 'close']]); reg, atr = np.asarray(reg), np.asarray(atr)
        op, cl, ix, n = q.open.values, q.close.values, q.index, len(q); cost = 0.0002 if cls == 'FUTURES' else 0.0004
        atrp = atr / cl
        for side in (1, -1):
            for i in np.where((reg[1:] == side) & (reg[:-1] != side))[0] + 1:
                if i < 60 or i + 2 >= n or not atrp[i] > 0: continue
                x = None
                for j in range(i + 1, n):
                    if reg[j] != side: x = j + 1 if j + 1 < n else None; break
                if x is None: continue
                e = i + 1; h = x - e
                if h < 1: continue
                R = (side * (op[x] / op[e] - 1) - 2 * cost) / atrp[i]
                cand = rng.integers(61, n - h - 1, size=20); pr = [(side * (op[c + h] / op[c] - 1) - 2 * cost) / atrp[c - 1] for c in cand if atrp[c - 1] > 0]
                rows.append(dict(tk=tk, cls=cls, side=side, t=ix[i], R=float(np.clip(R, -30, 60)), PR=float(np.mean(np.clip(pr, -30, 60))), hold=h))
    T = pd.DataFrame(rows); T['mon'] = T.t.dt.to_period('M').astype(str); y = T.t.dt.year
    T['split'] = np.where((y >= 2019) & (y <= 2021), 'train', 'test'); T['D'] = T.R - T.PR
    T.to_pickle(SP + 'e671E.pkl')
    def ct(v, mon):
        m = sm.OLS(v, np.ones(len(v))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(mon)[0]}); return m.params[0], m.tvalues[0]
    print('=== E out-of-universe daily vector flips: per class x side')
    for cls in ['ETF_SECTOR', 'ETF_COUNTRY', 'ETF_MACRO', 'FUTURES', 'INTL_INDEX', 'INTL_STOCK']:
        for side in (1, -1):
            z = T[(T.cls == cls) & (T.side == side)]
            if len(z) < 30: continue
            srt = np.sort(z.R.values)[::-1]; top = srt[:max(1, len(srt) // 10)].sum() / srt.sum() if srt.sum() > 0 else np.nan
            out = f"  {cls:11s} {'LONG ' if side == 1 else 'SHORT'} n {len(z):5d} names {z.tk.nunique():3d} win {np.mean(z.R > 0):.0%} meanR {z.R.mean():+.2f} medR {z.R.median():+.2f} top10%share {top:5.0%} placeboR {z.PR.mean():+.2f} | "
            ok = []
            for part in ('train', 'test'):
                w = z[z.split == part]; d, t = ct(w.D.values, w.mon.values); ok.append((d, t)); out += f"{part} R {w.R.mean():+.2f} flip-placebo {d:+.2f} [t {t:+.1f}] | "
            out += 'eras flip-placebo ' + ' '.join(f"{z[f(z.t.dt.year)].D.mean():+.2f}" for _, f in ERAS)
            out += f" | PASS={ok[0][0] > 0 and ok[1][0] > 0 and ok[1][1] >= 2}"
            print(out)
    print('\n  reference, the US stock panel (e669, long only): n', len(E), f'win {np.mean(E.R > 0):.0%} meanR {E.R.mean():+.2f} medR {E.R.median():+.2f}')

# ---------------------------------------------------------------- F: R&D level (vol-controlled) and abnormal R&D increase
if PART == 'F':
    import yfinance as yf
    SEC = json.load(open(SP + 'sectors667.json')); E['sector'] = E.tk.map(SEC)
    D = pd.read_pickle(SP + 'sec671.pkl'); D['filed'] = pd.to_datetime(D.filed, errors='coerce'); D['end'] = pd.to_datetime(D.end, errors='coerce'); D['start'] = pd.to_datetime(D.start, errors='coerce')
    rd = D[D.tag.str.startswith('ResearchAndDevelopment') & D.form.isin(['10-K', '10-K/A', '20-F', '40-F']) & ((D.end - D.start).dt.days.between(330, 400))].copy()
    rd['pri'] = (rd.tag != 'ResearchAndDevelopmentExpense').astype(int)
    rd = rd.sort_values(['tk', 'end', 'pri', 'filed']).drop_duplicates(['tk', 'end'])        # first filing of each fiscal year (point in time)
    assets = D[(D.tag == 'Assets')].sort_values('filed').drop_duplicates(['tk', 'end'])[['tk', 'end', 'val']].rename(columns={'val': 'assets'})
    rd = rd.merge(assets, on=['tk', 'end'], how='left')
    rd = rd.sort_values(['tk', 'end']); rd['rd_a'] = rd.val / rd.assets
    rd['g_rd'] = rd.groupby('tk').val.pct_change(); rd['g_rda'] = rd.groupby('tk').rd_a.pct_change()
    rd['prev_gap'] = rd.groupby('tk').end.diff().dt.days
    rd['EMS'] = ((rd.rd_a >= 0.05) & (rd.g_rd >= 0.05) & (rd.g_rda >= 0.05) & rd.prev_gap.between(330, 400)).astype(float)
    sh = D[D.tag.isin(['EntityCommonStockSharesOutstanding', 'CommonStockSharesOutstanding'])].copy(); sh['pri'] = (sh.tag != 'EntityCommonStockSharesOutstanding').astype(int)
    sh = sh.sort_values(['tk', 'filed', 'pri']).dropna(subset=['filed'])
    names = sorted(set(rd.tk) & set(E.tk))
    print('R&D names with 10-K R&D:', len(names), 'of', E[E.sector.isin(['Health Care', 'Information Technology'])].tk.nunique())
    spl = yf.download(names, start='2016-01-01', end='2026-12-09', actions=True, auto_adjust=True, progress=False, group_by='ticker', threads=True)
    rows = {}
    for tk in names:
        try: s = spl[tk]['Stock Splits'].replace(0, np.nan).dropna()
        except Exception: s = pd.Series(dtype=float)
        s.index = pd.to_datetime(s.index).tz_localize(None) if getattr(s.index, 'tz', None) else pd.to_datetime(s.index)
        R_ = rd[rd.tk == tk]; S_ = sh[sh.tk == tk]; q = RAW[tk]
        for k, r in E[E.tk == tk].iterrows():
            a = R_[(R_.filed < r.t) & (R_.end > r.t - pd.Timedelta(days=730))]
            if not len(a): continue
            a = a.iloc[-1]; b = S_[S_.filed < r.t]
            if not len(b): continue
            shares = b.val.iloc[-1]; sh_date = b.filed.iloc[-1]
            fac = s[(s.index > r.t)].prod() if len(s) else 1.0                         # splits after t: adjusted close understates the then-price
            fac_sh = s[(s.index > sh_date) & (s.index <= r.t)].prod() if len(s) else 1.0  # splits between share count date and t
            px = q.close.get(r.t, np.nan) * fac
            me = shares * fac_sh * px
            rows[k] = dict(RDME=a.val / me if me > 0 else np.nan, RDA=a.rd_a, EMS=a.EMS if (r.t - a.filed).days <= 365 else 0.0)
    F = pd.DataFrame.from_dict(rows, orient='index'); E = E.join(F)
    dd = {}
    for tk, ev in E[E.RDME.notna()].groupby('tk'):
        q = RAW[tk].dropna(subset=['close']); ix = q.index; op, lo = q.open.values, q.low.values
        for k, r in ev.iterrows():
            i = ix.get_loc(r.t); x = ix.searchsorted(r.exit)
            if i + 1 < len(ix) and x > i + 1: dd[k] = (lo[i + 1:x].min() / op[i + 1] - 1) / r.atrp
    E['MAE'] = pd.Series(dd); E.to_pickle(SP + 'e671F.pkl')
    for sec in ('Health Care', 'Information Technology'):
        S = E[(E.sector == sec) & E.RDME.notna()].copy(); S = S[S.RDME.between(0, 5)]
        cut = S.loc[S.split == 'train', 'RDME'].quantile([1 / 3, 2 / 3]).values
        S['g'] = np.where(S.RDME >= cut[1], 1.0, np.where(S.RDME <= cut[0], 0.0, np.nan))
        print(f'\n=== F {sec}: R&D/ME top vs bottom tercile (train cuts {cut[0]:.3f} / {cut[1]:.3f}), flips with R&D {len(S)}, names {S.tk.nunique()}')
        report('RDME R', S, 'g'); report('RDME REACH3', S, 'g', 'REACH3')
        for part in ('train', 'test'):
            z = S[(S.split == part) & S.g.notna()].dropna(subset=['XH'])
            X = pd.get_dummies(z.era, prefix='e', drop_first=True, dtype=float); X['g'] = z.g; X['logATRP'] = np.log(z.atrp); X['XH'] = z.XH; X = sm.add_constant(X)
            for y in ('R', 'REACH3'):
                m = sm.OLS(z[y].astype(float).values, X.values).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(z.mon)[0]}); j = list(X.columns).index('g')
                print(f'    {part} {y} RDME top-bottom controlling log ATRP + XH + era FE: {m.params[j]:+.2f} [t {m.tvalues[j]:+.1f}] n {len(z)}')
        g = S.copy(); g['gE'] = g.EMS
        print(f'  abnormal R&D increase (EMS) flips {int(g.gE.sum())} of {len(g)}')
        report('EMS increase vs other R&D flips, R', g, 'gE'); report('EMS increase, REACH3', g, 'gE', 'REACH3')
        for lab, m in (('top RDME', S.g == 1), ('bottom RDME', S.g == 0), ('EMS', g.gE == 1), ('all R&D flips', S.index == S.index)):
            z = S[m]; print(f'    {lab:14s} n {len(z):5d} mean R {z.R.mean():+.2f} mean MAE {z.MAE.mean():+.2f} R per unit MAE {z.R.mean() / abs(z.MAE.mean()):+.2f} | test R {z[z.split == "test"].R.mean():+.2f}')

# ---------------------------------------------------------------- E2 (post-hoc reference, not a test): the E placebo applied to the US panel flips
if PART == 'E2':
    RAW = pd.read_pickle(SP + 'daily660.pkl'); rng = np.random.default_rng(671); out = []
    for tk, ev in E.groupby('tk'):
        q = RAW[tk].dropna(subset=['open', 'high', 'low', 'close']); q.index = pd.to_datetime(q.index); ix = q.index; op = q.open.values; cl = q.close.values; n = len(q)
        tr = np.maximum(q.high - q.low, np.maximum((q.high - q.close.shift()).abs(), (q.low - q.close.shift()).abs())); atrp = (tr.ewm(alpha=1 / 14, adjust=False).mean() / q.close).values
        for k, r in ev.iterrows():
            if r.t not in ix: continue
            i = ix.get_loc(r.t); e = i + 1; x = ix.searchsorted(r.exit); h = x - e
            if h < 1 or n - h - 2 <= 61: continue
            cand = rng.integers(61, n - h - 1, size=20); pr = [((op[c + h] / op[c] - 1) - 0.0008) / atrp[c - 1] for c in cand if atrp[c - 1] > 0]
            out.append(dict(k=k, PR=float(np.mean(np.clip(pr, -30, 60)))))
    P = pd.DataFrame(out).set_index('k'); Z = E.join(P, how='inner'); Z['D'] = Z.R - Z.PR
    for setn, S in (('ALL', Z), ('HV', Z[Z.hv])):
        line = f'  US {setn} LONG n {len(S)} meanR {S.R.mean():+.2f} placeboR {S.PR.mean():+.2f} | '
        for part in ('train', 'test'):
            w = S[S.split == part]; m = sm.OLS(w.D.values, np.ones(len(w))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(w.mon)[0]})
            line += f'{part} flip-placebo {m.params[0]:+.2f} [t {m.tvalues[0]:+.1f}] | '
        print(line + 'eras ' + ' '.join(f"{S[f(S.t.dt.year)].D.mean():+.2f}" for _, f in ERAS))

# ---------------------------------------------------------------- E3 (check of E/E2 normalization): same placebo in raw % return and in R with ONE ATRP (the flip's) for both
if PART == 'E3':
    rng = np.random.default_rng(671); rows = []
    O = pd.read_pickle(SP + 'oou671.pkl'); RAW = pd.read_pickle(SP + 'daily660.pkl')
    srcs = [(tk, cls, q) for tk, (cls, q) in O.items()] + [(tk, 'US_PANEL', RAW[tk]) for tk in E.tk.unique()]
    for tk, cls, q in srcs:
        q = q.dropna(subset=['open', 'high', 'low', 'close']); q.index = pd.to_datetime(q.index); q = q[(q.index.dayofweek < 5) & (q.high >= q.low) & (q.close > 0) & (q.open > 0)]
        if len(q) < 400: continue
        reg, lv, atr, _ = run_state_machine(q[['high', 'low', 'close']]); reg, atr = np.asarray(reg), np.asarray(atr)
        op, cl, ix, n = q.open.values, q.close.values, q.index, len(q); cost = 0.0002 if cls == 'FUTURES' else 0.0004; atrp = atr / cl
        sides = (1,) if cls == 'US_PANEL' else (1, -1)
        for side in sides:
            for i in np.where((reg[1:] == side) & (reg[:-1] != side))[0] + 1:
                if i < 60 or i + 2 >= n or not atrp[i] > 0: continue
                x = None
                for j in range(i + 1, n):
                    if reg[j] != side: x = j + 1 if j + 1 < n else None; break
                if x is None: continue
                e = i + 1; h = x - e
                if h < 1 or n - h - 1 <= 62: continue
                ret = side * (op[x] / op[e] - 1) - 2 * cost; cand = rng.integers(61, n - h - 1, size=20)
                pret = np.mean([side * (op[c + h] / op[c] - 1) - 2 * cost for c in cand])
                rows.append(dict(cls=cls, side=side, t=ix[i], ret=ret, pret=pret, atrp=atrp[i], atrp_p=np.mean([atrp[c - 1] for c in cand])))
    T = pd.DataFrame(rows); T['mon'] = T.t.dt.to_period('M').astype(str); y = T.t.dt.year; T['split'] = np.where((y >= 2019) & (y <= 2021), 'train', 'test')
    T['Dp'] = (T.ret - T.pret).clip(-3, 3); T['Dr'] = ((T.ret - T.pret) / T.atrp).clip(-60, 60)
    print('ATRP at flip vs at placebo entries (median):'); print(T.groupby(['cls', 'side'])[['atrp', 'atrp_p']].median().round(4).to_string())
    for (cls, side), z in T.groupby(['cls', 'side']):
        line = f"  {cls:11s} {'LONG ' if side == 1 else 'SHORT'} n {len(z):5d} | "
        for part in ('train', 'test'):
            w = z[z.split == part]
            for col, lab in (('Dp', '% pts'), ('Dr', 'R (flip ATRP for both)')):
                m = sm.OLS(w[col].values, np.ones(len(w))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(w.mon)[0]})
                line += f"{part} flip-placebo {m.params[0] * (100 if col == 'Dp' else 1):+.2f} {lab} [t {m.tvalues[0]:+.1f}] "
            line += '| '
        print(line)
