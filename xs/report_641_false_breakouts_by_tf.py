"""Report 641 (Dec 6 2026, Rey: 'test out 15 min false breakouts vs other time frames'). DECLARED BEFORE RESULTS.
False breakout = a bar that breaks the prior 20-bar extreme of its own timeframe and closes back inside the range in the same bar (wick rejection). UPTHRUST (short): high > prior 20-bar high and close < that high. SPRING (long): low < prior 20-bar low and close > that low. Timeframes 5m, 15m, 1h, 4h, 1D built from the same RTH 5m series (33 names, 2018-2026, as in 636-639), so only the timeframe differs.
Mechanism: stops/liquidity beyond a prior extreme get run, the break finds no follow-through (no acceptance), and the position that chased it is trapped, so price mean-reverts away from the broken level. Higher TFs should carry more weight (more participants, more trapped size) but fire less often; 5m is mostly noise after costs.
Outcome (ATR-scaled, no time exit, resolved by price): enter next bar open; target = +2 ATR (high touch) vs stop = -1 ATR (close beyond), same-bar both = stop; ATR = the TF's vector ATR at the signal bar; unresolved at data end dropped; net of 3bp round trip. NULL = identical outcome from a random 3% of all bars of that TF/name/direction (so geometry and costs cancel). Report per TF and direction: n, P(target) vs null, mean net bp vs null, lift, month-clustered t of (events - null) mean difference, by era 18 | 19-21 | 22-23 | 24-26. Secondary cut: HTF-aligned (SPRING when next-higher TF bull, UPTHRUST when next-higher TF bear; not for 1D). In-sample, nothing fitted; PASS for a TF = same-sign positive lift in every era and |t|>=2."""
import os, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
exec(open('xs/report_636_ladder_promotion.py').read().split("if __name__")[0])
COST = 0.0003; N = 20; TFS = ['5m', '15m', '1h', '4h', '1D']; HI = {'5m': '15m', '15m': '1h', '1h': '4h', '4h': '1D'}
def outcome(op, hi, lo, cl, i, a, d):
    if i + 1 >= len(op): return None
    e = op[i + 1]; t = e + d * 2 * a; s = e - d * a; n = len(op)
    for j in range(i + 1, n):
        if (d == 1 and cl[j] <= s) or (d == -1 and cl[j] >= s): return (cl[j] / e - 1) * d, 0
        if (d == 1 and hi[j] >= t) or (d == -1 and lo[j] <= t): return 2 * a / e, 1
    return None
def run(tk, R, rng):
    rows = []
    for tf in TFS:
        B = R[tf]; op = B.open.values; hi = B.high.values; lo = B.low.values; cl = B.close.values; a = B.a.values; st = B.start.values; n = len(B)
        H20 = pd.Series(hi).rolling(N).max().shift(1).values; L20 = pd.Series(lo).rolling(N).min().shift(1).values
        up = np.where((hi > H20) & (cl < H20))[0]; sp = np.where((lo < L20) & (cl > L20))[0]
        if tf in HI: H = R[HI[tf]]; he = H.end.values; rh = H.reg.values; ends = B.end.values
        def hreg(i):
            j = np.searchsorted(he, ends[i], side='right') - 1; return rh[j] if j >= 30 else np.nan
        for kind, idx, d in (('SPRING', sp, 1), ('UPTHRUST', up, -1)):
            for i in idx:
                if i < N + 5 or a[i] <= 0: continue
                o = outcome(op, hi, lo, cl, i, a[i], d)
                if o: rows.append((tk, tf, kind, 0, pd.Timestamp(st[i]), o[0] - COST, o[1], hreg(i) if tf in HI else np.nan))
            pool = np.arange(N + 5, n - 2); samp = rng.choice(pool, size=max(1, int(len(pool) * .03)), replace=False)
            for i in samp:
                if a[i] <= 0: continue
                o = outcome(op, hi, lo, cl, i, a[i], d)
                if o: rows.append((tk, tf, kind, 1, pd.Timestamp(st[i]), o[0] - COST, o[1], hreg(i) if tf in HI else np.nan))
    return rows
if __name__ == '__main__':
    rng = np.random.RandomState(0); names = sorted(f[:-8] for f in os.listdir(SP + 'lse_5m') if f.endswith('.parquet')); rows = []
    for tk in names:
        try: rows += run(tk, frames(tk), rng)
        except Exception as e: print('skip', tk, e)
        print(tk, len(rows), flush=True)
    E = pd.DataFrame(rows, columns=['tk', 'tf', 'kind', 'null', 't', 'ret', 'win', 'hreg']); E.to_pickle(SP + 'e641.pkl'); yr = E.t.dt.year; E['era'] = np.select([yr <= 2018, yr <= 2021, yr <= 2023], ['18', '19-21', '22-23'], '24-26'); E['mon'] = E.t.dt.to_period('M')
    def tcl(A, B):
        dd = pd.concat([A.assign(s=1), B.assign(s=-1)]); g = dd.groupby('mon').apply(lambda x: pd.Series(dict(n1=(x.s == 1).sum(), n0=(x.s == -1).sum(), s1=x.ret[x.s == 1].sum(), s0=x.ret[x.s == -1].sum()))); m1, m0 = A.ret.mean(), B.ret.mean()
        se = np.sqrt((((g.s1 - g.n1 * m1) / len(A) - (g.s0 - g.n0 * m0) / len(B)) ** 2).sum()); return (m1 - m0) / se if se > 0 and len(A) > 30 and len(B) > 30 else np.nan
    for kind in ('SPRING', 'UPTHRUST'):
        print(f'\n##### {kind} ({"long" if kind == "SPRING" else "short"}): +2 ATR before -1 ATR close, net of 3bp. events vs null (random 3% of bars)')
        print(f'{"TF":4s} {"n":>6s} {"P(tgt)":>7s} {"null":>6s} {"net bp":>8s} {"null bp":>8s} {"lift bp":>8s} {"t":>5s} | lift bp by era 18 | 19-21 | 22-23 | 24-26 | HTF-aligned n / lift bp [t]')
        for tf in TFS:
            S = E[(E.tf == tf) & (E.kind == kind)]; A = S[S['null'] == 0]; B = S[S['null'] == 1]
            if len(A) < 30: print(f'{tf:4s} too few ({len(A)})'); continue
            es = ' | '.join(f'{(A[A.era==e].ret.mean()-B[B.era==e].ret.mean())*1e4:+7.1f} ({int((A.era==e).sum())})' if (A.era == e).sum() >= 20 else '    --' for e in ('18', '19-21', '22-23', '24-26'))
            if tf in HI:
                want = 1 if kind == 'SPRING' else -1; Aa = A[A.hreg == want]; Ba = B[B.hreg == want]; al = f'{len(Aa)} / {(Aa.ret.mean()-Ba.ret.mean())*1e4:+.1f} [{tcl(Aa, Ba):+.1f}]' if len(Aa) >= 30 and len(Ba) >= 30 else '--'
            else: al = 'n/a'
            print(f'{tf:4s} {len(A):6d} {A.win.mean()*100:6.1f}% {B.win.mean()*100:5.1f}% {A.ret.mean()*1e4:+8.1f} {B.ret.mean()*1e4:+8.1f} {(A.ret.mean()-B.ret.mean())*1e4:+8.1f} {tcl(A, B):+5.1f} | {es} | {al}')
