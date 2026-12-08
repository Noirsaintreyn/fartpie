"""Report 653 (declared in IDEOLOGY.md 653)."""
import glob, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
exec(open('xs/report_636_ladder_promotion.py').read().split("\nif __name__ == '__main__':")[0])
names = sorted(os.path.basename(f)[:-8] for f in glob.glob(SP + 'lse_5m/*.parquet')); C = 0.0003
def exit_at(reg, opn, i, side):
    nz = np.where(reg[i + 1:] != side)[0]
    if not len(nz): return None
    j = i + 1 + nz[0]; return j + 1 if j + 1 < len(reg) else None
rows = []
for tk in names:
    R = frames(tk); F, H, H4, D = R['15m'], R['1h'], R['4h'], R['1D']
    dap = pd.Series((D.a / D.close).values, index=pd.to_datetime(D.start).dt.normalize()).shift(1)
    fr, fo, fe, fs = F.reg.values, F.open.values, F.end.values, F.start.values
    hr, ho, he = H.reg.values, H.open.values, H.end.values
    e1 = H.close.ewm(span=21, adjust=False).mean().values; e4 = H4.close.ewm(span=21, adjust=False).mean().values; h4e = H4.end.values
    fl = np.r_[0, (fr[1:] != fr[:-1]).astype(int)]; cf = np.cumsum(fl)
    for side in (1, -1):
        for i in np.where((fr[1:] == side) & (fr[:-1] != side))[0] + 1:
            if i < 60 or i + 2 >= len(fr): continue
            x = exit_at(fr, fo, i, side)
            if x is None: continue
            d0 = pd.Timestamp(fs[i]).normalize(); ap = dap.get(d0, np.nan)
            if not ap == ap or ap <= 0: continue
            r15 = (side * (fo[x] / fo[i + 1] - 1) - 2 * C) / ap
            whip = (cf[i - 1] - cf[i - 27]) >= 2
            T = fe[i]; jh = np.searchsorted(he, T, side='right') - 1
            if jh < 30: continue
            alt = np.nan; kind = None
            if hr[jh] == side:
                k = exit_at(hr, ho, jh, side)
                if k is not None: alt = (side * (ho[k] / fo[i + 1] - 1) - 2 * C) / ap; kind = 'ride'
            else:
                cand = [k for k in range(jh + 1, min(jh + 15, len(hr) - 1)) if hr[k] == side and hr[k - 1] != side]
                if cand:
                    k = cand[0]; xx = exit_at(hr, ho, k, side)
                    if xx is not None: alt = (side * (ho[xx] / ho[k + 1] - 1) - 2 * C) / ap; kind = 'flip'
                else: alt = 0.0; kind = 'none'
            j4 = np.searchsorted(h4e, T, side='right') - 1
            ema = int(side * (H.close.values[jh] - e1[jh]) > 0) + (int(side * (H4.close.values[j4] - e4[j4]) > 0) if j4 >= 21 else 0)
            rows.append(dict(tk=tk, t=pd.Timestamp(fs[i]), side=side, r15=r15, alt=alt, kind=kind, whip=whip, ema=ema))
    print(tk, len(rows), flush=True)
E = pd.DataFrame(rows).dropna(subset=['alt']); yr = E.t.dt.year; E['split'] = np.where((yr >= 2019) & (yr <= 2021), 'train', 'test'); E['mon'] = E.t.dt.to_period('M'); E['era'] = np.select([yr <= 2018, yr <= 2021, yr <= 2023], ['18', '19-21', '22-23'], '24-26')
E.to_pickle(SP + 'e653.pkl')
def tdiff(A, B, c='r15'):
    m1, m0 = A[c].mean(), B[c].mean(); g = pd.concat([A.assign(s=1), B.assign(s=-1)]).groupby('mon').apply(lambda x: pd.Series(dict(sa=(x[c][x.s == 1] - m1).sum(), sb=(x[c][x.s == -1] - m0).sum())))
    se = np.sqrt(((g.sa / len(A) - g.sb / len(B)) ** 2).sum()); return (m1 - m0) / se if se > 0 else np.nan
def tone(z, c):
    m = z[c].mean(); g = z.groupby('mon')[c].apply(lambda s: (s - m).sum()); se = np.sqrt((g ** 2).sum()) / len(z); return m / se if se > 0 else np.nan
E['dif'] = E.alt - E.r15
print(f'\n15m flips {len(E)}: WHIP share {E.whip.mean()*100:.0f}%; alt kind: ' + ', '.join(f'{k} {v*100:.0f}%' for k, v in E.kind.value_counts(normalize=True).items()))
for nm, sd in (('LONG', 1), ('SHORT', -1)):
    S = E[E.side == sd]
    print(f'\n=== {nm}')
    print('  base 15m R train | test: ' + ' | '.join(f"{S[S.split==sp].r15.mean():+.3f}" for sp in ('train', 'test')))
    print('  C1 WHIP minus CLEAN (15m R): ' + ' | '.join(f"{sp} {S[(S.split==sp)&S.whip].r15.mean():+.3f} vs {S[(S.split==sp)&~S.whip].r15.mean():+.3f} diff {S[(S.split==sp)&S.whip].r15.mean()-S[(S.split==sp)&~S.whip].r15.mean():+.3f} [t {tdiff(S[(S.split==sp)&S.whip], S[(S.split==sp)&~S.whip]):+.1f}]" for sp in ('train', 'test'))
          + '   era ' + ' '.join(f"{e} {S[(S.era==e)&S.whip].r15.mean()-S[(S.era==e)&~S.whip].r15.mean():+.3f}" for e in ('18', '19-21', '22-23', '24-26')))
    for w, lab in ((True, 'WHIP'), (False, 'CLEAN')):
        out = []
        for sp in ('train', 'test'):
            z = S[(S.split == sp) & (S.whip == w)]; out.append(f"{sp} 15m {z.r15.mean():+.3f} 1h-alt {z.alt.mean():+.3f} diff {z.dif.mean():+.3f} [t {tone(z, 'dif'):+.1f}] n {len(z)}")
        print(f'  C2 {lab:5s}: ' + ' | '.join(out) + '   era diff ' + ' '.join(f"{e} {S[(S.era==e)&(S.whip==w)].dif.mean():+.3f}" for e in ('18', '19-21', '22-23', '24-26')))
    out = []
    for sp in ('train', 'test'):
        z = S[S.split == sp]; A = z[z.ema == 2]; B = z[z.ema == 0]; out.append(f"{sp} ema2 {A.r15.mean():+.3f} (n {len(A)}) ema1 {z[z.ema==1].r15.mean():+.3f} ema0 {B.r15.mean():+.3f} (n {len(B)}) diff {A.r15.mean()-B.r15.mean():+.3f} [t {tdiff(A, B):+.1f}]")
    print('  C3 EMA21 1h+4h aligned: ' + ' | '.join(out) + '   era diff ' + ' '.join(f"{e} {S[(S.era==e)&(S.ema==2)].r15.mean()-S[(S.era==e)&(S.ema==0)].r15.mean():+.3f}" for e in ('18', '19-21', '22-23', '24-26')))
    T_ = S[S.split == 'test'].copy(); T_['A'] = T_.r15; T_['B'] = np.where(T_.whip, T_.alt, T_.r15); T_['C'] = T_.alt
    ny = T_.t.dt.year.nunique() * T_.tk.nunique()
    msg = []
    for p in 'ABC':
        m = T_.groupby('mon')[p].sum(); msg.append(f"{p}: {T_[p].sum()/ny:+.1f}R per name-year, mean {T_[p].mean():+.3f}/event, monthly Sharpe {m.mean()/m.std()*np.sqrt(12):.2f}")
    print('  Policies (test): ' + ' | '.join(msg))
    # combined: whip escalation + EMA2 gate
    for sp in ('train', 'test'):
        z = S[S.split == sp]; z2 = z[z.ema == 2]; print(f"  {sp} WHIP&ema2: 15m {z2[z2.whip].r15.mean():+.3f} alt {z2[z2.whip].alt.mean():+.3f} | CLEAN&ema2 15m {z2[~z2.whip].r15.mean():+.3f}")
