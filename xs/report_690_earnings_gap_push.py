"""Report 690 (declared in IDEOLOGY.md 690): earnings-built pushes vs no-news pushes on daily bull flips.
Earnings = SEC 8-K Item 2.02 filings (reaction session = filing day if accepted before 16:00 ET, else next session).
Flips = the 687 daily set (PUSH_Z, GAPSHARE); Rey's fills; R = net / ATRP."""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
import sys; sys.path.insert(0, 'xs')
from report_689_reversal_regime import cl, ERAS, clean, SP

def contrast(Z, ind, lab, sgn=+1):
    tr = Z.y.between(2019, 2021)
    a = cl(Z, ind, 'R'); x = cl(Z[tr], ind[tr], 'R'); t = cl(Z[~tr], ind[~tr], 'R'); er = [cl(Z[g(Z.y)], ind[g(Z.y)], 'R')[0] for _, g in ERAS]
    ok = (np.sign(x[0]) == sgn) and (np.sign(t[0]) == sgn) and abs(t[1]) >= 3 and sum(np.sign(e) == sgn for e in er if e == e) >= 3
    A, B = Z[ind == 1], Z[ind == 0]
    print(f"  {lab}: A {A.R.mean():+.2f}R lose {np.mean(A.net <= 0):.0%} (n {a[2]}) vs B {B.R.mean():+.2f}R lose {np.mean(B.net <= 0):.0%} (n {a[3]}) | diff {a[0]:+.2f} [t {a[1]:+.1f}] | train {x[0]:+.2f} [t {x[1]:+.1f}] | test {t[0]:+.2f} [t {t[1]:+.1f}] | eras "
          + ' '.join(f'{e:+.2f}' for e in er) + f" -> {'PASS' if ok else 'fail'}")
    return ok

if __name__ == '__main__':
    Z = pd.read_pickle(SP + 'e687a.pkl'); RAW = pd.read_pickle(SP + 'daily660.pkl'); E = pd.read_pickle(SP + 'earn690.pkl')
    E['acc'] = pd.to_datetime(E.acc, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    E = E[E.acc >= '2016-06-01']
    cnt = E[E.acc >= '2017-01-01'].groupby('tk').acc.apply(lambda s: s.dt.normalize().nunique()); elig = set(cnt[cnt >= 8].index)
    print(f"690: {E.tk.nunique()} names with Item 2.02 8-Ks; eligible (>= 8 since 2017): {len(elig)}")
    rows = []
    for tk, z in Z[Z.tk.isin(elig)].groupby('tk'):
        q = clean(RAW[tk]); o, c = q.open.values.astype(float), q.close.values.astype(float); idx = q.index; pos = {d: k for k, d in enumerate(idx)}
        e = E[E.tk == tk].acc; day = e.dt.normalize(); late = (e.dt.hour * 60 + e.dt.minute) >= 960
        rx = np.where(late, np.searchsorted(idx.values, day.values, side='right'), np.searchsorted(idx.values, day.values, side='left'))
        rx = np.unique(rx[rx < len(idx)])
        dv = pd.Series(c * q.volume.values.astype(float)).rolling(20).mean().values
        for k, t in z.t.items():
            i = pos.get(t)
            if i is None or i < 25: continue
            w = rx[(rx >= i - 4) & (rx <= i)]; w20 = rx[(rx >= i - 20) & (rx <= i)]
            j = w.max() if len(w) else -1
            rows.append(dict(k=k, EARN=float(len(w) > 0), NONE=float(len(w20) == 0), EGAP=(o[j] / c[j - 1] - 1) if j > 0 else np.nan,
                             LAG=(i - j) if j >= 0 else np.nan, DVOL=dv[i]))
    Z = Z.join(pd.DataFrame(rows).set_index('k'), how='inner').replace([np.inf, -np.inf], np.nan)
    tr = Z.y.between(2019, 2021)
    print(f"flips on eligible names: {len(Z)}; EARN in push window {Z.EARN.mean():.1%} ({int(Z.EARN.sum())}), NONE (no report in 20 sessions) {Z.NONE.mean():.1%}")
    eu, ed = (Z.EARN == 1) & (Z.EGAP > 0), (Z.EARN == 1) & (Z.EGAP <= 0)
    print(f"  E_UP {Z[eu].R.mean():+.2f}R (n {eu.sum()}), E_DN {Z[ed].R.mean():+.2f}R (n {ed.sum()}), NONE {Z[Z.NONE == 1].R.mean():+.2f}R (n {int(Z.NONE.sum())}), other {Z[(Z.EARN == 0) & (Z.NONE == 0)].R.mean():+.2f}R")
    print("  E_UP by sessions from reaction to flip: " + ' | '.join(f"lag {L}: {Z[eu & (Z.LAG == L)].R.mean():+.2f}R n {int((eu & (Z.LAG == L)).sum())}" for L in range(5)))
    print('\nH1 (Chan): E_UP (A) vs NONE (B), hypothesis +')
    h1 = contrast(Z, pd.Series(np.where(eu, 1.0, np.where(Z.NONE == 1, 0.0, np.nan)), index=Z.index), 'H1')
    print('  descriptive: E_DN vs NONE / E_UP vs E_DN')
    contrast(Z, pd.Series(np.where(ed, 1.0, np.where(Z.NONE == 1, 0.0, np.nan)), index=Z.index), 'E_DN-NONE')
    contrast(Z, pd.Series(np.where(eu, 1.0, np.where(ed, 0.0, np.nan)), index=Z.index), 'E_UP-E_DN')
    # H2: inside STRONG pushes with top-third GAPSHARE (687 cuts)
    scut = Z[tr].PUSH_Z.quantile(2 / 3); S = Z[Z.PUSH_Z >= scut]; gcut = S[S.y.between(2019, 2021)].GAPSHARE.quantile(2 / 3)
    G = Z[(Z.PUSH_Z >= scut) & (Z.GAPSHARE >= gcut)]
    print(f"\nH2: STRONG (PUSH_Z >= {scut:.2f}) & GAPSHARE top third (>= {gcut:.2f}): {len(G)} flips; EARN (A) vs no EARN (B), hypothesis +")
    h2 = contrast(G, G.EARN, 'H2')
    print('  for reference, the 687 GAPSHARE lift on this subset: top vs bottom third inside STRONG')
    gb = S[S.y.between(2019, 2021)].GAPSHARE.quantile(1 / 3)
    contrast(S, pd.Series(np.where(S.GAPSHARE >= gcut, 1.0, np.where(S.GAPSHARE <= gb, 0.0, np.nan)), index=S.index), 'GAPSHARE')
    print('  ... and the same lift with earnings pushes REMOVED:')
    Sn = S[S.EARN == 0]; contrast(Sn, pd.Series(np.where(Sn.GAPSHARE >= gcut, 1.0, np.where(Sn.GAPSHARE <= gb, 0.0, np.nan)), index=Sn.index), 'GAPSHARE no-earn')
    print('\nH3 (descriptive): H1 split at the train median of 20-session dollar volume')
    med = Z[tr].DVOL.median()
    for lab, m in (('below median $vol', Z.DVOL < med), ('above median $vol', Z.DVOL >= med)):
        Zs = Z[m]; contrast(Zs, pd.Series(np.where(eu[m], 1.0, np.where(Zs.NONE == 1, 0.0, np.nan)), index=Zs.index), f'H1 {lab} (median ${med / 1e6:.0f}M)')
    print(f"\nVERDICT 690: H1 {'PASS' if h1 else 'fail'}, H2 {'PASS' if h2 else 'fail'}")
    Z.to_pickle(SP + 'e690.pkl')
