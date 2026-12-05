"""Report 636 (Dec 5 2026, Rey: 'predict if the current flip enters us into the next: 5m flip -> 15m flip, 15m -> 1h, 1h -> 4h, 4h -> daily'). DECLARED BEFORE RESULTS.
Event: a bull vector flip on the lower timeframe (LO) whose next-higher timeframe (HI, last COMPLETED bar) is NOT bull. 'Promotion' = HI flips bull on a bar that closes at or before LO's vector exit (LO reg != 1). Pairs: 5m->15m, 15m->1h, 1h->4h, 4h->1D, RTH bars built from the same 5m series (15m = 3x5m from 9:30, 1h = 9:30-10:30.., 4h = 9:30-13:30 and 13:30-16:00, 1D), vector = vector_pine.run_state_machine on each. 33 names with 5m data (2018-2026), pooled.
Mechanism: a lower-TF flip that fires when price is already close to HI's vector level, with the level falling toward price and plenty of the HI bar left, is a flip that is about to be confirmed one rung up; far from the level it is a bounce inside a larger down-state.
Features at the LO flip close: D = (HI level - close)/HI ATR (>=0 when HI is bear; main predictor, expected negative relation with distance), SLOPE = (HI level now - HI level 3 HI-bars ago)/HI ATR (falling level = closing the gap), AGE = HI bars since HI last flipped, STR = (flip close - flip open)/LO ATR, RVOL = flip-bar volume / trailing 20-bar median, POS = fraction of the HI bar already elapsed at the LO flip close (promotion needs a HI bar close; more elapsed = sooner).
Method: logistic regression on standardized features (fixed, C=1), train 2019-21, TEST 2018 + 2022+; AUC test overall and by era, vs distance-only AUC; terciles of D (cuts from train): P(promote) train | test. Base rate by pair and era. Descriptive only: no returns, no stop/time exit (vector exit defines the window). PASS = test AUC >= 0.6 in all test eras for a pair and D alone explains most of it."""
import os, sys, glob, time, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'; ET = 'America/New_York'
AG = dict(open='first', high='max', low='min', close='last', volume='sum')
def frames(tk):
    d = pd.read_parquet(SP + f'lse_5m/{tk}.parquet'); d['dt'] = pd.to_datetime(d.ts, utc=True).dt.tz_convert(ET).dt.tz_localize(None); m = d.dt.dt.hour * 60 + d.dt.dt.minute
    d = d[(m >= 570) & (m < 960)].sort_values('dt').drop_duplicates('dt').set_index('dt')[['open', 'high', 'low', 'close', 'volume']]
    out = {}; out['5m'] = (d, pd.Timedelta(minutes=5))
    for k, rule, off, ln in (('15m', '15min', '9h30min', pd.Timedelta(minutes=15)), ('1h', '1h', '9h30min', pd.Timedelta(hours=1)), ('4h', '4h', '9h30min', pd.Timedelta(hours=4))):
        out[k] = (d.resample(rule, origin='start_day', offset=off, label='left', closed='left').agg(AG).dropna(subset=['close']), ln)
    out['1D'] = (d.groupby(d.index.normalize()).agg(AG), pd.Timedelta(hours=16) )
    R = {}
    for k, (b, ln) in out.items():
        b = b.copy(); regs, lv, a, _ = run_state_machine(b[['high', 'low', 'close']]); b['reg'] = np.asarray(regs); b['lv'] = np.asarray(lv, float); b['a'] = np.asarray(a, float)
        st = b.index.to_series(); b['end'] = (st + ln) if k != '1D' else (st.dt.normalize() + pd.Timedelta(hours=16))
        if k == '4h': b['end'] = np.minimum((st + ln).values, (st.dt.normalize() + pd.Timedelta(hours=16)).values)
        R[k] = b.reset_index().rename(columns={'dt': 'start'})
    return R
PAIRS = [('5m', '15m'), ('15m', '1h'), ('1h', '4h'), ('4h', '1D')]
def events(tk, R):
    rows = []
    for lo, hi in PAIRS:
        L, H = R[lo], R[hi]; rl = L.reg.values; rh = H.reg.values; he = H.end.values; le = L.end.values
        flips = np.where((rl == 1) & (np.r_[0, rl[:-1]] != 1))[0]; P = np.where((rh == 1) & (np.r_[0, rh[:-1]] != 1))[0]; nxt = np.where(rl != 1)[0]
        for i in flips:
            T = le[i]; j = np.searchsorted(he, T, side='right') - 1
            if j < 30 or L.a.values[i] <= 0 or H.a.values[j] <= 0: continue
            if rh[j] == 1: rows.append((tk, lo, hi, L.start[i], 1, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)); continue
            e = nxt[np.searchsorted(nxt, i + 1)] if (nxt > i).any() else None; exit_end = le[e] if e is not None else np.datetime64('2262-01-01')
            kk = np.searchsorted(P, j + 1); y = float(kk < len(P) and he[P[kk]] <= exit_end) if e is not None or kk < len(P) else np.nan
            if e is None and not (kk < len(P) and he[P[kk]] <= exit_end): y = np.nan
            h_start = H.start.values[j + 1] if j + 1 < len(H) else np.nan; a_h = H.a.values[j]; age = 0
            while j - age > 0 and rh[j - age - 1] == rh[j]: age += 1
            pos = (T - H.start.values[min(j + 1, len(H) - 1)]) / (he[min(j + 1, len(H) - 1)] - H.start.values[min(j + 1, len(H) - 1)]) if j + 1 < len(H) else np.nan
            vol = L.volume.values[max(0, i - 20):i]; rv = L.volume.values[i] / np.median(vol) if len(vol) >= 10 and np.median(vol) > 0 else np.nan
            rows.append((tk, lo, hi, L.start[i], 0, (H.lv.values[j] - L.close.values[i]) / a_h, (H.lv.values[j] - H.lv.values[j - 3]) / a_h, age, (L.close.values[i] - L.open.values[i]) / L.a.values[i], rv, float(pos), y))
    return rows
if __name__ == '__main__':
    t0 = time.time(); names = sorted(f[:-8] for f in os.listdir(SP + 'lse_5m') if f.endswith('.parquet')); allr = []
    for tk in names:
        try: allr += events(tk, frames(tk))
        except Exception as e: print('skip', tk, e)
        print(tk, round(time.time() - t0), 's', len(allr), flush=True)
    E = pd.DataFrame(allr, columns=['tk', 'lo', 'hi', 't', 'already', 'D', 'SLOPE', 'AGE', 'STR', 'RVOL', 'POS', 'y']); E.to_pickle(SP + 'e636.pkl')
    E = E[E.t.notna()]; yr = E.t.dt.year; E['era'] = np.select([yr <= 2018, yr <= 2021, yr <= 2023], ['18', '19-21', '22-23'], '24-26')
    print(f'\nevents {len(E)}; share where HI already bull at LO flip (nothing to promote): ' + ' | '.join(f'{lo}->{hi} {E[(E.lo==lo)&(E.hi==hi)].already.mean()*100:.0f}%' for lo, hi in PAIRS))
    F = ['D', 'SLOPE', 'AGE', 'STR', 'RVOL', 'POS']
    for lo, hi in PAIRS:
        X = E[(E.lo == lo) & (E.hi == hi) & (E.already == 0)].dropna(subset=F + ['y']); tr = X.era == '19-21'; te = ~tr
        print(f'\n##### {lo} -> {hi}: n {len(X)} (train {int(tr.sum())}, test {int(te.sum())}); base P(promote) ' + ' | '.join(f'{e} {X[X.era==e].y.mean()*100:.0f}% (n {int((X.era==e).sum())})' for e in ('18', '19-21', '22-23', '24-26')))
        if tr.sum() < 200 or te.sum() < 200: print('  too few'); continue
        mu, sd = X.loc[tr, F].mean(), X.loc[tr, F].std() + 1e-9; Z = (X[F] - mu) / sd
        m = LogisticRegression(C=1.0, max_iter=500).fit(Z[tr], X.y[tr]); p = m.predict_proba(Z[te])[:, 1]; Xt = X[te].assign(p=p)
        md = LogisticRegression(C=1.0, max_iter=500).fit(Z.loc[tr, ['D']], X.y[tr]); pd_ = md.predict_proba(Z.loc[te, ['D']])[:, 1]
        auc = lambda s, d: roc_auc_score(d.y, s) if d.y.nunique() > 1 else np.nan
        print(f'  TEST AUC full {auc(p, Xt):.3f} | D only {auc(pd_, Xt):.3f} | by era (full/D): ' + ' | '.join(f'{e} {auc(Xt[Xt.era==e].p, Xt[Xt.era==e]):.3f}/{auc(pd_[(Xt.era==e).values], Xt[Xt.era==e]):.3f}' for e in ('18', '22-23', '24-26') if (Xt.era == e).sum() > 150))
        print('  coef (std units): ' + ', '.join(f'{f} {c:+.2f}' for f, c in zip(F, m.coef_[0])))
        q = X.loc[tr, 'D'].quantile([1 / 3, 2 / 3]).values; X['DT'] = np.where(X.D <= q[0], 'near', np.where(X.D <= q[1], 'mid', 'far'))
        print('  P(promote) by distance tercile (train cuts: <=%.2f, <=%.2f ATR): ' % (q[0], q[1]) + ' | '.join(f'{b}: train {X[tr & (X.DT==b)].y.mean()*100:.0f}% test {X[te & (X.DT==b)].y.mean()*100:.0f}% (n {int((te & (X.DT==b)).sum())})' for b in ('near', 'mid', 'far')))
        Xt = Xt.assign(DT=X.DT[te]); print('  test by era near/far: ' + ' | '.join(f'{e} {Xt[(Xt.era==e)&(Xt.DT=="near")].y.mean()*100:.0f}%/{Xt[(Xt.era==e)&(Xt.DT=="far")].y.mean()*100:.0f}%' for e in ('18', '22-23', '24-26')))
        top = Xt.p >= Xt.p.quantile(.8); print(f'  top-20% predicted: realized {Xt[top].y.mean()*100:.0f}% vs rest {Xt[~top].y.mean()*100:.0f}%')
