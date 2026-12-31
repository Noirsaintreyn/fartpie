"""940 (declared in IDEOLOGY before results): 938's setup model with the stock's own volatility (HAR inputs, Garman-Klass / Yang-Zhang, vol vector, flip-bar vol, IV where it exists); VIX dropped.
Run from the repo root (needs /home/claude/data938/events938.pkl from 938 build)."""
import sys, glob, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
import report_938_setup_model as R
from vector_pine import run_state_machine
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
OUT = R.OUT
VOL2 = ['LRVD', 'LRVW', 'LRVM', 'RVW_M', 'RVD_M', 'LGK', 'YZ20', 'ATRP', 'ATRP_PCT', 'RV20_PCT', 'VV_GK', 'VV_HAR', 'RNG_DATR', 'TFRV_REL', 'IV', 'IV_PCT', 'IV_RV', 'IV_CHG5', 'SKEW_D']
FEATS = R.CHOP + VOL2 + R.BIAS + R.EVT

def vec_series(s):
    s = s.dropna(); o = s.shift().fillna(s); X = pd.DataFrame({'open': o.values, 'high': np.maximum(o, s).values, 'low': np.minimum(o, s).values, 'close': s.values, 'volume': 1.0}, index=s.index)
    rg = run_state_machine(X)[0]; return pd.Series(np.asarray(rg, float), index=s.index)

def vol_context(D):
    o, h, l, c = D.open, D.high, D.low, D.close; r = np.log(c).diff(); r2 = r ** 2
    V = pd.DataFrame(index=D.index)
    V['LRVD'] = np.log(r2.clip(lower=1e-8)); V['LRVW'] = np.log(r2.rolling(5).mean().clip(lower=1e-8)); V['LRVM'] = np.log(r2.rolling(22).mean().clip(lower=1e-8))
    V['RVW_M'] = V.LRVW - V.LRVM; V['RVD_M'] = V.LRVD - V.LRVM
    gk = .5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2; V['LGK'] = np.log(gk.clip(lower=1e-8))
    on = np.log(o / c.shift()); oc = np.log(c / o); k = .34 / (1.34 + 21 / 19)
    V['YZ20'] = np.sqrt((on.rolling(20).var() + k * oc.rolling(20).var() + (1 - k) * (np.log(h / c) * np.log(h / o) + np.log(l / c) * np.log(l / o)).rolling(20).mean()).clip(lower=0) * 252)
    V['VV_GK'] = vec_series(V.LGK.replace([np.inf, -np.inf], np.nan)).reindex(V.index); V['VV_HAR'] = vec_series(V.LGK.rolling(5).mean()).reindex(V.index)
    V['RV20A'] = r.rolling(20).std() * np.sqrt(252) * 100
    return V

def iv_table():
    S = pd.read_pickle('/home/claude/data867/skew872.pkl'); out = {}
    for tk, g in S.groupby('tk'):
        g = g.set_index('day').sort_index(); g.index = pd.to_datetime(g.index); iv = g.ATM * 100
        out[tk] = pd.DataFrame({'IV': iv, 'IV_PCT': iv.rolling(252, min_periods=120).apply(lambda a: (a <= a[-1]).mean(), raw=True), 'IV_CHG5': np.log(iv / iv.shift(5)), 'RR': g.RR25 * 100})
    return out

def tf_rv(X):
    lr = np.log(X.close).diff(); rv = lr.rolling(20).std(); return (rv / rv.rolling(100, min_periods=40).median())

def main():
    E = pd.read_pickle(OUT + 'events938.pkl').sort_values('t').reset_index(drop=True); E['yr'] = E.day.dt.year
    IVT = iv_table(); lse = {f.split('/')[-1].split('_15m')[0]: f for f in sorted(glob.glob(R.LSE + '*_15m_*.parquet'))}
    add = []
    for name, g in E.groupby('name'):
        try:
            if name in ('NDX', 'SPX'):
                D = R.yj(f'{R.YR}/IDX_{"NDX" if name == "NDX" else "GSPC"}_1d.json', True); D = D[D.index >= '1988-01-01']; H4 = None; ivk = 'QQQ' if name == 'NDX' else 'SPY'
            else:
                if name in lse:
                    D0, H40 = R.lse_bars(lse[name]); Dy, H4y = R.yahoo_bars(name); D = pd.concat([D0, Dy[Dy.index > D0.index[-1]]]); H4 = pd.concat([H40, H4y[H4y.index > H40.index[-1]]])
                else: D, H4 = R.yahoo_bars(name)
                ivk = name
            V = vol_context(D); Vs = V.shift(1); dat = (lambda c_, h_, l_: pd.concat([h_ - l_, (h_ - c_.shift()).abs(), (l_ - c_.shift()).abs()], axis=1).max(axis=1).ewm(alpha=1 / 14, adjust=False).mean())(D.close, D.high, D.low)
            trD = tf_rv(D); tr4 = tf_rv(H4) if H4 is not None else None
            IVk = IVT.get(ivk)
            for ix, e in g.iterrows():
                ctx = Vs if e.tf == '4h' else V; k = ctx.index.searchsorted(e.day, side='right') - 1
                if k < 0: continue
                row = ctx.iloc[k]; rec = {c: row[c] for c in ['LRVD', 'LRVW', 'LRVM', 'RVW_M', 'RVD_M', 'LGK', 'YZ20', 'VV_GK', 'VV_HAR']}
                # VV_GK / VV_HAR kept raw: 1 = volatility vector expanding, -1 = contracting
                kd = dat.index.searchsorted(e.day, side='right') - 1 - (1 if e.tf == '4h' else 0)
                X = H4 if e.tf == '4h' else D; tr_ = tr4 if e.tf == '4h' else trD
                if X is not None and e.t in X.index:
                    bar = X.loc[e.t]; rec['RNG_DATR'] = (bar.high - bar.low) / dat.iat[kd] if kd >= 0 and dat.iat[kd] > 0 else np.nan; rec['TFRV_REL'] = tr_.get(e.t, np.nan)
                if IVk is not None:
                    ki = IVk.index.searchsorted(e.day, side='right') - 1 - (1 if e.tf == '4h' else 0)
                    if ki >= 0 and (e.day - IVk.index[ki]).days <= 7:
                        q = IVk.iloc[ki]; rec.update(IV=q.IV, IV_PCT=q.IV_PCT, IV_CHG5=q.IV_CHG5, SKEW_D=e.D * q.RR, IV_RV=q.IV - row.RV20A)
                rec['ix'] = ix; add.append(rec)
        except Exception as ex: print('skip', name, ex, flush=True)
    A = pd.DataFrame(add).set_index('ix'); E = E.join(A, how='left')
    for c in VOL2:
        if c not in E: E[c] = np.nan
    print(f'940: {len(E):,} events; IV coverage {E.IV.notna().mean():.0%} of events (to 2026-10-13), vol-vector coverage {E.VV_GK.notna().mean():.0%}', flush=True)
    E.to_pickle(OUT + 'events940.pkl')
    C = E[~E.open & E.BIG.notna() & (E.yr >= 1990)].copy(); K = E[E.BIGK.notna() & (E.yr >= 1990)].copy()
    hgb = lambda: HGB(max_depth=3, learning_rate=.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=80, random_state=0)
    era = lambda y: np.select([y == 2018, y == 2019, y.between(2020, 2021), y == 2022, y.between(2023, 2024), y >= 2025], ['2018', '2019', '20-21', '2022', '23-24', '25-26'], '<=2017')
    C['era'] = era(C.yr)
    # ---- plain table: BIG / WIN by fifth of each volatility read (cuts on 2019-21), long and short
    print('\nVOLATILITY READS by fifth (cuts from 2019-21), all closed events 2018+: BIG% / WIN% / mean ret, lowest -> highest fifth')
    Z = C[C.yr >= 2018]; tr = Z[Z.yr.between(2019, 2021)]
    for c in VOL2:
        if Z[c].notna().sum() < 2000: continue
        qs = tr[c].dropna().quantile([.2, .4, .6, .8]).values
        if len(np.unique(qs)) < 4: continue
        b = np.digitize(Z[c], qs); b = np.where(Z[c].isna(), -1, b)
        for side, sd in (('long', 1), ('short', -1)):
            m = (Z.D == sd) & (b >= 0); g = Z[m].assign(q=b[m.values])
            t = g.groupby('q').agg(big=('BIG', 'mean'), win=('WIN', 'mean'), ret=('ret', 'mean'), n=('BIG', 'size'))
            print(f'  {c:9s} {side:5s} ' + ' | '.join(f"{t.big.iat[i]:.0%}/{t.win.iat[i]:.0%}/{t.ret.iat[i]:+.1%}" for i in range(len(t))) + f'  (n {int(t.n.sum())})')
    # ---- M1 fixed split
    trn = C[C.yr.between(2019, 2021)]; te = C[~C.yr.between(2019, 2021) & (C.yr >= 2018)]
    m1 = hgb().fit(trn[FEATS], trn.BIG); p_te = m1.predict_proba(te[FEATS])[:, 1]; cut1 = np.quantile(m1.predict_proba(trn[FEATS])[:, 1], .8); top = p_te >= cut1
    print(f"\nM1 (train 2019-21) TEST 2018 + 2022+: AUC(BIG) {roc_auc_score(te.BIG, p_te):.3f} AUC(WIN) {roc_auc_score(te.WIN, p_te):.3f} | TOP fifth WIN {te.WIN[top].mean():.1%} BIG {te.BIG[top].mean():.1%} ret {te.ret[top].mean():+.2%} | rest WIN {te.WIN[~top].mean():.1%} BIG {te.BIG[~top].mean():.1%} ret {te.ret[~top].mean():+.2%}")
    te2 = te.assign(top=top)
    print('   by era: ' + ' | '.join(f"{e_} WIN {g[g.top].WIN.mean():.0%}/{g[~g.top].WIN.mean():.0%} ret {g[g.top].ret.mean():+.1%}/{g[~g.top].ret.mean():+.1%}" for e_, g in te2.groupby('era')))
    for nm, mm in (('long', te2.D == 1), ('short', te2.D == -1)):
        g = te2[mm]; print(f"   {nm}: top WIN {g[g.top].WIN.mean():.1%} vs {g[~g.top].WIN.mean():.1%}, BIG {g[g.top].BIG.mean():.1%} vs {g[~g.top].BIG.mean():.1%}, ret {g[g.top].ret.mean():+.2%} vs {g[~g.top].ret.mean():+.2%} (n top {g.top.sum()})")
    # ---- M2 rolling, censoring-fixed
    sc = pd.Series(np.nan, index=E.index)
    for mo in pd.period_range('2019-01', '2026-12', freq='M'):
        st_, en_ = mo.start_time, mo.end_time; pool = K[K.t_known < st_].sort_values('t_known').tail(3000); tgt = E[(E.day >= st_) & (E.day <= en_)]
        if len(pool) < 1000 or not len(tgt): continue
        sc.loc[tgt.index] = hgb().fit(pool[FEATS], pool.BIGK).predict_proba(tgt[FEATS])[:, 1]
    E['M2'] = sc; t_ = E.day.values; v_ = E.M2.values; cutE = np.full(len(E), np.nan)
    for d in np.unique(t_[~np.isnan(v_)]):
        a, b = np.searchsorted(t_, d - np.timedelta64(365, 'D')), np.searchsorted(t_, d); w = v_[a:b]; w = w[np.isfinite(w)]
        if len(w) >= 500: cutE[t_ == d] = np.quantile(w, .8)
    E['CUT'] = cutE; S2 = C.join(E[['M2', 'CUT']]); S2 = S2[S2.M2.notna() & S2.CUT.notna()]; S2['top'] = S2.M2 >= S2.CUT
    print(f"\nM2 rolling (censoring-fixed), OOS 2019+: AUC(BIG) {roc_auc_score(S2.BIG, S2.M2):.3f} AUC(WIN) {roc_auc_score(S2.WIN, S2.M2):.3f} | TOP WIN {S2[S2.top].WIN.mean():.1%} BIG {S2[S2.top].BIG.mean():.1%} peak {S2[S2.top].peak_atr.median():.2f} ret {S2[S2.top].ret.mean():+.2%} | rest WIN {S2[~S2.top].WIN.mean():.1%} BIG {S2[~S2.top].BIG.mean():.1%} peak {S2[~S2.top].peak_atr.median():.2f} ret {S2[~S2.top].ret.mean():+.2%}")
    rows = []
    for e_, g in S2.groupby('era'):
        a, b = g[g.top], g[~g.top]
        if len(a) >= 20: rows.append((e_, a.WIN.mean(), b.WIN.mean(), a.ret.mean(), b.ret.mean(), a.BIG.mean(), b.BIG.mean()))
    print('   by era: ' + ' | '.join(f"{e_} WIN {aw:.0%}/{bw:.0%} BIG {ab:.0%}/{bb:.0%} ret {ar:+.1%}/{br:+.1%}" for e_, aw, bw, ar, br, ab, bb in rows))
    ok = sum(aw > bw and ar > br for e_, aw, bw, ar, br, _a, _b in rows if e_ in ('2019', '20-21', '2022', '23-24', '25-26'))
    for nm, mm in (('long', S2.D == 1), ('short', S2.D == -1)):
        g = S2[mm]; print(f"   {nm}: top WIN {g[g.top].WIN.mean():.1%} vs {g[~g.top].WIN.mean():.1%}, BIG {g[g.top].BIG.mean():.1%} vs {g[~g.top].BIG.mean():.1%}, ret {g[g.top].ret.mean():+.2%} vs {g[~g.top].ret.mean():+.2%} (n top {g.top.sum()})")
    print(f'VERDICT 940 M2: top fifth beats the rest on WIN and mean return in {ok}/5 eras -> {"PASS" if ok >= 4 else "FAIL"}')
    # ---- story pillars
    pill = {'chop': R.CHOP + ['D', 'IS_4H'], 'vol': VOL2 + ['D', 'IS_4H'], 'bias': R.BIAS + ['D', 'IS_4H']}; PM = {}; Ptr = {}; Pte = {}
    for k, f in pill.items():
        mm = HGB(max_depth=2, learning_rate=.05, max_iter=200, l2_regularization=1.0, min_samples_leaf=150, random_state=0).fit(trn[f], trn.BIG); PM[k] = mm
        Ptr[k] = mm.predict_proba(trn[f])[:, 1]; Pte[k] = mm.predict_proba(te[f])[:, 1]; print(f'   pillar {k:5s}: test AUC(BIG) {roc_auc_score(te.BIG, Pte[k]):.3f}')
    lgt = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    LG = LogisticRegression().fit(np.column_stack([lgt(Ptr[k]) for k in pill]), trn.BIG)
    print(f"   STORY combined test AUC(BIG) {roc_auc_score(te.BIG, LG.predict_proba(np.column_stack([lgt(Pte[k]) for k in pill]))[:, 1]):.3f}; weights " + ' '.join(f'{k} {w:+.2f}' for k, w in zip(pill, LG.coef_[0])))
    # ---- today
    pool = K.sort_values('t_known').tail(3000); mlast = hgb().fit(pool[FEATS], pool.BIGK); T = E[E.day == R.TODAY].copy()
    if len(T):
        T['P'] = mlast.predict_proba(T[FEATS])[:, 1]
        for k, f in pill.items(): T['p_' + k] = PM[k].predict_proba(T[f])[:, 1]
        T['side'] = np.where(T.D == 1, 'LONG', 'SHORT'); cut_now = E.CUT.dropna().iloc[-1]; T['TOP'] = T.P >= cut_now
        pd.set_option('display.width', 250); pd.set_option('display.max_rows', 100)
        print(f"\nTODAY {R.TODAY.date()} (cut {cut_now:.3f}, base {pool.BIGK.mean():.1%}):"); print(T.sort_values('P', ascending=False)[['name', 'tf', 'kind', 'side', 'close', 'level', 'P', 'TOP', 'p_chop', 'p_vol', 'p_bias', 'RVW_M', 'VV_GK', 'IV_PCT']].round(3).to_string(index=False))

if __name__ == '__main__': main()
