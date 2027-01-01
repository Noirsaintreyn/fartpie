"""968: the latest tier A (pullback) and tier B (964c rule) trades, on Yahoo bars through the last close (the LSE research set ends Sep 2026).
One position per stock: a setup flip is taken only when that stock is not already held (exit X1, the 4h ladder). Tags: WEAK (2+ of the channel's 5 flags) and high ATR % (967).
Run from the repo root:  python -I xs/recent_968_tier_trades.py"""
import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M, report_957_stock_5m as S, build_966_967 as BD
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
RAW = '/home/claude/data968/raw/'; NAMES = [x.strip() for x in open('/home/claude/data968/names.txt') if x.strip() and x.strip() != 'SPY']
def yb(tk, iv):
    r = json.load(open(f'{RAW}{tk}_{iv}.json'))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t).dropna(subset=['open', 'high', 'low', 'close'])
    d = d[~d.index.duplicated(keep='last')].sort_index(); d['volume'] = d.volume.fillna(0).astype(float)
    if iv in ('5m', '60m'):
        mm = d.index.hour * 60 + d.index.minute; d = d[(mm >= 570) & (mm < 960)]
    else: d.index = d.index.normalize()
    return d[(d[['open', 'high', 'low', 'close']] > 0).all(axis=1)]
def frames(tk):
    L5 = yb(tk, '5m'); H1 = yb(tk, '60m'); D = yb(tk, '1d'); Wk = yb(tk, '1wk')
    mm = H1.index.hour * 60 + H1.index.minute; H4 = H1.groupby(H1.index.normalize() + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')).agg(M.AGG)
    Wd = D.groupby(D.index - pd.to_timedelta(D.index.weekday, unit='D')).agg(M.AGG); Wo = Wk[Wk.index < Wd.index[0]]; Wo = Wo[Wo.index.weekday == 0]
    return L5, dict(**{'15m': S.agg(L5, 15), '1h': H1, '4h': H4, 'D': D, 'W': pd.concat([Wo, Wd])})
# SPY for the "weaker than SPY since the open" flag
sp = yb('SPY', '5m'); d = sp.index.normalize(); BD._SPY.update(ct=(sp.index + pd.Timedelta(minutes=5)).values.astype(np.int64), c=sp.close.values, op=sp.groupby(d).open.transform('first').values, day=d.values.astype(np.int64))
rows, HTs = [], {}
for tk in NAMES:
    try:
        L5, HT = frames(tk); HTs[tk] = HT; S._cache.clear(); rows += BD.run_ltf(L5, L5, tk, '5m', True, HT=HT)
    except Exception as e: print(tk, 'failed', str(e)[:80])
R = pd.DataFrame(rows); print(f"recent 5m long flips: {len(R):,} on {R.tk.nunique()} names, {R.t.min():%Y-%m-%d} to {R.t.max():%Y-%m-%d %H:%M}")
R['PB'] = (R.rg_W == 1) & (R.rg_D == -1) & (R.rg_4h == 1) & (R.rg_1h == 1); R['RULE'] = (R.dl_4h > .34) & (R.since_D > 3.38) & (R.since_D <= 4.48)
R['tier'] = np.where(R.PB, 'A', np.where(R.RULE, 'B', ''))
# expected-move forecast: the channel's ridge refit monthly on flips that exited in the prior 12 months (research flips + these)
B = pd.read_pickle('/home/claude/data938/b967.pkl'); FEAT = ['ATRP', 'RVd', 'RVw', 'RVm', 'D20', 'D50', 'D200', 'R5', 'R20', 'LPX', 'LDV', 'FRNG', 'FVOL', 'HOUR', 'DIST']; LOGF = {'ATRP', 'RVd', 'RVw', 'RVm', 'FRNG', 'FVOL'}
A = pd.concat([B[FEAT + ['t', 'exit5', 'exited5', 'run5']], R[FEAT + ['t', 'exit5', 'exited5', 'run5']]], ignore_index=True)
def Xf(F):
    X = F[FEAT].astype(float).copy()
    for f in LOGF: X[f] = np.log(X[f].clip(lower=1e-8))
    return X.replace([np.inf, -np.inf], np.nan)
XA, XR = Xf(A), Xf(R); yA = np.log1p(A.run5.astype(float)); R['fc'] = np.nan
for ms in pd.date_range('2026-10-01', '2027-01-01', freq='MS'):
    tr = XA.notna().all(axis=1) & A.exited5.astype(bool) & (A.exit5 < ms) & (A.t >= ms - pd.DateOffset(months=12)); te = XR.notna().all(axis=1) & (R.t >= ms) & (R.t < ms + pd.DateOffset(months=1))
    if te.sum() == 0: continue
    Z = XA[tr].values; mu, sd = Z.mean(0), Z.std(0); sd[sd == 0] = 1; Az = np.c_[np.ones(len(Z)), (Z - mu) / sd]; beta = np.linalg.solve(Az.T @ Az + np.eye(Az.shape[1]), Az.T @ yA[tr].values)
    R.loc[te, 'fc'] = np.expm1(np.c_[np.ones(te.sum()), (XR[te].values - mu) / sd] @ beta)
# flags with the 967 cut points (base 2019-21 quintiles)
S7 = pd.read_pickle('/home/claude/data938/s967.pkl'); T7 = S7[S7.half == 'train']; cut = dict(rsd=-0.199, ovh=0.312, reach15=0.583, atrp=T7.ATRP.quantile(.8), rvm=T7.RVm.quantile(.8))
R['rsd'] = R.stk_open / R.DATR - R.spy_ret / R.ATRP; reach = np.where(R.rg_15m == 1, np.inf, np.where(R.trig_15m > 0, R.fc / R.trig_15m, np.inf))
F = pd.DataFrame({'below session VWAP': R.vwap_sess < 0, 'below 15m-regime AVWAP': R.avwap_15m < 0, 'weaker than SPY': R.rsd < cut['rsd'],
                  'heavy overhead': R.ovh > cut['ovh'], 'short of 15m trigger': reach < cut['reach15']}); R['nflag'] = F.sum(axis=1); R['flags'] = F.apply(lambda r: ', '.join(k for k, v in r.items() if v), axis=1)
R['WEAK'] = R.nflag >= 2; R['HIVOL'] = (R.ATRP > cut['atrp']) | (R.RVm > cut['rvm'])
# one position per stock
T = []
for tk, g in R[R.tier != ''].sort_values('t').groupby('tk'):
    free = pd.Timestamp('1900-01-01')
    for _, r in g.iterrows():
        if r.t >= free: T.append(r); free = r.exit_X1
T = pd.DataFrame(T).sort_values('t'); last_bar = max(HTs[k]['1h'].index[-1] for k in HTs)
print(f"trades (one position per stock): tier A {(T.tier == 'A').sum()}, tier B {(T.tier == 'B').sum()}; data through {last_bar:%Y-%m-%d}")
pd.set_option('display.width', 250)
for tier in ('A', 'B'):
    Z = T[T.tier == tier].tail(6); print(f"\nTIER {tier}: last 6")
    print(Z.assign(entry=Z.t.dt.strftime('%b %d %H:%M'), exit=np.where(Z.open_X1, 'open', Z.exit_X1.dt.strftime('%b %d')), ret=(Z.ret_X1 * 100).round(1), peak=(Z.peak_X1 * 100).round(1),
                   X2=(Z.ret_X2 * 100).round(1), days=(Z.hold_X1 / 78).round(1))[['tk', 'entry', 'c', 'exit', 'ret', 'peak', 'X2', 'days', 'WEAK', 'HIVOL', 'flags']].to_string(index=False))
T.to_pickle('/home/claude/data968/trades968.pkl'); R.to_pickle('/home/claude/data968/flips968.pkl')

# ---- charts: one page per tier, 1h candles
def chart(tier, path):
    Z = T[T.tier == tier].tail(6).iloc[::-1]; fig, axes = plt.subplots(3, 2, figsize=(16, 14), facecolor='white'); axes = axes.ravel()
    for ax, (_, r) in zip(axes, Z.iterrows()):
        HT = HTs[r.tk]; H1 = HT['1h']
        def mapped(tf):
            X = HT[tf]; rg, lv, at, _ = M.vec(X); p = np.searchsorted(X.index.values, H1.index.values, side='right') - 1; pp = np.clip(p - 1, 0, None)
            return np.where(p >= 1, lv[pp], np.nan), np.where(p >= 1, rg[pp], np.nan)
        lv4, rg4 = mapped('4h'); lvD, rgD = mapped('D')
        xe = H1.index.searchsorted(r.t, side='right') - 1; xx = H1.index.searchsorted(r.exit_X1, side='right') - 1
        a = max(xe - 45, 0); b = min(max(xx, xe) + 14, len(H1) - 1); sub = H1.iloc[a:b + 1]; x = np.arange(len(sub)); up = (sub.close >= sub.open).values
        ax.vlines(x, sub.low, sub.high, color='#8a8a8a', lw=.7, zorder=1)
        ax.bar(x[up], (sub.close - sub.open)[up], bottom=sub.open[up], width=.7, color='#2E9E6A', zorder=2); ax.bar(x[~up], (sub.close - sub.open)[~up], bottom=sub.open[~up], width=.7, color='#D0463C', zorder=2)
        ax.step(x, np.where(rg4[a:b + 1] == 1, lv4[a:b + 1], np.nan), where='post', color='#7A4FC9', lw=1.5, label='4h vector (bull)', zorder=3)
        ax.step(x, np.where(rg4[a:b + 1] == -1, lv4[a:b + 1], np.nan), where='post', color='#7A4FC9', lw=1.0, ls=':', label='4h vector (bear)', zorder=3)
        ax.step(x, np.where(rgD[a:b + 1] == 1, lvD[a:b + 1], np.nan), where='post', color='#E08A00', lw=1.6, ls='--', label='daily vector (bull)', zorder=3)
        ax.step(x, np.where(rgD[a:b + 1] == -1, lvD[a:b + 1], np.nan), where='post', color='#E08A00', lw=1.2, ls=(0, (1, 2)), label='daily vector (bear)', zorder=3)
        bb = dict(boxstyle='round,pad=0.25', fc='white', ec='#bbbbbb', alpha=.93); xe -= a; xx -= a; px = r.c * (1 + r.ret_X1)
        ax.scatter([xe], [r.c], marker='^', s=150, color='#111111', zorder=5)
        ax.annotate(f"BUY {r.c:.2f}\n{r.t:%b %d %H:%M} 5m flip", (xe, r.c), xytext=(12, -46) if r.ret_X1 >= 0 else (-165, 28), textcoords='offset points', fontsize=9, bbox=bb, arrowprops=dict(arrowstyle='-', color='#888888', lw=.8), zorder=6)
        lab = f"OPEN {px:.2f}\nlast close" if r.open_X1 else f"EXIT {px:.2f}\n{r.exit_X1:%b %d}"
        ax.scatter([xx], [px], marker='o' if r.open_X1 else 'X', s=110, color='#111111', zorder=5)
        ax.annotate(lab, (xx, px), xytext=(-110, 24) if r.ret_X1 >= 0 else ((14, -48) if xx < len(sub) - 18 else (-110, -48)), textcoords='offset points', fontsize=9, bbox=bb, arrowprops=dict(arrowstyle='-', color='#888888', lw=.8), zorder=6)
        ticks = np.linspace(0, len(sub) - 1, 6).astype(int); ax.set_xticks(ticks); ax.set_xticklabels([sub.index[t].strftime('%b %d') for t in ticks], fontsize=8); ax.tick_params(axis='y', labelsize=8)
        tags = ('WEAK: ' + r['flags'] if r.WEAK else 'not weak' + (f" (1 flag: {r['flags']})" if r['flags'] else '')) + (' | HIGH VOL' if r.HIVOL else '')
        ax.set_title(f"{r.tk}  {r.ret_X1:+.1%}{' so far (open)' if r.open_X1 else ''}  held {r.hold_X1 / 78:.1f} days  peak {r.peak_X1:+.1%}\n{tags}", fontsize=10.5, loc='left'); ax.grid(alpha=.15)
        for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
    for ax in axes[len(Z):]: ax.axis('off')
    axes[0].legend(loc='upper left', fontsize=8, frameon=False)
    name = 'Tier A, daily pullback: weekly bull, daily bear, 4h + 1h bull, 5m long flip' if tier == 'A' else 'Tier B, 4h + daily rule: 4h bull with room above its line, daily flipped 1.5-4 months ago, 5m long flip'
    fig.suptitle(f"{name}. Last 6 trades through {last_bar:%b %d %Y} (newest first). Exit = 4h vector; 1h candles shown", fontsize=12, x=.01, ha='left')
    fig.text(.01, .005, "One position per stock. Tags: WEAK = 2+ of the expected-move channel's 5 flags (research: skip); HIGH VOL = daily ATR % or 22-day realized vol in the top fifth (research: better). Yahoo bars.", fontsize=9)
    plt.tight_layout(rect=(0, .02, 1, .96)); plt.savefig(path, dpi=120); plt.close(fig)
chart('A', '/home/claude/data968/tier_A_last6.png'); chart('B', '/home/claude/data968/tier_B_last6.png')
