"""Report 748 (IDEOLOGY 748): government-stake announcements - 1h / 4h vector trades right after the news, vs ordinary flips on the same names."""
import sys, numpy as np, pandas as pd, yfinance as yf, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
COST = 0.001
EV = [('MP', '2025-07-10', 'DoD $400M preferred'), ('INTC', '2025-08-22', '9.9% equity'), ('LAC', '2025-09-30', '5% warrants (report)'), ('CRML', '2025-10-06', 'stake talks report (denied)'),
      ('TMQ', '2025-10-06', '10% + warrants (after close)'), ('CCJ', '2025-10-28', 'Westinghouse deal'), ('010130.KS', '2025-12-15', 'Korea Zinc JV ~10%'), ('LHX', '2026-01-13', '$1B in missile unit'),
      ('USAR', '2026-01-26', 'equity + warrants'), ('SYR.AX', '2026-03-26', 'DFC ~20% stake'), ('QBTS', '2026-05-21', 'quantum LOI'), ('RGTI', '2026-05-21', 'quantum LOI'), ('INFQ', '2026-05-21', 'quantum LOI'),
      ('IBM', '2026-05-21', 'quantum LOI $1B'), ('GFS', '2026-05-21', 'foundry LOI'), ('GFS', '2026-07-30', 'Commerce chip stake'), ('ALMU', '2026-07-30', 'Commerce chip stake'), ('GFS', '2026-10-14', 'US-Japan ~4% stake')]

def bars(tk):
    h = yf.Ticker(tk).history(period='730d', interval='1h', auto_adjust=False); h.index = h.index.tz_localize(None)
    h = h.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']].dropna(); h = h[h.close > 0]
    h['day'] = h.index.normalize(); h['k'] = h.groupby('day').cumcount() // 4
    B4 = h.groupby(['day', 'k']).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), t=('open', lambda x: x.index[-1])).set_index('t').sort_index()
    return h, B4

def reg_of(B):
    return np.asarray(run_state_machine(B[['open', 'high', 'low', 'close']].assign(datetime=B.index))[0])

def trade(B, reg, t0, max_days=10):
    """enter at the first close at/after t0 where state is bull (the bar's own close) - if bull at t0 enter there, else the first bull flip within max_days; exit at the close of the bar ending the state"""
    i = B.index.searchsorted(t0)
    if i >= len(B): return None
    lim = B.index[i] + pd.Timedelta(days=max_days * 1.45)
    if reg[i] != 1:
        j = i + 1
        while j < len(B) and B.index[j] <= lim and not (reg[j] == 1 and reg[j - 1] != 1): j += 1
        if j >= len(B) or B.index[j] > lim: return None
        i = j
    k = i + 1
    while k < len(B) and reg[k] == 1: k += 1
    open_ = k >= len(B); k = min(k, len(B) - 1)
    return B.index[i], B.close.iloc[i], B.index[k], B.close.iloc[k], B.close.iloc[k] / B.close.iloc[i] - 1 - 2 * COST, open_

def all_flips(B, reg, start):
    out = []
    for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
        if B.index[i] < start: continue
        k = i + 1
        while k < len(B) and reg[k] == 1: k += 1
        if k >= len(B): continue
        out.append(B.close.iloc[k] / B.close.iloc[i] - 1 - 2 * COST)
    return out

if __name__ == '__main__':
    cache = {}; rows = []; base1, base4 = [], []
    for tk, d, what in EV:
        if tk not in cache:
            h, B4 = bars(tk); cache[tk] = (h, B4, reg_of(h[['open', 'high', 'low', 'close']]), reg_of(B4))
            base1 += all_flips(h, cache[tk][2], pd.Timestamp('2025-07-01')); base4 += all_flips(B4, cache[tk][3], pd.Timestamp('2025-07-01'))
        h, B4, r1, r4 = cache[tk]; D = pd.Timestamp(d)
        v20 = h.volume[h.index < D].tail(20 * 7).mean(); W = h[(h.index >= D)].head(3 * 7)
        sp = W[W.volume >= 4 * v20]; nb = sp.index[0] if len(sp) else (W.index[0] if len(W) else None)
        if nb is None: rows.append(dict(tk=tk, d=d, what=what, note='no bars')); continue
        nbc = h.close.loc[nb]; pre = h.close[h.index < D].iloc[-1] if (h.index < D).any() else np.nan
        after = h[h.index >= nb]; pk = after.high.idxmax(); r = dict(tk=tk, d=d, what=what, news_bar=nb, spike=len(sp) > 0, jump=nbc / pre - 1, peak=after.high.max() / nbc - 1, peak_day=pk, to_now=h.close.iloc[-1] / nbc - 1)
        for tag, B, reg in (('1h', h, r1), ('4h', B4, r4)):
            t = trade(B, reg, nb if tag == '1h' else nb + pd.Timedelta(minutes=1))
            if t: r.update({f'{tag}_in': t[0], f'{tag}_px': t[1], f'{tag}_out': t[2], f'{tag}_net': t[4], f'{tag}_open': t[5], f'{tag}_bull_at_news': reg[B.index.searchsorted(nb if tag == '1h' else nb + pd.Timedelta(minutes=1))] == 1 if B.index.searchsorted(nb) < len(B) else None})
        rows.append(r)
    R = pd.DataFrame(rows); pd.set_option('display.width', 250)
    print('748 per event (prices in local currency; news bar = first 1h bar with >= 4x volume):')
    for _, r in R.iterrows():
        if 'news_bar' not in r or pd.isna(r.get('news_bar')): print(f"  {r.tk:9s} {r.d} {r.what}: {r.get('note', '')}"); continue
        s = f"  {r.tk:9s} {r.d} {r.what:28s} news bar {r.news_bar:%m-%d %H:%M}{'' if r.spike else ' (no spike)'} jump {r.jump:+.0%} | peak {r.peak:+.0%} on {r.peak_day:%Y-%m-%d} | news bar -> now {r.to_now:+.0%}"
        for tag in ('1h', '4h'):
            if pd.notna(r.get(f'{tag}_in')): s += f"\n      {tag}: {'bull at news' if r.get(f'{tag}_bull_at_news') else 'waited for flip'} in {r[f'{tag}_in']:%m-%d %H:%M} @ {r[f'{tag}_px']:.2f} -> out {r[f'{tag}_out']:%m-%d %H:%M} net {r[f'{tag}_net']:+.1%}{' (still open)' if r[f'{tag}_open'] else ''}"
            else: s += f"\n      {tag}: no bull state within 10 sessions"
        print(s)
    for tag, base in (('1h', base1), ('4h', base4)):
        x = R[f'{tag}_net'].dropna(); b = np.array(base)
        print(f"\n  {tag}: news trades n {len(x)} mean {x.mean():+.1%} median {x.median():+.1%} win {(x > 0).mean():.0%} | all {tag} bull flips on these names since Jul 2025: n {len(b)} mean {b.mean():+.1%} median {np.median(b):+.1%} win {(b > 0).mean():.0%}")
    print(f"  news bar -> peak: median {R.peak.median():+.0%}, peak reached a median {((R.peak_day - R.news_bar).dt.days).median():.0f} days after the news; news bar -> now: median {R.to_now.median():+.0%}, positive in {(R.to_now > 0).mean():.0%}")
    R.to_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/r748.pkl')
