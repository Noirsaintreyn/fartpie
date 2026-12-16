"""Report 748b (IDEOLOGY 748b): government-stake events on the daily vector."""
import sys, numpy as np, pandas as pd, yfinance as yf, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
from report_748_gov_stakes import EV, COST
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'

def trades(d, reg, start=None, end=None):
    out = []
    for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
        if (start is not None and d.index[i] < start) or (end is not None and d.index[i] >= end): continue
        k = i + 1
        while k < len(d) and reg[k] == 1: k += 1
        op = k >= len(d); k = min(k, len(d) - 1); out.append((d.index[i], d.index[k], d.close.iloc[k] / d.close.iloc[i] - 1 - 2 * COST, op))
    return out

if __name__ == '__main__':
    R = pd.read_pickle(SP + 'r748.pkl'); cache = {}; rows = []; pre_all = []; post_all = []
    for (tk, dstr, what), (_, r) in zip(EV, R.iterrows()):
        if tk not in cache:
            d = yf.Ticker(tk).history(period='6y', interval='1d', auto_adjust=False); d.index = d.index.tz_localize(None).normalize()
            d = d.rename(columns=str.lower)[['open', 'high', 'low', 'close']].dropna(); d = d[d.index < pd.Timestamp('2026-12-16')]
            cache[tk] = (d, np.asarray(run_state_machine(d.assign(datetime=d.index))[0]))
        d, reg = cache[tk]; nd = pd.Timestamp(r.news_bar).normalize() if pd.notna(r.get('news_bar')) else pd.Timestamp(dstr)
        i = d.index.searchsorted(nd); row = dict(tk=tk, d=dstr, what=what, state_news='BULL' if reg[i] == 1 else 'bear')
        if reg[i] == 1: j = i
        else:
            j = i + 1
            while j < len(d) and j <= i + 10 and not (reg[j] == 1 and reg[j - 1] != 1): j += 1
            j = j if j < len(d) and j <= i + 10 else None
        if j is not None:
            k = j + 1
            while k < len(d) and reg[k] == 1: k += 1
            op = k >= len(d); k = min(k, len(d) - 1); row.update(inn=d.index[j], px=d.close.iloc[j], out=d.index[k], net=d.close.iloc[k] / d.close.iloc[j] - 1 - 2 * COST, open_=op, days=k - j)
        po = trades(d, reg, start=nd); row['post_n'] = len(po); row['post_sum'] = float(np.prod([1 + t[2] for t in po]) - 1) if po else 0.0
        pr = trades(d, reg, start=nd - pd.Timedelta(days=730), end=nd); pre_all += [t[2] for t in pr]; post_all += [t[2] for t in po]
        row['now_state'] = 'BULL' if reg[-1] == 1 else 'bear'; rows.append(row)
    X = pd.DataFrame(rows)
    print('748b daily vector after each government-stake announcement (entry = news-day close, or first daily bull flip within 10 sessions):')
    for _, r in X.iterrows():
        s = f"  {r.tk:9s} {r.d} {r.what:28s} daily at news {r.state_news:4s} | "
        s += (f"in {r.inn:%Y-%m-%d} @ {r.px:.2f} -> out {r.out:%Y-%m-%d} ({r.days} days) net {r.net:+.1%}{' OPEN' if r.open_ else ''}" if pd.notna(r.get('inn')) else 'no daily bull within 10 sessions')
        s += f" | all daily flip trades since news: {r.post_n}, compounded {r.post_sum:+.0%} | daily now {r.now_state}"; print(s)
    x = X.net.dropna(); print(f"\n  NEWS_D: n {len(x)} mean {x.mean():+.1%} median {x.median():+.1%} win {(x > 0).mean():.0%}, median hold {X.days.dropna().median():.0f} days")
    a, b = np.array(post_all), np.array(pre_all); print(f"  daily flips AFTER the news (same names): n {len(a)} mean {a.mean():+.1%} median {np.median(a):+.1%} win {(a > 0).mean():.0%} | 2 years BEFORE the news: n {len(b)} mean {b.mean():+.1%} median {np.median(b):+.1%} win {(b > 0).mean():.0%}")
    E = pd.read_pickle(SP + 'e705.pkl'); E['t'] = pd.to_datetime(E.t).dt.tz_localize(None) if pd.to_datetime(E.t).dt.tz is not None else pd.to_datetime(E.t); e = E[E.t >= '2025-07-01'].net
    print(f"  S&P daily flips since Jul 2025 (e705): n {len(e)} mean {e.mean():+.1%} median {e.median():+.1%} win {(e > 0).mean():.0%}")
