"""753: do yields lead stocks out of crashes? (declared in IDEOLOGY.md before results)"""
import io, os, sys, pickle
import numpy as np, pandas as pd, requests

OUT = os.path.join(os.path.dirname(__file__), 'r753.pkl')


def fred(sid):
    u = f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}'
    d = pd.read_csv(io.StringIO(requests.get(u, timeout=60).text))
    d.columns = ['date', sid]
    d['date'] = pd.to_datetime(d['date'])
    d[sid] = pd.to_numeric(d[sid], errors='coerce')
    return d.set_index('date')[sid]


def load():
    cache = os.path.join(os.path.dirname(__file__), 'd753.pkl')
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    import yfinance as yf
    s = yf.download('^GSPC', start='1960-01-01', progress=False, auto_adjust=False)
    s = s['Close']
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    s.index = pd.to_datetime(s.index).tz_localize(None)
    D = pd.DataFrame({'spx': s})
    D['y10'] = fred('DGS10').reindex(D.index).ffill()
    D['y2'] = fred('DGS2').reindex(D.index).ffill()
    D = D[D.index >= '1962-01-02'].dropna(subset=['spx', 'y10'])
    D.to_pickle(cache)
    return D


def episodes(D, min_dd):
    p = D['spx'].values
    out, i, n = [], 0, len(p)
    runmax, pk = p[0], 0
    while i < n:
        if p[i] >= runmax:
            runmax, pk = p[i], i
            i += 1
            continue
        # in drawdown from pk; find recovery
        j = i
        while j < n and p[j] < runmax:
            j += 1
        seg = p[pk:j]
        t = pk + int(np.argmin(seg))
        dd = p[t] / runmax - 1
        if dd <= -min_dd:
            out.append(dict(pk=pk, T=t, rec=j if j < n else None, dd=dd))
        i = j
    return out


def era(d):
    y = d.year
    return '1962-99' if y < 2000 else ('2000-19' if y < 2020 else '2020-26')


def part_a(D, eps):
    idx = D.index
    rows = []
    for e in eps:
        pk, T = e['pk'], e['T']
        r = dict(peak=idx[pk].date(), trough=idx[T].date(), dd=e['dd'] * 100, era=era(idx[T]))
        for col in ['y10', 'y2']:
            y = D[col].values
            if np.isnan(y[pk]) or np.isnan(y[T]):
                r[col + '_type'] = None
                continue
            ch = (y[T] - y[pk]) * 100
            typ = 'FELL' if ch < 0 else 'ROSE'
            lo, hi = max(0, T - 252), min(len(y) - 1, T + 252)
            w = y[lo:hi + 1]
            k = int(np.nanargmin(w) if typ == 'FELL' else np.nanargmax(w))
            turn = lo + k
            r[col + '_ch'] = ch
            r[col + '_type'] = typ
            r[col + '_lag'] = turn - T
            r[col + '_turn'] = idx[turn].date()
            r[col + '_edge'] = turn in (lo, hi)
        rows.append(r)
    return pd.DataFrame(rows)


def part_b(D, eps, bp):
    idx, p, y = D.index, D['spx'].values, D['y10'].values
    n = len(p)
    rows = []
    for e in eps:
        pk, T = e['pk'], e['T']
        end = e['rec'] if e['rec'] is not None else n
        pkv = p[pk]
        # arming day
        arm = next((k for k in range(pk, end) if p[k] / pkv - 1 <= -0.10), None)
        if arm is None:
            continue
        dirn = np.sign(y[arm] - y[pk]) or -1.0  # crash direction of the 10y
        # YIELD signal: >= bp off running extreme since peak, against the crash direction
        ysig = None
        ext = y[pk]
        for k in range(pk, end):
            ext = min(ext, y[k]) if dirn < 0 else max(ext, y[k])
            if k > arm and (y[k] - ext) * 100 * (-dirn) >= bp:
                ysig = k
                break
        ssig = None
        low = p[pk]
        for k in range(pk, end):
            low = min(low, p[k])
            if k > arm and p[k] / low - 1 >= 0.10:
                ssig = k
                break
        r = dict(peak=idx[pk].date(), trough=idx[T].date(), dd=e['dd'] * 100, era=era(idx[T]),
                 ytype='FELL' if dirn < 0 else 'ROSE')
        for nm, s in [('Y', ysig), ('S', ssig)]:
            if s is None:
                r[nm + '_rel'] = np.nan
                continue
            r[nm + '_date'] = idx[s].date()
            r[nm + '_rel'] = s - T
            r[nm + '_further'] = (min(p[s:max(s, T) + 1].min(), p[s]) / p[s] - 1) * 100 if s <= T else 0.0
            for h in (126, 252):
                r[f'{nm}_r{h}'] = (p[s + h] / p[s] - 1) * 100 if s + h < n else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    D = load()
    print(f'data {D.index[0].date()} .. {D.index[-1].date()}  n={len(D)}')
    pd.set_option('display.width', 250, 'display.max_columns', 40, 'display.max_rows', 200)

    eps15 = episodes(D, 0.15)
    A = part_a(D, eps15)
    print('\n=== A: yield turn vs S&P trough (episodes with DD >= 15%) ===')
    print(A[['peak', 'trough', 'dd', 'y10_ch', 'y10_type', 'y10_turn', 'y10_lag', 'y10_edge',
             'y2_ch', 'y2_type', 'y2_turn', 'y2_lag', 'y2_edge']].round(1).to_string(index=False))
    for col in ['y10', 'y2']:
        a = A.dropna(subset=[col + '_type'])
        print(f'\n{col}: median lag {a[col+"_lag"].median():+.0f}d, yield turned first {(a[col+"_lag"]<0).mean()*100:.0f}% (n={len(a)})')
        for g, x in a.groupby(col + '_type'):
            print(f'   {g}: n={len(x)} median lag {x[col+"_lag"].median():+.0f}d, first {(x[col+"_lag"]<0).mean()*100:.0f}%, '
                  f'within +-20d {(x[col+"_lag"].abs()<=20).mean()*100:.0f}%')
        for g, x in a.groupby('era'):
            print(f'   {g}: n={len(x)} median lag {x[col+"_lag"].median():+.0f}d, first {(x[col+"_lag"]<0).mean()*100:.0f}%')

    eps10 = episodes(D, 0.10)
    res = {'A': A}
    for bp in (25, 50):
        B = part_b(D, eps10, bp)
        res[f'B{bp}'] = B
        print(f'\n=== B: causal signals, episodes reaching -10% (n={len(B)}), YIELD{bp} vs SPX10 ===')
        cols = ['peak', 'trough', 'dd', 'ytype', 'Y_date', 'Y_rel', 'Y_further', 'Y_r126', 'Y_r252',
                'S_date', 'S_rel', 'S_further', 'S_r126', 'S_r252']
        print(B[[c for c in cols if c in B]].round(1).to_string(index=False))

        def summ(x, tag):
            both = x.dropna(subset=['Y_rel', 'S_rel'])
            yfirst = (both['Y_rel'] < both['S_rel']).mean() * 100 if len(both) else np.nan
            print(f'  {tag:8s} n={len(x):2d} Y fired {x["Y_rel"].notna().sum():2d} S fired {x["S_rel"].notna().sum():2d} | '
                  f'Y before S {yfirst:4.0f}% | Y before trough {(x["Y_rel"]<0).sum():2d} | '
                  f'median rel Y {x["Y_rel"].median():+5.0f}d S {x["S_rel"].median():+5.0f}d | '
                  f'further DD Y {x["Y_further"].median():5.1f}% S {x["S_further"].median():5.1f}% | '
                  f'+126d Y {x["Y_r126"].median():5.1f}% S {x["S_r126"].median():5.1f}% | '
                  f'+252d Y {x["Y_r252"].median():5.1f}% S {x["S_r252"].median():5.1f}%')
        summ(B, 'ALL')
        for g, x in B.groupby('ytype'):
            summ(x, g)
        for g, x in B.groupby('era'):
            summ(x, g)
    pickle.dump(res, open(OUT, 'wb'))


if __name__ == '__main__':
    main()
