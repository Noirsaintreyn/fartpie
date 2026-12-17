"""MORNING NEWS REPORT (Dec 17 2026, Rey: the Morning Report as a wire-service news report with all available information).
article(LS, A, rows, meta, E, P, cal, fetch) -> dict(headline, dek, dateline, sections=[dict(title, paras=[...])], overlay, events)
Sources: Yahoo (futures, global indexes, rates, dollar, oil, gold, bitcoin, VIX, option chains), FRED (2y / 10y yields, 5y breakeven, WTI,
NY Fed Weekly Economic Index), Helious (news feed, US calendar), the screener's own rows (premarket moves, vector states), the backtest tables
live_data/overlay_stats.json (research 757b-e) and live_data/event_stats.json (research 758). Every piece degrades to nothing when a feed is down.
Context only: nothing here changes a trade."""
import io, os, re, json, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MKT = {'ES=F': 'S&P 500 futures', 'NQ=F': 'Nasdaq 100 futures', 'YM=F': 'Dow futures', 'RTY=F': 'Russell 2000 futures'}
GLOBAL = {'^N225': "Japan's Nikkei", '^HSI': "Hong Kong's Hang Seng", '^GDAXI': "Germany's DAX", '^FTSE': "London's FTSE 100", '^STOXX50E': 'the Euro STOXX 50'}
CROSS = ['^TNX', 'DX-Y.NYB', 'CL=F', 'GC=F', 'BTC-USD', '^VIX']
CASH = ['SPY', 'QQQ', 'IWM', 'DIA']
FED = re.compile(r'\b(Fed|FOMC|Powell|Waller|Williams|Jefferson|Bowman|Barr|Cook|Kugler|Miran|Goolsbee|Logan|Daly|Hammack|Musalem|Schmid|Kashkari|Bostic|Barkin|Collins|Harker|rate cut|rate hike|monetary policy)\b', re.I)
DEALRX = re.compile(r'\b(acquire|acquisition|merger|merge|buyout|takeover|deal|stake|to buy|agrees to)\b', re.I)


def _t(ts):
    t = pd.Timestamp(ts).tz_convert('America/New_York'); return f"{t:%-I:%M} {'a.m.' if t.hour < 12 else 'p.m.'}"


def _pc(v, d=1):
    return '' if v is None or v != v else (f"{v:+.{d}f}%").replace('-', '−')


def _load(name):
    try: return json.load(open(os.path.join(HERE, 'live_data', name)))
    except Exception: return {}


def _yf(tickers, period='1y'):
    import yfinance as yf
    d = yf.download(tickers, period=period, interval='1d', progress=False, auto_adjust=True, group_by='ticker')
    out = {}
    for t in tickers:
        try:
            x = d[t].dropna(how='all').copy(); x.index = pd.DatetimeIndex(x.index).tz_localize(None) if pd.DatetimeIndex(x.index).tz is not None else pd.DatetimeIndex(x.index)
            if len(x): out[t] = x
        except Exception: pass
    return out


def _fred(sid):
    import requests
    t = requests.get(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}', timeout=30).text
    d = pd.read_csv(io.StringIO(t)); d.columns = ['date', sid]; d['date'] = pd.to_datetime(d['date']); d[sid] = pd.to_numeric(d[sid], errors='coerce')
    return d.set_index('date')[sid].dropna()


def _chg(x, today):
    """latest vs prior session close; for futures the latest row is today's live price"""
    c = x['Close'].dropna()
    if len(c) < 2: return None, None
    return float(c.iloc[-1]), float(c.iloc[-1] / c.iloc[-2] - 1) * 100


# ================================================================ overlay (research 757b-e): the backdrop, not a selector
def overlay(LS, rows, Y, fetch=True):
    """grade 0-4 for the large-cap book, dispersion, the 4 macro measures, high-prob warning; plus what history says for this state"""
    out = dict(ok=False)
    if not fetch: return out
    try:
        spy = Y['SPY']; D = spy.reset_index(); D.columns = ['dt'] + [c.lower() for c in D.columns[1:]]
        now = LS.now_et(); D = D[D.dt < now.normalize()] if now.hour < 16 else D                       # completed sessions only
        spybull = int(LS.vec(D[['dt', 'open', 'high', 'low', 'close']]).reg.iloc[-1] == 1)
        vx = Y['^VIX']['Close'].dropna(); vx = vx[vx.index < now.normalize()] if now.hour < 16 else vx; vixcalm = int(vx.iloc[-1] <= vx.iloc[-20:].mean())
        idx = pd.DatetimeIndex(D.dt); sc = pd.Series(D.close.values, index=idx)
        y2, y10, be5, wti = (_fred(s).reindex(idx).ffill() for s in ('DGS2', 'DGS10', 'T5YIE', 'DCOILWTICO'))
        rv = (y2.diff() * 100).rolling(20).std(); ratevol = int(rv.iloc[-1] > rv.iloc[-252:].median())
        corr = float(sc.pct_change().rolling(63).corr(y10.diff()).iloc[-1]); discount = int(corr < 0)
        w = _fred('WEI'); w = w[w.index <= now.normalize() - pd.Timedelta(days=6)]; growth_slow = int(w.iloc[-1] - w.iloc[-14] < 0)
        inflrisk = int((be5.iloc[-1] - be5.iloc[-64] > 0) and (wti.iloc[-1] - wti.iloc[-64] > 0))
        grade = spybull + vixcalm + (1 - growth_slow) + (1 - inflrisk); inten = ratevol + discount + growth_slow + inflrisk
        out.update(ok=True, spybull=spybull, vixcalm=vixcalm, vix=float(vx.iloc[-1]), vix20=float(vx.iloc[-20:].mean()), ratevol=ratevol, rv2=float(rv.iloc[-1]), discount=discount, corr=corr,
                   growth_slow=growth_slow, wei=float(w.iloc[-1]), wei13=float(w.iloc[-1] - w.iloc[-14]), inflrisk=inflrisk, grade=grade, intensity=inten, both=int(growth_slow and inflrisk))
        try:                                                                                            # dispersion of the screener universe (755 / 757d)
            U = sorted({r['base'] for r in rows if r.get('track') == '15m' and r.get('base') not in ('QQQ', 'SPY')})
            if len(U) < 30: raise ValueError('universe too small')
            Z = _yf(U, '2y'); C = pd.DataFrame({t: z['Close'] for t, z in Z.items()}); C = C[C.index < now.normalize()] if now.hour < 16 else C
            r21 = C / C.shift(21) - 1; ds = r21.std(axis=1).where(r21.notna().sum(axis=1) >= 30)
            out.update(disp=float(ds.iloc[-1]), disp_med=float(ds.iloc[-252:].median()), disp_low=int(ds.iloc[-1] < ds.iloc[-252:].median()))
        except Exception as ex: print(f'  ! overlay dispersion: {str(ex)[:60]}')
        try:                                                                                            # 759: high yield vs Treasuries, 21 days (helped the large-cap book in every era)
            Z = _yf(['HYG', 'IEF'], '6mo'); h = np.log(Z['HYG']['Close'] / Z['IEF']['Close']).dropna(); h = h[h.index < now.normalize()] if now.hour < 16 else h
            out.update(hyief=float(h.iloc[-1] - h.iloc[-22]) * 100)
        except Exception as ex: print(f'  ! overlay credit: {str(ex)[:60]}')
        try:                                                                                            # 765: QQQ HAR relief (frozen-669 HAR forecast below the 22-day Garman-Klass vol, i.e. right after a vol spike)
            z = Y['QQQ'].dropna(); z = z[z.index < now.normalize()] if now.hour < 16 else z
            gk = (0.5 * np.log(z['High'] / z['Low']) ** 2 - (2 * np.log(2) - 1) * np.log(z['Close'] / z['Open']) ** 2).clip(lower=1e-8)
            hf = np.exp(-0.633 + 0.111 * np.log(np.sqrt(gk)) + 0.228 * np.log(np.sqrt(gk.rolling(5).mean())) + 0.493 * np.log(np.sqrt(gk.rolling(22).mean())))
            out.update(har_relief=int(hf.iloc[-1] < np.sqrt(gk.rolling(22).mean()).iloc[-1]), har_ratio=float(hf.iloc[-1] / np.sqrt(gk.rolling(22).mean()).iloc[-1]))
        except Exception as ex: print(f'  ! overlay har: {str(ex)[:60]}')
        try:                                                                                            # 775/776: the 10-year (IEF) against its WEEKLY vector, completed weeks only
            d = _yf(['IEF'], '5y')['IEF'].dropna(); d = d[d.index < now.normalize()] if now.hour < 16 else d
            w = d.resample('W-FRI').agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'}).dropna()
            if w.index[-1].normalize() > d.index[-1].normalize(): w = w.iloc[:-1]                       # this week is not finished
            V = LS.vec(pd.DataFrame({'dt': w.index, 'open': w.Open.values, 'high': w.High.values, 'low': w.Low.values, 'close': w.Close.values})).iloc[-1]
            out.update(bondw=int(V.reg == 1), ief_trig=float(V.trig) if V.reg != 1 else None, ief_stop=float(V['stop']) if V.reg == 1 else None, ief_wk=str(w.index[-1].date()))
        except Exception as ex: print(f'  ! overlay 10-year: {str(ex)[:60]}')
        try:                                                                                            # 759/776: Baa corporate spread vs the 10-year, 21-day change (tightening = +)
            b = _fred('BAA10Y'); b = b[b.index < now.normalize()] if now.hour < 16 else b
            out.update(crtight=int(b.iloc[-1] - b.iloc[-22] < 0), baa21=float(b.iloc[-1] - b.iloc[-22]))
        except Exception as ex: print(f'  ! overlay baa: {str(ex)[:60]}')
        try: out.update(isi=_isi(now))                                                                  # 760: inflation surprise index (helped the high-prob picks in every era when < 0)
        except Exception as ex: print(f'  ! overlay isi: {str(ex)[:60]}')
        S = _load('overlay_stats.json'); key = f"{ratevol}{discount}{growth_slow}{inflrisk}"
        out['hist'] = dict(combo=(S.get('combo') or {}).get(key), intensity=(S.get('intensity') or {}).get(str(inten)), all=S.get('all'),
                           grade=(S.get('grade_taken') or {}).get(str(grade)), disp_edge=S.get('disp_low_edge'), hp_both=S.get('hp_both_on'))
        out['tables'] = dict(grade=S.get('grade_taken'), grade_win=S.get('grade_win'), intensity={k: dict(spy63=v.get('spy63'), up63=v.get('up63'), days=v.get('days')) for k, v in (S.get('intensity') or {}).items()},
                             breadth=S.get('breadth_hp'))
        try:                                                                                            # 759 / 764: S&P breadth from the high-prob bot's daily scan
            br = pd.Series((json.load(open(os.path.join(getattr(LS, 'LIVE', 'live'), 'highprob_state.json'))).get('breadth') or {})).sort_index()
            if len(br) >= 60: out.update(breadth=float(br.iloc[-1]), breadth_med=float(br.iloc[-252:].median()), breadth_low=int(br.iloc[-1] < br.iloc[-252:].median()), breadth_asof=str(br.index[-1]))
        except Exception as ex: print(f'  ! overlay breadth: {str(ex)[:60]}')
    except Exception as ex: print(f'  ! overlay: {str(ex)[:80]}'); out['error'] = str(ex)[:120]
    return out


def _fred_key():
    k = os.getenv('FRED_API_KEY')
    if k: return k
    try: return re.search(r"FRED_API_KEY[^\n]*?['\"]([0-9a-f]{32})['\"]", open(os.path.join(HERE, 'backend.py')).read()).group(1)
    except Exception: return None


def _isi(now, tau=30.0):
    """research 760 inflation surprise index from first releases (ALFRED): CPI and core CPI m/m vs the mean of the prior 3 releases, z by the last 24 surprises, decayed 30 days"""
    import requests
    key = _fred_key(); tot = 0.0
    for sid in ('CPIAUCSL', 'CPILFESL'):
        j = requests.get('https://api.stlouisfed.org/fred/series/observations', params=dict(series_id=sid, api_key=key, file_type='json', output_type=1, observation_start='2012-01-01',
                                                                                           realtime_start='2012-01-01', realtime_end='9999-12-31', limit=100000), timeout=60).json()
        V = pd.DataFrame(j['observations']); V['date'] = pd.to_datetime(V['date']); V['rs'] = pd.to_datetime(V['realtime_start']); V['re'] = pd.to_datetime(V['realtime_end'].replace('9999-12-31', '2262-01-01'))
        V['value'] = pd.to_numeric(V['value'], errors='coerce'); V = V.dropna(subset=['value']); first = V.groupby('date').rs.min(); dates = sorted(first.index); rows = []
        for i in range(4, len(dates)):
            t = dates[i]; r = first[t]; vin = V[(V.rs <= r) & (V.re > r)].set_index('date').value; need = dates[i - 4:i + 1]
            if not all(x in vin.index for x in need): continue
            v = vin.reindex(need).values; tr = v[1:] / v[:-1] - 1; rows.append((r, tr[-1] - tr[:-1].mean()))
        R = pd.DataFrame(rows, columns=['rel', 'sur']); R['z'] = R.sur / R.sur.shift(1).rolling(24, min_periods=12).std(); R = R.dropna()
        age = (now.normalize() - R.rel).dt.days.values; tot += float((R.z.values * np.exp(-age / tau))[age >= 0].sum())
    return tot


def overlay_paras(O):
    if not O.get('ok'): return ['The regime read was unavailable this morning.']
    H = O.get('hist') or {}; c = H.get('combo') or {}; a = H.get('all') or {}; g = H.get('grade')
    favs = [('SPY’s daily vector is bull' if O['spybull'] else 'SPY’s daily vector is bear'), (f"the VIX ({O['vix']:.1f}) is {'at or below' if O['vixcalm'] else 'above'} its 20-day average ({O['vix20']:.1f})"),
            ('growth is not slowing' if not O['growth_slow'] else f"the NY Fed’s weekly economic index is lower than 13 weeks ago ({O['wei13']:+.2f})"),
            ('there is no energy-led inflation pressure' if not O['inflrisk'] else 'breakevens and oil are both rising (energy-led inflation risk)')]
    p1 = (f"The large-cap book’s conditions grade {O['grade']} of 4: " + '; '.join(favs) + '.')
    if g: p1 += f" Trades the live book took at grade {O['grade']} averaged {_pc(g[0], 2)} since 2019 and {_pc(g[1], 2)} in 2024-26."
    if 'disp_low' in O:
        p1 += (f" Dispersion across the screener’s names is low ({O['disp']:.3f} against a one-year median of {O['disp_med']:.3f}), the one read that helped the book in every era since 2019 (about +0.3% to +0.4% a trade)."
               if O['disp_low'] else f" Dispersion is high ({O['disp']:.3f} against {O['disp_med']:.3f}); low dispersion has been worth about +0.35% a trade, so this read is not helping today.")
    if O.get('hyief') is not None:
        p1 += (f" Credit: high yield has {'beaten' if O['hyief'] > 0 else 'lagged'} Treasuries by {abs(O['hyief']):.1f}% over the past month (HYG against IEF); "
               f"when it beats them, the book's trades averaged 0.2 to 0.4 points more in every era since 2019, so this read is {'helping' if O['hyief'] > 0 else 'not helping'} today.")
    if O.get('har_relief') is not None:
        p1 += (f" Volatility: a HAR model of the Nasdaq 100 ETF expects volatility {'below' if O['har_relief'] else 'above'} its 22-day level ({O['har_ratio']:.2f}×); "
               f"on relief days, about one in nine and usually right after a volatility spike, the book's trades averaged +0.73% against +0.33% otherwise, better in every era since 2019, so this read is {'helping' if O['har_relief'] else 'not helping'} today.")
    tape = ('stocks and yields are moving together, a growth-scare tape' if not O['discount'] else 'stocks fall when yields rise, a discount-rate tape')
    p2 = (f"Macro intensity is {O['intensity']} of 4: rates are {'jumpy' if O['ratevol'] else 'calm'} (2-year yield moves {O['rv2']:.1f} bp a day), {tape} (63-day correlation {O['corr']:+.2f}), "
          f"growth is {'slowing' if O['growth_slow'] else 'steady or improving'}, and energy-led inflation risk is {'on' if O['inflrisk'] else 'off'}.")
    if c and c.get('days'):
        p2 += (f" Since 2009 this exact mix has come up on {c['days']} trading days; the S&P 500 rose {_pc(c['spy21'])} over the next month ({c['up21']}% of the time) and {_pc(c['spy63'])} over three months ({c['up63']}%), "
               f"against {_pc(a.get('spy21'))} and {_pc(a.get('spy63'))} on all days.")
        if c.get('live') is not None: p2 += f" Screener candidates in this mix averaged {_pc(c['live'], 2)} a trade (all: {_pc(a.get('live'), 2)})."
    p3 = (("Warning for the high-prob bot: growth is slowing and energy-led inflation risk is on together. In that state its learner’s top picks lost money in every era since 2018 (" + ', '.join(_pc(v) for v in (H.get('hp_both') or {}).get('both', [])) + ").")
          if O['both'] else "No warning for the high-prob bot: growth slowing and energy-led inflation risk are not both on (when they are, its top picks have lost money in every era).")
    if O.get('isi') is not None:
        p3 += (f" Inflation surprises are running {'hot' if O['isi'] > 0 else 'cool'} (index {O['isi']:+.2f} from the latest CPI and core CPI first releases against their recent trend); "
               f"cooler-than-trend readings have helped the high-prob picks in every era since 2018 (by 1.5 to 9.4 points a trade), so this read is {'not helping' if O['isi'] > 0 else 'helping'} today.")
    if O.get('breadth') is not None:
        p3 += (f" Breadth: {O['breadth'] * 100:.0f}% of S&P daily vectors are bull (one-year median {O['breadth_med'] * 100:.0f}%), so breadth is {'low' if O['breadth_low'] else 'high'}; "
               f"daily flips made in low breadth have beaten those made in high breadth in every era since 2018, picked by the bot or not (its picks by 1.7 to 6.4 points), so this read is {'helping' if O['breadth_low'] else 'not helping'} today.")
    return [p1, p2, p3]


# ================================================================ events (research 758)
def implied_move(tk, when, now):
    """ATM straddle of the first Yahoo expiry on or after the event, as a share of spot: (pct, dollars, expiry) or None"""
    try:
        import yfinance as yf
        T = yf.Ticker(tk); ex = [pd.Timestamp(e) for e in (T.options or [])]
        ex = [e for e in ex if e.normalize() >= pd.Timestamp(when).normalize()]
        if not ex: return None
        e0 = min(ex); ch = T.option_chain(f'{e0:%Y-%m-%d}'); S = float(T.fast_info['last_price'])
        def mid(df):
            k = df.iloc[(df.strike - S).abs().argsort()[:1]]; b, a, l = float(k.bid.iloc[0] or 0), float(k.ask.iloc[0] or 0), float(k.lastPrice.iloc[0] or 0)
            return (b + a) / 2 if b > 0 and a > 0 else l
        st = mid(ch.calls) + mid(ch.puts)
        return (st / S * 100, st, f'{e0:%b %d}') if st > 0 and S > 0 else None
    except Exception as ex: print(f'  ! implied move {tk}: {str(ex)[:60]}'); return None


def _h4_state(LS, H):
    try:
        m = H.dt.dt.hour * 60 + H.dt.dt.minute; R = H[(m >= LS.RTH0) & (m < LS.RTH1)].copy()
        b = np.where(R.dt.dt.hour * 60 + R.dt.dt.minute < 810, 0, 1)
        B = R.groupby([R.dt.dt.normalize().values, b]).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'))
        B['dt'] = [d + pd.Timedelta(hours=13, minutes=30) if k == 0 else d + pd.Timedelta(hours=16) for d, k in B.index]; B = B.reset_index(drop=True); return int(LS.vec(B[['dt', 'open', 'high', 'low', 'close']]).reg.iloc[-1]) if len(B) >= 30 else None
    except Exception: return None


def event_line(LS, p, r, O, now, fetch=True, sink=None):
    """one paragraph for a held name with earnings (or deal news) ahead: implied move + what history says for this vector state, grade and 1h/4h context"""
    ES = _load('event_stats.json'); evs = []
    try: evs = [e for e in LS.earn_events(p['tk']) if not e[2] and e[0] > now] if fetch else []
    except Exception: pass
    nxt = min(evs, key=lambda e: e[0]) if evs else None
    deal = next((n for n in p.get('news', []) if DEALRX.search(n.get('title', ''))), None)
    if nxt is None and deal is None: return None
    s15 = p['read'].get('t15') == 'up'; s1 = p['read'].get('t1h') == 'up'; s4 = _h4_state(LS, r['H']) == 1 if r is not None and r.get('H') is not None else False
    g = O.get('grade'); gb = None if g is None else ('0-1' if g <= 1 else '2' if g == 2 else '3-4'); mtf = int(s1 and s4)
    out = []
    if nxt is not None and (nxt[0] - now).days <= 10:
        when = f"{nxt[0]:%A, %B %d}" + (' after the close' if nxt[1] else ' before the open')
        s = f"{p['tk']} reports {when}."
        im = implied_move(p['tk'], nxt[0].normalize() + pd.Timedelta(days=1) if nxt[1] else nxt[0].normalize(), now) if fetch else None   # an expiry that settles after the reaction
        if im: s += f" Options price a move of about ±{im[0]:.1f}% (±${im[1]:.2f}) through the {im[2]} expiry."
        c = ES.get(f"EARN|bull15|g{gb}|mtf{mtf}") if s15 and gb else None
        if c and c.get('n'):
            s += (f" History (54 large caps, 2018-26): a stock above its 15-minute vector into earnings at grade {gb} with the hourly and 4-hour {'both bull' if mtf else 'not both bull'} "
                  f"moved {_pc(c['react'] * 100)} on average the next session (up {c['up'] * 100:.0f}% of the time, average size {c['move'] * 100:.1f}%), was stopped at the first bar {c['stop_open'] * 100:.0f}% of the time, "
                  f"and holding to the vector exit averaged {_pc((c['hold'] or 0) * 100)} (n {c['n']}).")
        elif not s15:
            b = ES.get('EARN|bear15') or {}
            if b.get('n'): s += f" It is under its 15-minute vector; names in that state moved {_pc(b['react'] * 100)} on average after earnings (n {b['n']})."
        if sink is not None:
            sink.append(dict(tk=p['tk'], kind='earnings', when=when, short=f"{nxt[0]:%a %b %-d}, {'after close' if nxt[1] else 'pre-open'}", implied=round(im[0], 2) if im else None, gb=gb, mtf=mtf, s15=int(s15),
                             cells=[dict(k=f"{g_} · {'1h+4h bull' if m_ else 'not both'}", hold=(ES.get(f"EARN|bull15|g{g_}|mtf{m_}") or {}).get('hold'), n=(ES.get(f"EARN|bull15|g{g_}|mtf{m_}") or {}).get('n'),
                                         cur=bool(g_ == gb and m_ == mtf and s15)) for g_ in ('0-1', '2', '3-4') for m_ in (1, 0)]))
        imp = ES.get('EARN|implied') or {}
        if imp.get('n'): s += f" Stocks moved more than the options implied {imp['beat'] * 100:.0f}% of the time (median {imp['ratio_med']:.2f}× the implied move), and implied volatility typically drops about 21% after the release."
        out.append(s)
    if deal is not None:
        c = ES.get(f"DEAL|bull15|g{gb}|mtf{mtf}") if s15 and gb else None
        s = f"Deal news on {p['tk']}: “{deal['title'][:110]}”."
        if c and c.get('n'): s += f" After deal 8-Ks, names above their 15-minute vector at grade {gb} moved {_pc(c['react'] * 100)} the next session and holding to the vector exit averaged {_pc((c['hold'] or 0) * 100)} (n {c['n']}); deal news rarely moves implied volatility."
        out.append(s)
    return ' '.join(out) if out else None


# ================================================================ the article
def _premarket(LS, rows):
    """screener names: last price vs the prior regular-hours close (premarket move)"""
    out = []
    for r in rows:
        try:
            if r.get('track') != '15m' or r.get('base') in ('QQQ', 'SPY') or r.get('H') is None: continue
            H = r['H']; m = H.dt.dt.hour * 60 + H.dt.dt.minute; R = H[(m >= LS.RTH0) & (m < LS.RTH1)]
            today = LS.now_et().normalize(); prev = R[R.dt < today]
            if not len(prev): continue
            pc = float(prev.close.iloc[-1]); last = float(H.close.iloc[-1])
            out.append((r['base'], (last / pc - 1) * 100, last))
        except Exception: pass
    return sorted(out, key=lambda z: -abs(z[1]))


def _headline_for(LS, tk, items):
    pat = rf'\b{re.escape(tk)}\b' + (f"|{LS.HEL_NAMES[tk]}" if tk in getattr(LS, 'HEL_NAMES', {}) else '')
    for it in items:
        if re.search(pat, f"{it.get('title', '')} {it.get('text', '')}", re.I): return it
    return None


def article(LS, A, rows, meta, E, P, cal, fetch=True):
    now = LS.now_et(); day = f'{now:%A}'; items = []
    try: items = LS.helious('/v1/feed', dict(limit=100)).get('data', {}).get('items', []) if fetch else []
    except Exception: pass
    Y = {}
    if fetch:
        try: Y = _yf(list(MKT) + list(GLOBAL) + CROSS + CASH, '1y')
        except Exception as ex: print(f'  ! news markets: {str(ex)[:60]}')
    fut = {t: _chg(Y[t], now) for t in MKT if t in Y}; glob_ = {t: _chg(Y[t], now) for t in GLOBAL if t in Y}; X = {t: _chg(Y[t], now) for t in CROSS if t in Y}
    cash = {}
    for t in CASH:
        if t in Y:
            c = Y[t]['Close'].dropna(); c = c[c.index < now.normalize()] if now.hour < 16 else c
            if len(c) > 2: cash[t] = (float(c.iloc[-1] / c.iloc[-2] - 1) * 100, float(c.iloc[-1] / c.max() - 1) * 100, c.idxmax())
    O = overlay(LS, rows, Y, fetch) if Y else dict(ok=False)
    # ---- headline + lede
    es, nq = (fut.get('ES=F') or (None, None))[1], (fut.get('NQ=F') or (None, None))[1]
    tone = None if es is None else ('rise' if es > 0.25 else 'slip' if es < -0.25 else 'hold steady')
    hi_cal = [e for e in cal if e.get('impact') == 'High' and 'auction' not in str(e.get('title', '')).lower()]
    driver = None
    if X.get('^TNX') and Y.get('^TNX') is not None and len(Y['^TNX']['Close'].dropna()) > 1:
        t = Y['^TNX']['Close'].dropna(); bp = float(t.iloc[-1] - t.iloc[-2]) * (10 if t.iloc[-1] > 20 else 100)
        if abs(bp) >= 4: driver = f"Treasury yields {'climb' if bp > 0 else 'fall'}"
    if driver is None and X.get('CL=F') and abs(X['CL=F'][1]) >= 2: driver = f"oil {'jumps' if X['CL=F'][1] > 0 else 'slides'}"
    if driver is None and hi_cal: driver = f"investors await {hi_cal[0].get('title', 'data')}"
    pm = _premarket(LS, rows) if fetch else []; big = [z for z in pm if abs(z[1]) >= 3][:1]
    head = 'Stock futures ' + (tone or 'mixed') + (f" as {driver}" if driver else '') + (f"; {big[0][0]} {'jumps' if big[0][1] > 0 else 'drops'} {abs(big[0][1]):.0f}% premarket" if big else '')
    dek = []
    if O.get('ok'):
        try: import story as STY; _net = sum(x['val'] for x in STY.day_reads(O))
        except Exception: _net = None
        dek.append(f"Large-cap conditions grade {O['grade']}/4" + (f" · reads net {_net:+d}" if _net is not None else '') + f" · macro intensity {O['intensity']}/4" + (' · high-prob warning on' if O.get('both') else ''))
    if P: dek.append(f"{len(P)} of {meta['slots']} slots held")
    lede = []
    if es is not None:
        lede.append(f"U.S. stock index futures were {'higher' if es > 0.1 else 'lower' if es < -0.1 else 'little changed'} on {day} morning, with S&P 500 futures {_pc(es, 2)} and Nasdaq 100 futures {_pc(nq, 2)}"
                    + (f", as {driver if driver.startswith('Treasury') else driver[0].lower() + driver[1:]}" if driver and not driver.startswith('investors') else '') + '.')
    if hi_cal: lede.append('Traders are watching ' + ', '.join(f"{e.get('title', '')} at {_t(e['datetime_utc'])}" for e in hi_cal[:3]) + ' ET.')
    if 'SPY' in cash and 'QQQ' in cash:
        s, q = cash['SPY'], cash['QQQ']
        lede.append(f"In the previous session the S&P 500 ETF {'rose' if s[0] > 0 else 'fell'} {abs(s[0]):.1f}% and the Nasdaq 100 ETF {'rose' if q[0] > 0 else 'fell'} {abs(q[0]):.1f}%, leaving the S&P {abs(s[1]):.1f}% below its {s[2]:%B %-d} high"
                    + (" and the Nasdaq 100 " + f"{abs(q[1]):.1f}% below its" + f" {q[2]:%B %-d} peak." if q[1] < -0.5 else '.'))
    secs = []
    # ---- markets & macro
    mp = []
    bits = []
    if X.get('^TNX'):
        t = Y['^TNX']['Close'].dropna(); sc = 10 if t.iloc[-1] > 20 else 1; bp = float(t.iloc[-1] - t.iloc[-2]) * 100 / sc
        bits.append(f"The 10-year Treasury yield {'rose' if bp > 0.5 else 'fell' if bp < -0.5 else 'held'}" + (f" {abs(bp):.0f} basis points" if abs(bp) >= 0.5 else '') + f" to {t.iloc[-1] / sc:.2f}%")
    if X.get('DX-Y.NYB'): bits.append(f"the dollar index {'gained' if X['DX-Y.NYB'][1] > 0 else 'slipped'} {abs(X['DX-Y.NYB'][1]):.1f}% to {X['DX-Y.NYB'][0]:.2f}")
    if bits: mp.append('; '.join(bits) + '.')
    bits = []
    if X.get('CL=F'): bits.append(f"U.S. crude {'rose' if X['CL=F'][1] > 0 else 'fell'} {abs(X['CL=F'][1]):.1f}% to ${X['CL=F'][0]:.2f} a barrel")
    if X.get('GC=F'): bits.append(f"gold {'gained' if X['GC=F'][1] > 0 else 'lost'} {abs(X['GC=F'][1]):.1f}% to ${X['GC=F'][0]:,.0f}")
    if X.get('BTC-USD'): bits.append(f"bitcoin {'rose' if X['BTC-USD'][1] > 0 else 'fell'} {abs(X['BTC-USD'][1]):.1f}% to ${X['BTC-USD'][0]:,.0f}")
    if bits: mp.append(bits[0][0].upper() + '; '.join(bits)[1:] + '.')
    if X.get('^VIX'): mp.append(f"The Cboe Volatility Index, Wall Street’s fear gauge, stood at {X['^VIX'][0]:.1f}" + (f", {'up' if X['^VIX'][1] > 0 else 'down'} {abs(X['^VIX'][1]):.0f}%" if abs(X['^VIX'][1]) >= 3 else '') + '.')
    g = [f"{n} {'rose' if v[1] > 0 else 'fell'} {abs(v[1]):.1f}%" for t, n in GLOBAL.items() if (v := glob_.get(t)) and v[1] is not None]
    if g: mp.append('Overseas, ' + ', '.join(g[:-1]) + (' and ' if len(g) > 1 else '') + g[-1] + '.')
    if E:
        sec = sorted([t for t in E if t not in ('SPY', 'QQQ')], key=lambda t: -E[t]['r1'])
        if len(sec) >= 4:
            try:
                from daily_report import ETF_NAME
                mp.append(f"In the last session {ETF_NAME.get(sec[0], sec[0]).lower()} ({_pc(E[sec[0]]['r1'] * 100)}) and {ETF_NAME.get(sec[1], sec[1]).lower()} ({_pc(E[sec[1]]['r1'] * 100)}) led the S&P sectors, while "
                          f"{ETF_NAME.get(sec[-1], sec[-1]).lower()} ({_pc(E[sec[-1]]['r1'] * 100)}) lagged; {sum(E[t]['d'] == 1 for t in sec)} of {len(sec)} sectors are in a daily uptrend.")
            except Exception: pass
    secs.append(dict(title='Markets and macro', paras=[' '.join(mp)] if mp else ['Cross-asset quotes were unavailable this morning.']))
    # ---- calendar & Fed
    cp = []
    if cal:
        L = []
        for e in cal[:8]:
            f = e.get('forecast') or e.get('consensus') or e.get('estimate'); pv = e.get('previous'); ac = e.get('actual')
            L.append(f"{e.get('title', '')} ({_t(e['datetime_utc'])} ET" + (f"; forecast {f}" if f else '') + (f", previous {pv}" if pv else '') + (f"; actual {ac}" if ac else '') + ')')
        cp.append('On the U.S. calendar: ' + '; '.join(L) + '.')
    else: cp.append('There are no high-impact U.S. releases on the calendar today.')
    fed = [it for it in items if FED.search(f"{it.get('title', '')}")][:3]
    fedcal = [e for e in cal if FED.search(str(e.get('title', ''))) and not re.search(r'Index|Survey|Manufacturing|Outlook|Activity|Production|Services', str(e.get('title', '')), re.I)]
    if fedcal: cp.append('Fed events today: ' + '; '.join(f"{e.get('title', '')} at {_t(e['datetime_utc'])} ET" for e in fedcal[:3]) + '.')
    if fed: cp.append('On the Fed: ' + ' '.join(f"“{it.get('title', '')[:140]}”" + (f" ({it['helious_read'][:120]})" if it.get('helious_read') else '') + '.' for it in fed[:2]))
    if O.get('ok'): cp.append(f"Two-year yields have been moving {O['rv2']:.1f} basis points a day over the past month, {'above' if O['ratevol'] else 'below'} their usual pace, a sign of how much policy news is driving markets.")
    secs.append(dict(title='Calendar and the Fed', paras=[' '.join(cp)]))
    # ---- movers & earnings
    mv = []
    for tk, chg, last in [z for z in pm if abs(z[1]) >= 2][:6]:
        it = _headline_for(LS, tk, items)
        mv.append(f"{tk} {'rose' if chg > 0 else 'fell'} {abs(chg):.1f}% to {last:.2f} in premarket trading" + (f" after “{it.get('title', '')[:120]}”" if it else '') + '.')
    held = {p['tk'] for p in P}
    try:
        ratios = {k: v for k, v in (meta.get('ratios') or {}).items() if v == v}
        watch = list(held) + [t for t in sorted(ratios, key=lambda t: -ratios[t]) if t not in held][:15]
        er = []
        for t in watch:
            try:
                ev = [e for e in LS.earn_events(t) if not e[2] and now.normalize() <= e[0] <= now.normalize() + pd.Timedelta(days=1, hours=23)] if fetch else []
                if ev: er.append(f"{t} ({ev[0][0]:%a} {'after the close' if ev[0][1] else 'before the open'})")
            except Exception: pass
        if er: mv.append('Reporting today or tomorrow among the names we watch: ' + ', '.join(er) + '. Earnings is the one filing that reliably moves implied volatility: it falls about 21% after the release on average, while deal and other 8-Ks leave it roughly unchanged.')
    except Exception: pass
    top = sorted(items, key=lambda it: -abs(it.get('score', 0) or 0))[:3]
    if top: mv.append('Elsewhere in the news: ' + ' '.join(f"“{it.get('title', '')[:130]}”" + (f" — {it['helious_read'][:120]}" if it.get('helious_read') else '') + '.' for it in top))
    secs.append(dict(title='Movers and earnings', paras=mv or ['No stock we track is moving 2% or more before the bell.']))
    # ---- our book & the backdrop
    bp = overlay_paras(O); events = []
    rmap = {r['base']: r for r in rows}
    for p in P:
        s = (f"{p['tk']} is {_pc(p['pnl'])} since entry at {p['entry']:.2f} (best {_pc(p['peak'])}), with its stop at {p['stop']:.2f} on {'an hourly' if p['basis'] == 'hourly' else 'a 15-minute'} close"
             + (' and the price already below it, so it sells at the open.' if p.get('selling') else '.'))
        try:
            ev = event_line(LS, p, rmap.get(p['tk']), O, now, fetch, sink=events)
            if ev: s += ' ' + ev
        except Exception as ex: print(f'  ! event line {p["tk"]}: {str(ex)[:60]}')
        bp.append(s)
    if not P: bp.append('The large-cap book is flat this morning.')
    try: bp += books_paras(books_snapshot(getattr(LS, 'LIVE', os.path.join(HERE, 'live')), {}))
    except Exception as ex: print(f'  ! books paras: {str(ex)[:60]}')
    try:                                                                                     # Dec 17 2026 (Rey): headline, story, risk, good end (story.py, research 776/777)
        import story as STY
        sp = STY.day_paras(O)
        if sp: secs.append(dict(title='The setup: headline, story, risk, good end', paras=sp))
    except Exception as ex: print(f'  ! setup section: {str(ex)[:60]}')
    secs.append(dict(title='Our book and the backdrop', paras=bp))
    return dict(headline=head, dek=' · '.join(dek), dateline=f"NEW YORK, {now:%B %-d} (L'Argent Parle) —", lede=' '.join(lede) or 'Market data was unavailable this morning.',
                sections=secs, overlay=O, tiles=(tiles(O) if O.get('ok') else []), events=events, asof=f'{now:%Y-%m-%d %H:%M}')


# ================================================================ the three books (Dec 17 2026, Rey: holdings, returns and expected return for the high-prob and small-cap books too)
EXPECT = {
    'large': dict(name='Large-cap screener (15m / 1h flips)', line='Backtest Aug 2019 – Oct 2026 (755b): +32.9% a year, Sharpe 1.34, worst drawdown −25.5%; trades average +0.37% with 33% winners — the money is in the few that run.'),
    'highprob': dict(name='High-prob daily book (S&P, 6 slots)', line='Backtest Jul 2018 – Oct 2026 (708, online 300-flip learner + VIX gate): +19.4% a year, Sharpe 1.06, worst drawdown −22.6%; 41% of trades green, the selected flips average about +5.5%.'),
    'small': dict(name='Sub-$5 daily flips (alerts)', line='Backtest 2022-26 test (477-480, high-volatility group, vector exit): about 30% winners with a median near −12%, but a strongly positive average carried by a few runners (top decile +33.8% a trade); holds run 50-60 days.')}


def _closed_stats(closed):
    r = [float(z['ret']) for z in closed if z.get('ret') == z.get('ret')]
    return dict(n=len(r), win=round(100 * float(np.mean([x > 0 for x in r])), 0) if r else None, avg=round(100 * float(np.mean(r)), 2) if r else None,
                best=round(100 * max(r), 1) if r else None, worst=round(100 * min(r), 1) if r else None)


def books_snapshot(live_dir, snap):
    """all three books for the website: open positions, closed-trade stats, backtest expectation"""
    out = {}
    hist = (snap or {}).get('history') or {}; tr = hist.get('trades') or []; cl = [dict(ret=z['ret'] / 100) for z in tr if not z.get('open')]
    out['large'] = dict(EXPECT['large'], open=[dict(tk=p['base'], entry=p['entry'], last=p['last'], pnl=p['pnl']) for p in (snap or {}).get('positions', [])],
                        closed=_closed_stats(cl), book=hist.get('book'), spy=hist.get('spy'), qqq=hist.get('qqq'), since=hist.get('since'), slots=(snap or {}).get('slots'))
    for key, f, slots in (('highprob', 'highprob_state.json', 6), ('small', 'daily_small_state.json', None)):
        try: st = json.load(open(os.path.join(live_dir, f)))
        except Exception: st = {}
        mk = st.get('marks') or {}; op = []
        for tk, p in (st.get('pos') or {}).items():
            m = mk.get(tk) or {}
            op.append(dict(tk=tk.replace('-', '.'), day=str(p.get('day', ''))[:10], entry=round(float(p['px']), 2), last=round(m['last'], 2) if m.get('last') else None,
                           pnl=round(100 * m['ret'], 2) if m.get('ret') is not None else None, stop=round(float(p.get('stop') or p.get('lev') or 0), 2) or None, asof=m.get('asof')))
        closed = st.get('closed') or []
        cs = _closed_stats(closed)
        if slots and closed: cs['book'] = round(100 * sum(float(z['ret']) for z in closed) / slots, 2)
        out[key] = dict(EXPECT[key], open=sorted(op, key=lambda z: -(z['pnl'] or -99)), closed=cs, recent=[dict(tk=z['tk'].replace('-', '.'), day=z['day'], exit_day=z['exit_day'], ret=round(100 * float(z['ret']), 2)) for z in closed[-8:]][::-1],
                        slots=slots, open_book=round(sum((z['pnl'] or 0) for z in op) / slots, 2) if slots else None)
    return out


def books_paras(B):
    L = []
    for key in ('highprob', 'small'):
        b = B.get(key) or {}; op = b.get('open') or []; cs = b.get('closed') or {}
        s = f"{b.get('name', key)}: " + (f"{len(op)} open" + (f" of {b['slots']}" if b.get('slots') else '') + ' — ' + ', '.join(f"{z['tk']} {_pc(z['pnl'])}" if z.get('pnl') is not None else z['tk'] for z in op[:8]) if op else 'no open positions')
        s += '.' + (f" Closed since logging began: {cs['n']} trade{'s' if cs['n'] != 1 else ''}, {cs['win']:.0f}% winners, {_pc(cs['avg'])} average." if cs.get('n') else ' No closed trades logged yet.')
        L.append(s + ' ' + b.get('line', ''))
    return L


def discord_text(W):
    """the article as Discord messages: bold headline, the lede, then each section; long paragraphs split at sentences (post_long splits on lines)"""
    def split(p, n=1700):
        out, cur = [], ''
        for sent in re.split(r'(?<=[.!?])\s+', p):
            if len(cur) + len(sent) + 1 > n and cur: out.append(cur); cur = ''
            cur += (' ' if cur else '') + sent
        return out + ([cur] if cur else [])
    L = [f"📰 **{W['headline']}**", f"*{W['dek']}*" if W.get('dek') else '', '']
    L += split(f"**{W.get('dateline', '')}** {W.get('lede', '')}") + ['']
    for s in W.get('sections') or []:
        if s['title'].startswith('The setup'): continue                  # Dec 17 2026: posted as the two market-read notes instead
        L.append(f"__**{s['title']}**__")
        for p in s.get('paras') or []: L += split(p) + ['']
    L.append('_Context, not a signal: rules decide every buy and sell. Full report on the website (Morning Report)._')
    return '\n'.join(x for x in L if x is not None)


# ================================================================ charts (Dec 17 2026, Rey: make the data easier to understand)
def tiles(O):
    """the reads as (label, value, helping True/False/None) - one per research read; text carries the state, color only repeats it"""
    if not O.get('ok'): return []
    T = [('Large-cap grade', f"{O['grade']}/4", O['grade'] >= 2), ('SPY daily vector', 'bull' if O['spybull'] else 'bear', bool(O['spybull'])),
         ('VIX vs 20d avg', f"{O['vix']:.1f} / {O['vix20']:.1f}", bool(O['vixcalm']))]
    if 'disp_low' in O: T.append(('Dispersion', 'low' if O['disp_low'] else 'high', bool(O['disp_low'])))
    if O.get('hyief') is not None: T.append(('Credit (HYG vs IEF, 1m)', f"{O['hyief']:+.1f}%", O['hyief'] > 0))
    if O.get('har_relief') is not None: T.append(('Vol state (QQQ HAR)', 'relief' if O['har_relief'] else 'no relief', bool(O['har_relief'])))
    T += [('Macro intensity', f"{O['intensity']}/4", O['intensity'] <= 2), ('Growth', 'slowing' if O['growth_slow'] else 'steady', not O['growth_slow']),
          ('Energy-led inflation', 'on' if O['inflrisk'] else 'off', not O['inflrisk'])]
    if O.get('isi') is not None: T.append(('Inflation surprises', f"{'hot' if O['isi'] > 0 else 'cool'} ({O['isi']:+.1f})", O['isi'] <= 0))
    if O.get('breadth') is not None: T.append(('S&P breadth', f"{O['breadth'] * 100:.0f}% ({'low' if O['breadth_low'] else 'high'})", bool(O['breadth_low'])))
    if O.get('bondw') is not None: T.append(('10-year weekly vector', 'above' if O['bondw'] else 'under', bool(O['bondw'])))
    if O.get('crtight') is not None: T.append(('Baa spreads (21d)', f"{O['baa21']:+.2f}", bool(O['crtight'])))
    T.append(('High-prob warning', 'ON' if O['both'] else 'off', not O['both']))
    try:                                                                       # Dec 17 2026: each scored read shows its -2..+2 value (story.py)
        import story as STY; V = {x['label']: x['val'] for x in STY.day_reads(O)}
        LAB = {'Dispersion': 'Dispersion', 'Credit (HYG vs IEF, 1m)': 'Credit', 'Growth': 'Growth', '10-year weekly vector': '10-year', 'Baa spreads (21d)': 'Baa spreads', 'Vol state (QQQ HAR)': 'Vol relief'}
        T = [((f"{l} · {V[LAB[l]]:+d}" if LAB.get(l) in V else l), v, h) for l, v, h in T]
        T.insert(1, ('Reads net (-2..+2 each)', f"{sum(V.values()):+d}", sum(V.values()) >= 0))
    except Exception as ex: print(f'  ! tile scores: {str(ex)[:60]}')
    return T


def regime_card(W, path):
    """one PNG for Discord: the reads as tiles + what history says for today's grade, today's macro intensity and (if a position reports) its earnings setup"""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    O = W.get('overlay') or {}
    if not O.get('ok'): return None
    BG, T1, MUT, GOLD, UP, DN, BAR, GRID = '#0a0e1a', '#e8e6e3', '#9a9890', '#c9a227', '#6fcf97', '#eb5757', '#3a4256', '#1c2232'
    TB = O.get('tables') or {}; ev = (W.get('events') or [None])[0]
    fig = plt.figure(figsize=(13, 7.6), facecolor=BG)
    fig.text(.03, .955, 'Regime card', color=T1, fontsize=20, fontweight='bold', va='center'); fig.text(.97, .955, W.get('asof', ''), color=MUT, fontsize=10, ha='right', va='center')
    fig.text(.03, .915, 'Context, not a signal. Each tile says whether that read is helping today; the charts show what history says for today’s state (gold bar).', color=MUT, fontsize=9.5, va='center')
    tl = tiles(O); n = len(tl); cols = 6; w, h = .94 / cols, .085; ch = .5 - (h + .012) * max(0, -(-n // cols) - 2)   # Dec 17 2026: charts shrink when the tiles need a 3rd row
    for i, (lab, val, good) in enumerate(tl):
        x0 = .03 + (i % cols) * w; y0 = .80 - (i // cols) * (h + .012)
        ax = fig.add_axes([x0 + .003, y0, w - .006, h]); ax.set_facecolor('#111829'); ax.set_xticks([]); ax.set_yticks([]); [sp.set_color(GRID) for sp in ax.spines.values()]
        ax.text(.06, .72, lab, color=MUT, fontsize=8.2, transform=ax.transAxes, va='center'); ax.text(.06, .3, val, color=T1, fontsize=11.5, fontweight='bold', transform=ax.transAxes, va='center')
        if good is not None: ax.text(.95, .3, ('✓ helping' if good else '✗ not helping'), color=UP if good else DN, fontsize=8.5, transform=ax.transAxes, va='center', ha='right')
    def bars(rect, labels, vals, cur, title, sub, fmt='{:+.2f}%', notes=None, thin=None):
        ax = fig.add_axes(rect); ax.set_facecolor(BG); [sp.set_visible(False) for sp in ax.spines.values()]
        x = np.arange(len(vals)); v = np.array([np.nan if z is None else z for z in vals], float)
        ax.bar(x, np.nan_to_num(v), width=.62, color=[GOLD if i == cur else BAR for i in x], zorder=3)
        ax.axhline(0, color=MUT, lw=.8, zorder=4); ax.grid(axis='y', color=GRID, lw=.6, zorder=0); ax.tick_params(colors=MUT, labelsize=8.5, length=0)
        ax.set_xticks(x); ax.set_xticklabels(labels, color=T1, fontsize=8.5)
        dec = 0 if np.nanmax(np.abs(np.r_[v, 0])) >= 4 else 1; ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f'{y:+.{dec}f}%' if y else '0%'))
        for i in (thin or []): ax.patches[i].set_alpha(.45); ax.patches[i].set_hatch('///'); ax.patches[i].set_edgecolor(BG)
        for i, z in enumerate(v):
            if z == z: ax.text(i, z + (np.nanmax(np.abs(v)) * .04 if z >= 0 else -np.nanmax(np.abs(v)) * .04), fmt.format(z) + (f"\n{notes[i]}" if notes and notes[i] else ''), color=T1 if i == cur else MUT,
                               fontsize=8, ha='center', va='bottom' if z >= 0 else 'top', zorder=5)
        lo, hi = np.nanmin(np.r_[v, 0]), np.nanmax(np.r_[v, 0]); pad = (hi - lo) * .28 or 1; ax.set_ylim(lo - (pad if lo < 0 else pad * .2), hi + pad)
        ax.set_title(title, color=T1, fontsize=10.5, loc='left', pad=18, fontweight='bold'); ax.text(0, 1.02, sub, color=MUT, fontsize=8.2, transform=ax.transAxes)
    g = TB.get('grade') or {}
    gw = TB.get('grade_win') or {}
    if g: bars([.05, .08, .26, ch], [f'{k}/4' + (f"\n{gw[k][0]}% win\nn {gw[k][1]:,}" if k in gw else '') for k in '01234'], [(g.get(k) or [None])[0] for k in '01234'], O['grade'], 'Large-cap trades by grade',
               'avg trade taken, since 2019 · 0-1 weak, 2-4 alike', notes=None)
    it = TB.get('intensity') or {}
    if it: bars([.375, .08, .26, ch], [f'{k}/4' for k in '01234'], [(it.get(k) or {}).get('spy63') for k in '01234'], O['intensity'], 'S&P 500 next 3 months by macro intensity', 'avg return, since 2009 (days in that state below)',
                fmt='{:+.1f}%', notes=[f"{(it.get(k) or {}).get('days', 0)}d" + (' · thin' if (it.get(k) or {}).get('days', 0) < 100 else '') for k in '01234'],
                thin=[i for i, k in enumerate('01234') if (it.get(k) or {}).get('days', 0) < 100])
    if ev:
        bars([.70, .08, .27, ch], ['g' + c['k'].split(' · ')[0] + ('\nboth' if 'bull' in c['k'] else '\nmixed') for c in ev['cells']], [None if c['hold'] is None else c['hold'] * 100 for c in ev['cells']], next((i for i, c in enumerate(ev['cells']) if c['cur']), -1),
             f"{ev['tk']} into earnings ({ev.get('short') or ev['when']})", 'above the 15m vector, held to the vector exit · both = 1h + 4h bull' + (f" · options ±{ev['implied']:.1f}%" if ev.get('implied') else ''), fmt='{:+.1f}%',
             notes=[f"n {c['n']}" for c in ev['cells']])
    elif TB.get('breadth'):
        b = TB['breadth']; ax = fig.add_axes([.70, .08, .27, ch]); ax.set_facecolor(BG); [sp.set_visible(False) for sp in ax.spines.values()]
        x = np.arange(len(b['eras'])); ax.bar(x - .18, b['low'], .34, color=GOLD if O.get('breadth_low') else BAR, label='low breadth', zorder=3); ax.bar(x + .18, b['high'], .34, color=BAR if O.get('breadth_low') else GOLD, alpha=.55, label='high breadth', zorder=3)
        ax.axhline(0, color=MUT, lw=.8); ax.grid(axis='y', color=GRID, lw=.6, zorder=0); ax.tick_params(colors=MUT, labelsize=8.5, length=0); ax.set_xticks(x); ax.set_xticklabels(b['eras'], color=T1, fontsize=8.5)
        for i in x: ax.text(i - .18, b['low'][i], f"{b['low'][i]:+.1f}", color=T1, fontsize=7.5, ha='center', va='bottom'); ax.text(i + .18, b['high'][i], f"{b['high'][i]:+.1f}", color=MUT, fontsize=7.5, ha='center', va='bottom' if b['high'][i] >= 0 else 'top')
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f'{y:+.0f}%')); ax.legend(loc='upper left', fontsize=7.5, facecolor=BG, edgecolor=GRID, labelcolor=T1, frameon=True)
        ax.set_title('High-prob picks: low vs high S&P breadth', color=T1, fontsize=10.5, loc='left', pad=18, fontweight='bold'); ax.text(0, 1.02, 'avg net per pick by era (research 759 / 764)', color=MUT, fontsize=8.2, transform=ax.transAxes)
    fig.savefig(path, dpi=120, facecolor=BG); plt.close(fig); return path
