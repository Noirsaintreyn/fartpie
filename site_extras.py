"""Dec 17 2026 (Rey): data for degencap.uk's News & Events and Neg Gamma tabs, added to the site snapshot by live_screener.write_site_snapshot.
Display only: nothing here trades or posts. Every network source is cached so the 15-minute snapshot stays cheap.
  news_block(LS, rows, meta, snap) -> dict(feed, names_news, filings, calendar, earnings, asof)
  ng_block(LS, rows)               -> dict(names, signals, gate, asof)
"""
import json, os, re, time
import numpy as np, pandas as pd, requests

SEC_H = {'User-Agent': 'research rey@example.com'}


def _cached(path, ttl, fn):
    try:
        c = json.load(open(path))
        if time.time() - c['t'] < ttl: return c['v']
    except Exception: pass
    v = fn()
    try: json.dump(dict(t=time.time(), v=v), open(path, 'w'))
    except Exception: pass
    return v


def _names(rows, meta, snap):
    held = [r['base'] for r in rows if r['action'] in ('HOLD', 'SELL') and r['px']]
    B = (snap or {}).get('books') or {}
    hp = [z['tk'] for z in (B.get('highprob') or {}).get('open', [])]
    sm = [z['tk'] for z in (B.get('small') or {}).get('open', [])]
    ratios = meta.get('ratios') or {}
    watch = [k for k, v in sorted(ratios.items(), key=lambda kv: -kv[1]) if v == v and k != 'QQQ'][:25]
    book = {}
    for k in watch: book[k] = 'watch'
    for k in sm: book[k] = 'small caps'
    for k in hp: book[k] = 'high-prob'
    for k in held: book[k] = 'large caps'
    return list(dict.fromkeys(list(held) + hp + sm + watch)), book


def _et(ts):
    try:
        t = pd.Timestamp(ts)
        t = t.tz_localize('UTC') if t.tzinfo is None else t
        return t.tz_convert('America/New_York').strftime('%Y-%m-%d %H:%M')
    except Exception: return str(ts or '')[:16]


def _feed(LS, names, book):
    try: items = LS.helious('/v1/feed', dict(limit=80), ttl=600).get('data', {}).get('items', [])
    except Exception as ex: print(f'  ! site news feed: {str(ex)[:60]}'); items = []
    pats = {t: re.compile(rf'\b{re.escape(t)}\b' + (f"|{LS.HEL_NAMES[t]}" if t in getattr(LS, 'HEL_NAMES', {}) else ''), re.I) for t in names}
    out = []
    for it in items:
        txt = f"{it.get('title', '')} {it.get('text', '')}"
        tks = [t for t, p in pats.items() if p.search(txt)][:4]
        out.append(dict(title=str(it.get('title', ''))[:220], time=_et(it.get('created_at') or it.get('published_at')), score=it.get('score'),
                        read=str(it.get('helious_read') or '')[:240], url=it.get('url') or it.get('link') or it.get('source_url'),
                        source=it.get('source') or it.get('publisher') or 'Helious', tk=tks, books=sorted({book[t] for t in tks})))
    if not out:                                                                     # Helious down or out of credits: market headlines from Yahoo instead
        try:
            for z in _yf_news(['SPY', 'QQQ', 'IWM', 'DIA']):
                tks = [t for t, p in pats.items() if p.search(z['title'])][:4]
                out.append(dict(title=z['title'], time=z['time'], score=None, read='', url=z['url'], source=z['source'], tk=tks, books=sorted({book[t] for t in tks})))
            seen = set(); out = [z for z in out if not (z['title'] in seen or seen.add(z['title']))]
        except Exception: pass
    return sorted(out, key=lambda z: z['time'], reverse=True)


def _yf_news(names):
    import yfinance as yf
    out = []
    for tk in names[:30]:
        try: N = yf.Ticker(tk).news or []
        except Exception: N = []
        for n in N[:4]:
            c = n.get('content') or n                                               # yfinance >= 0.2.50 nests the item under 'content'
            title = c.get('title'); url = ((c.get('canonicalUrl') or {}).get('url') if isinstance(c.get('canonicalUrl'), dict) else None) or c.get('link')
            when = c.get('pubDate') or c.get('displayTime') or (pd.Timestamp(c['providerPublishTime'], unit='s').isoformat() if c.get('providerPublishTime') else None)
            src = (c.get('provider') or {}).get('displayName') if isinstance(c.get('provider'), dict) else c.get('publisher')
            if title: out.append(dict(tk=tk, title=str(title)[:220], url=url, time=_et(when), source=src or 'Yahoo Finance'))
        time.sleep(.15)
    return sorted(out, key=lambda z: z['time'], reverse=True)


def _filings(names, live_dir, days=7):
    import catalysts as C
    cf = os.path.join(live_dir, 'site_8k_cache.json')
    try: cache = json.load(open(cf))
    except Exception: cache = {}
    now = time.time(); out = []
    for tk in names[:60]:
        hit = cache.get(tk)
        if not hit or now - hit['t'] > 6 * 3600:
            rows = []
            try:
                cik = C._cik(tk)
                if cik:
                    s = requests.get(f'https://data.sec.gov/submissions/CIK{cik:010d}.json', headers=SEC_H, timeout=20).json()['filings']['recent']
                    df = pd.DataFrame({k: s[k] for k in ('filingDate', 'form', 'items', 'accessionNumber', 'primaryDocument')})
                    df = df[(df.form == '8-K') & (pd.to_datetime(df.filingDate) >= pd.Timestamp.now().normalize() - pd.Timedelta(days=30))]
                    for r in df.itertuples():
                        its = [i for i in str(r.items).split(',') if i and i != '9.01']
                        rows.append(dict(date=r.filingDate, items=its, url=f"https://www.sec.gov/Archives/edgar/data/{cik}/{r.accessionNumber.replace('-', '')}/{r.primaryDocument}"))
                time.sleep(.12)
            except Exception: rows = hit['rows'] if hit else []
            cache[tk] = hit = dict(t=now, rows=rows)
        for f in hit['rows']:
            if pd.Timestamp(f['date']) < pd.Timestamp.now().normalize() - pd.Timedelta(days=days): continue
            its = f['items']; flag = 'bad' if set(its) & C.BADIT else 'good' if set(its) & {'1.01', '2.01'} else ''
            out.append(dict(tk=tk, date=f['date'], what=', '.join(C.NAMES.get(i, i) for i in its) or 'other', items=its, flag=flag, url=f['url']))
    try: json.dump(cache, open(cf, 'w'))
    except Exception: pass
    return sorted(out, key=lambda z: z['date'], reverse=True)


def _calendar(LS):
    try: ev = LS.helious('/v1/calendar', dict(days_back=0, days_ahead=5, country='US', limit=80), ttl=3600).get('data', {}).get('events', [])
    except Exception as ex: print(f'  ! site calendar: {str(ex)[:60]}'); ev = []
    out = []
    for e in ev:
        if e.get('impact') not in ('High', 'Medium') or 'auction' in str(e.get('title', '')).lower(): continue
        out.append(dict(when=_et(e.get('datetime_utc')), title=e.get('title', ''), impact=e.get('impact'), forecast=e.get('forecast') or e.get('consensus') or '',
                        previous=e.get('previous') or '', actual=e.get('actual') or ''))
    return sorted(out, key=lambda z: z['when'])


def _earnings(LS, names, book):
    now = LS.now_et(); out = []
    for tk in names[:45]:
        try: ev = [e for e in LS.earn_events(tk) if not e[2] and now.normalize() <= e[0] <= now.normalize() + pd.Timedelta(days=14)]
        except Exception: ev = []
        if ev:
            e = min(ev, key=lambda z: z[0]); out.append(dict(tk=tk, when=f"{e[0]:%Y-%m-%d}", timing='after the close' if e[1] else 'before the open', book=book.get(tk, '')))
    return sorted(out, key=lambda z: z['when'])


def news_block(LS, rows, meta, snap):
    live = getattr(LS, 'LIVE', 'live')
    def build():
        names, book = _names(rows, meta, snap)
        held = [t for t in names if book.get(t) != 'watch']
        out = dict(asof=f"{LS.now_et():%Y-%m-%d %H:%M}")
        for k, fn in (('feed', lambda: _feed(LS, names, book)), ('names_news', lambda: _cached(os.path.join(live, 'site_yfnews.json'), 1800, lambda: _yf_news(held))),
                      ('filings', lambda: _filings(names, live)), ('calendar', lambda: _calendar(LS)), ('earnings', lambda: _earnings(LS, names, book))):
            try: out[k] = fn()
            except Exception as ex: print(f'  ! site news {k}: {str(ex)[:60]}'); out[k] = []
        return out
    return _cached(os.path.join(live, 'site_news.json'), 600, build)


def ng_block(LS, rows):
    """the neg-gamma / options-model screener: every options-ratio name with its prior-close net gamma, the NEG gate, which option models fire, and the vector state"""
    import option_models as OM, risk_gate as RG
    out = []
    try: LS.neg_gamma_ok('SPY')                                                     # loads today's ratio + gamma maps into LS.NEGG
    except Exception: pass
    gam, rat = LS.NEGG.get('gam') or {}, LS.NEGG.get('ratio') or {}
    for r in rows:
        if r['track'] != '15m' or r['base'] == 'QQQ': continue
        b = r['base']; ratio = rat.get(b); g = gam.get(b)
        tags = []
        try:
            if LS.neg_gamma_ok(b): tags.append('NEG')
            if (ratio or 0) >= 1.5: tags += OM.tags(b, '15m')
        except Exception: pass
        t1 = []
        try: t1 = OM.tags(b, '1h') if (ratio or 0) >= 1.5 else []
        except Exception: pass
        out.append(dict(tk=b, last=round(float(r['last']), 2), gex=None if g is None else float(g), neg=g is not None and float(g) < 0, ratio=None if ratio is None or ratio != ratio else round(float(ratio), 2),
                        tags15=[OM.LABEL.get(k, k) for k in tags], tags1h=[OM.LABEL.get(k, k) for k in t1], state15=int(r.get('state15') or 0), state1h=int(r.get('state1h') or 0),
                        held=r['action'] in ('HOLD', 'SELL') and bool(r['px'])))
    out.sort(key=lambda z: (-(len(z['tags15']) + len(z['tags1h'])), not z['neg'], -(z['ratio'] or 0)))
    sig = []
    f = os.path.join(getattr(LS, 'LIVE', 'live'), 'ng_log.csv')
    try:
        L = pd.read_csv(f, parse_dates=['time']); L = L[L.time.dt.normalize() >= LS.now_et().normalize() - pd.Timedelta(days=5)]
        sig = [dict(time=f'{x.time:%a %m-%d %H:%M}', tk=x.tk, track=x.track, tags=str(x.tags), price=float(x.price), held_back=str(x.held_back) if x.held_back == x.held_back else '') for x in L.itertuples()][::-1][:40]
    except Exception: pass
    try: vg = RG.vix_gate(); gate = dict(blocked=bool(RG.blocks(vg)), line=RG.vix_line(vg))
    except Exception: gate = None
    return dict(asof=f"{LS.now_et():%Y-%m-%d %H:%M}", names=out, signals=sig, gate=gate)


def log_ng(live_dir, now, base, track, tags, price, held_back):
    f = os.path.join(live_dir, 'ng_log.csv'); new = not os.path.exists(f)
    with open(f, 'a') as fh:
        if new: fh.write('time,tk,track,tags,price,held_back\n')
        fh.write(f"{now:%Y-%m-%d %H:%M},{base},{track},{' / '.join(tags)},{price},{' / '.join(held_back)}\n")
