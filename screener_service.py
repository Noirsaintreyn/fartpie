"""Render worker wrapper for live_screener.py (the 15m/1h vector screener that posts BUY/SELL cards to Discord).

What it does: keeps the screener running like the Mac's launchd job did - starts it at 08:50 ET on weekdays (or immediately if the worker is
(re)started during the session), restarts it if it dies, and posts a Discord warning when it does.  It also reminds you in Discord when the
options-ratio file (refreshed weekly from ThetaData on the Mac) is getting old.

Disk layout (persistent disk mounted at DATA_DIR, default /data), linked into the repo folder at start-up:
  /data/live             -> ./live              screener ledger (posted.json, signal_log.csv) + cached 15m bars
  /data/lse_ohlcv_cache  -> ./lse_ohlcv_cache   last 15m LSE file per ticker
  /data/xs_ext           -> ./xs/ext            optvol_ratio.csv (weekly from the Mac) and gex/QQQ.csv
Env: DISCORD_TOKEN, VECTOR_CHANNEL_ID, LSE_API_KEY (secrets), MID_BOOK=0, DATA_DIR, optional OPTVOL_MAX_AGE_DAYS (default 10),
     SCREENER_ARGS (default --loop), FORCE_START=1 / SERVICE_ONCE=1 (testing).
"""
import datetime as dt, json, os, shutil, subprocess, sys, time
from zoneinfo import ZoneInfo
import requests

ET = ZoneInfo('America/New_York')
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('DATA_DIR', '/data')
ARGS = os.environ.get('SCREENER_ARGS', '--loop').split()
START_MIN, END_MIN = int(os.environ.get('SCREENER_START_MIN', str(4 * 60 + 10))), 16 * 60 + 50   # Dec 14 2026: start 04:10 ET (was 08:50) so premarket flips post when they happen; never (re)start after 16:50
MAX_AGE = int(os.environ.get('OPTVOL_MAX_AGE_DAYS', '10'))
LINKS = (('live', 'live'), ('lse_ohlcv_cache', 'lse_ohlcv_cache'), (os.path.join('xs', 'ext'), 'xs_ext'))


def log(*a): print(dt.datetime.now(ET).strftime('%Y-%m-%d %H:%M:%S ET'), *a, flush=True)


def notify(text):
    tok, ch = os.environ.get('DISCORD_TOKEN'), os.environ.get('LARGECAP_CHANNEL_ID') or '1570332365186793522'      # #large-cap (the old VECTOR_CHANNEL_ID channel was deleted)
    if not (tok and ch): return log('(not posted, no Discord config)', text)
    try: requests.post(f'https://discord.com/api/v10/channels/{ch}/messages', headers={'Authorization': f'Bot {tok}'}, json={'content': text}, timeout=30)
    except Exception as e: log('discord notify failed:', e)


def setup():
    for _, target in LINKS: os.makedirs(os.path.join(DATA, target), exist_ok=True)
    os.makedirs(os.path.join(DATA, 'xs_ext', 'gex'), exist_ok=True)
    os.makedirs(os.path.join(ROOT, 'xs'), exist_ok=True)
    for name, target in LINKS:
        link = os.path.join(ROOT, name)
        if os.path.islink(link): continue
        if os.path.isdir(link) and not os.listdir(link): os.rmdir(link)
        if os.path.exists(link): raise SystemExit(f'{link} exists and is not empty - cannot link it to the persistent disk')
        os.symlink(os.path.join(DATA, target), link)
    st, seed = os.path.join(DATA, 'live', 'posted.json'), os.path.join(ROOT, 'live_data', 'posted_seed.json')
    if not os.path.exists(st) and os.path.exists(seed):          # first boot: take over the Mac's 'already posted' list so nothing is re-posted
        import shutil; shutil.copy(seed, st); log('seeded posted.json from the Mac snapshot')
    log('disk layout ready under', DATA)


def optvol_age_days():
    f = os.path.join(ROOT, os.environ.get('OPTVOL_FILE', os.path.join('xs', 'ext', 'optvol_ratio.csv')))
    if not os.path.exists(f): return None, None
    import pandas as pd
    last = pd.read_csv(f, usecols=['date'], parse_dates=['date']).date.max()
    wf = os.path.join(ROOT, 'live', 'optvol_webull.csv')
    if os.path.exists(wf): last = max(last, pd.read_csv(wf, usecols=['date'], parse_dates=['date']).date.max())
    return (dt.datetime.now(ET).replace(tzinfo=None) - last.to_pydatetime()).days, last.date()


def in_window(n): return n.weekday() < 5 and START_MIN <= n.hour * 60 + n.minute < END_MIN


def next_start(n):
    c = n.replace(hour=START_MIN // 60, minute=START_MIN % 60, second=0, microsecond=0)
    while c <= n or c.weekday() >= 5: c = (c + dt.timedelta(days=1)).replace(hour=START_MIN // 60, minute=START_MIN % 60)
    return c


def run_bot():
    """Discord bot in the same worker as the screener (same disk), restarted if it exits."""
    import threading
    def loop():
        n = 0
        while True:
            t0 = time.time(); log('starting discord_bot/bot.py')
            rc = subprocess.run([sys.executable, '-u', os.path.join('discord_bot', 'bot.py')], cwd=ROOT).returncode
            n = n + 1 if time.time() - t0 < 300 else 0
            log(f'bot exited ({rc}); restarting'); time.sleep(min(600, 15 * 2 ** min(n, 5)))
    threading.Thread(target=loop, daemon=True).start()


def run_tail(cmd):
    """run cmd, stream its output to the log, return (exit code, last ~12 lines) so crashes can be reported to Discord."""
    from collections import deque
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    last = deque(maxlen=12)
    for line in p.stdout:
        sys.stdout.write(line); sys.stdout.flush()
        if 'possibly delisted' not in line: last.append(line.rstrip()[:180])
    return p.wait(), '\n'.join(last)[-1500:]


SCREENER_RUNNING = {'on': False}


def run_site_push():
    """Push live/site_snapshot.json to the website whenever the screener rewrites it (and every 10 min regardless)."""
    import threading, requests
    url, tok = os.environ.get('BACKEND_URL', '').rstrip('/'), os.environ.get('SITE_TOKEN', '')
    if not url or not tok: log('site push off (BACKEND_URL / SITE_TOKEN not set)'); return
    f = os.path.join(ROOT, 'live', 'site_snapshot.json')
    def loop():
        last, sent_at, made, err_at, ext_at = None, 0, 0, 0, 0
        while True:
            try:
                stale = not os.path.exists(f) or time.time() - os.path.getmtime(f) > 1800
                if not made and not stale:                                   # Dec 17 2026: at boot, rebuild a snapshot that predates the site's newer fields
                    try: stale = not all(k in json.load(open(f)) for k in ('books', 'news', 'ng', 'outlook_archive'))
                    except Exception: stale = True
                if stale and not SCREENER_RUNNING['on'] and time.time() - made > 1800:
                    made = time.time(); log('building a site snapshot (screener not running)')
                    rc, tail = run_tail([sys.executable, '-u', 'live_screener.py', '--site-snapshot'])
                    if rc != 0 and time.time() - err_at > 6 * 3600:
                        err_at = time.time(); notify(f'⚠️ website snapshot failed (exit {rc}):\n```{tail}```')
                n = dt.datetime.now(ET); nm = n.hour * 60 + n.minute          # Oct 28 2026: the screener exits at 16:10, so after-hours / premarket prices come from here
                if not SCREENER_RUNNING['on'] and n.weekday() < 5 and (240 <= nm < 570 or 965 <= nm < 1200) and time.time() - ext_at > 300 and os.path.exists(f):
                    ext_at = time.time(); rc, tail = run_tail([sys.executable, '-u', 'live_screener.py', '--ext-refresh'])
                    if rc != 0: log('ext refresh failed', tail[-200:])
                if os.path.exists(f):
                    m = os.path.getmtime(f)
                    if m != last or time.time() - sent_at > 120:          # re-send often: a website redeploy forgets the pushed copy
                        r = requests.post(f'{url}/api/site/push', data=open(f, 'rb').read(), headers={'X-Site-Token': tok, 'Content-Type': 'application/json'}, timeout=30)
                        if r.ok: last, sent_at = m, time.time()
                        else: log('site push', r.status_code, r.text[:80])
            except Exception as e: log('site push failed', str(e)[:80])
            time.sleep(int(os.getenv('SITE_PUSH_POLL_S', '5')))        # Dec 17 2026: 5 s (was 30) so a Lock-in touch reaches the site fast; still sent only when the file changes
    threading.Thread(target=loop, daemon=True).start()


def run_note_refresh():
    """Dec 17 2026 (Rey): until the 09:00 note is written the website shows the latest one; if it predates the news-report + regime-board format,
    rebuild it once on boot with live_screener.py --analysis (display only: writes live/analysis.json and the site snapshot; no Discord posts, no trades)."""
    import threading, json
    def go():
        try:
            n = dt.datetime.now(ET); nm = n.hour * 60 + n.minute
            if 510 <= nm < 570: return                                     # 08:30-09:30: leave it to the 09:00 run
            f = os.path.join(ROOT, 'live', 'analysis.json')
            A = json.load(open(f)) if os.path.exists(f) else {}
            if (((A or {}).get('article') or {}).get('overlay') or {}).get('tables'): return
            log('rebuilding the morning note in the news-report format (website shows it until the 09:00 note)')
            rc, tail = run_tail([sys.executable, '-u', 'live_screener.py', '--analysis']); log('note rebuild rc', rc, tail[-300:])
        except Exception as e: log('note rebuild failed', str(e)[:100])
    threading.Thread(target=go, daemon=True).start()


def run_midsmall():
    """Nov 12 2026: the mid/small-cap ($1-2) screener runs in this same worker (no second paid service): started 09:25 ET on weekdays, it posts to #mid-small-cap and exits itself at the close; restarted if it crashes inside the session."""
    import threading
    if os.environ.get('MIDSMALL_ON') != '1': return log('old 1h mid/small screener OFF (replaced Nov 25 2026 by the sub-$5 daily-flip alert, daily_small.py); MIDSMALL_ON=1 restores it')
    args = os.environ.get('MIDSMALL_ARGS', '--loop').split()
    def loop():
        while True:
            now = dt.datetime.now(ET); mins = now.hour * 60 + now.minute
            if os.environ.get('MIDSMALL_OFF') == '1' or now.weekday() >= 5 or not (9 * 60 + 25 <= mins < 16 * 60 + 5) and not os.environ.get('FORCE_START'):
                nxt = (now + dt.timedelta(days=1)).replace(hour=9, minute=25, second=0, microsecond=0) if (now.weekday() >= 5 or mins >= 16 * 60 + 5) else now.replace(hour=9, minute=25, second=0, microsecond=0)
                while nxt.weekday() >= 5: nxt += dt.timedelta(days=1)
                time.sleep(max(60, min(1800, (nxt - now).total_seconds()))); continue
            log('starting midsmall_screener.py', *args); t0 = time.time(); rc, tail = run_tail([sys.executable, '-u', 'midsmall_screener.py'] + args)
            log(f'midsmall screener exited ({rc}) after {time.time() - t0:.0f}s')
            if rc != 0 and dt.datetime.now(ET).hour < 16: notify(f'⚠️ mid/small-cap screener stopped (exit {rc}); restarting in 60s:\n```{tail[-600:]}```')
            if os.environ.get('SERVICE_ONCE'): return
            time.sleep(60 if rc != 0 else 120)
    threading.Thread(target=loop, daemon=True).start()


def webull_env():
    """Nov 24 2026: Render holds the Webull credentials in ONE variable named 'webull_api'; the Webull code reads WEBULL_APP_KEY and WEBULL_APP_SECRET. If those two are missing, split 'webull_api' into them
    (accepts JSON {"app_key":..,"app_secret":..}, 'KEY=..,SECRET=..' pairs, or 'key:secret' / 'key,secret' / 'key secret' / two lines). Child processes inherit the result. Never prints the values."""
    import json as _json, re
    if os.environ.get('WEBULL_APP_KEY') and os.environ.get('WEBULL_APP_SECRET'): return
    raw = (os.environ.get('webull_api') or os.environ.get('WEBULL_API') or '').strip()
    if not raw: return
    k = sc = None
    try:
        j = _json.loads(raw)
        if isinstance(j, dict):
            for a, b in j.items():
                a = str(a).lower().replace('_', '')
                if 'secret' in a: sc = str(b)
                elif 'key' in a or a in ('appid', 'id'): k = str(b)
    except ValueError:
        pairs = dict((p.group(1).lower().replace('_', ''), p.group(2)) for p in re.finditer(r'([A-Za-z_]+)\s*[=:]\s*([^\s,;|]+)', raw))
        if any('secret' in a for a in pairs): sc = next(v for a, v in pairs.items() if 'secret' in a); k = next((v for a, v in pairs.items() if 'key' in a and 'secret' not in a), None)
        else:
            parts = [t for t in re.split(r'[\s,;:|]+', raw) if t]
            if len(parts) == 2: k, sc = parts
            else: return log(f"webull_api found but has {len(parts)} part(s); need an app key AND an app secret (WEBULL_APP_KEY / WEBULL_APP_SECRET)")
    if k and sc: os.environ['WEBULL_APP_KEY'], os.environ['WEBULL_APP_SECRET'] = k, sc; log('Webull credentials loaded from the webull_api variable')
    else: log('webull_api found but could not find both an app key and an app secret in it')


GAMMA_SYMS = os.environ.get('GAMMA_SYMBOLS', 'QQQ,TSLA,NVDA,AAPL,AMD,AMZN,GOOGL,MSFT,META,COST,ADBE,CAT,CRM,DIS,HD,IBM,JPM,MCD,ORCL,SBUX,TGT,UNH,UPS,WMT')   # 24 names: QQQ + the 23 signal-model names (option_models.py)


PCV_EXTRA = os.environ.get('PCV_EXTRA_SYMBOLS', 'ABNB,APP,AVGO,BA,BKNG,C,CMG,COIN,CRWD,CVNA,DLTR,ENPH,FDX,GEV,GS,HOOD,LLY,LMT,LRCX,LULU,MU,NFLX,OXY,PANW,PENN,PLTR,PYPL,QCOM,SMCI,UBER,WYNN')   # Nov 24 2026: 31 more live-universe names for the put/call volume signal (chain pull only, no heatmap)
def run_gamma_job():
    """Nov 24 2026: keep live/neg_gamma.json fresh for the negative-gamma Discord channel. Read-only Webull market data (never orders).
    16:15 ET: log the option chain, then build net gamma (gex_heatmap.py -> live/neg_gamma.json). 08:30 ET: re-pull for the prior-close open interest and rebuild.
    Needs WEBULL_APP_KEY + WEBULL_APP_SECRET in the environment; without them it logs once and stays off. Never raises into the screener."""
    import threading
    if not (os.environ.get('WEBULL_APP_KEY') and os.environ.get('WEBULL_APP_SECRET')): return log('gamma job off (WEBULL_APP_KEY / WEBULL_APP_SECRET not set)')
    def once(tag, oi):
        cmd = [sys.executable, '-u', 'webull_options_log.py', '--symbols', GAMMA_SYMS + ('' if oi or not PCV_EXTRA else ',' + PCV_EXTRA)] + (['--oi-refresh'] if oi else [])
        rc, tail = run_tail(cmd)
        if rc != 0: return notify(f'⚠️ gamma job ({tag}): option chain pull failed (exit {rc})\n```{tail[-500:]}```')
        rc, tail = run_tail([sys.executable, '-u', 'gex_heatmap.py', '--symbols', GAMMA_SYMS])
        log(f'gamma job ({tag}) done, exit {rc}')
        if not oi:                                                       # close run only: the 08:30 refresh has pre-market volume = 0
            rc2, tail2 = run_tail([sys.executable, '-u', 'option_models.py', '--update']); log('option models update:', tail2.strip().splitlines()[-1][:120] if tail2.strip() else rc2)
        if rc != 0: notify(f'⚠️ gamma job ({tag}): gamma build failed (exit {rc})\n```{tail[-500:]}```')
    def loop():
        done = set()
        while True:
            try:
                n = dt.datetime.now(ET); nm = n.hour * 60 + n.minute
                if n.weekday() < 5:
                    for tag, lo, hi, oi in (('close', 16 * 60 + 15, 18 * 60, False), ('oi', 8 * 60 + 30, 9 * 60 + 20, True)):
                        key = (n.date(), tag)
                        if lo <= nm < hi and key not in done: done.add(key); once(tag, oi)
            except Exception as e: log('gamma job error', str(e)[:100])
            time.sleep(60)
    threading.Thread(target=loop, daemon=True).start(); log('gamma job on:', GAMMA_SYMS)


def run_daily_small():
    """Nov 25 2026: sub-$5 DAILY vector flip alert (daily_small.py), weekdays once after the close (16:20-18:00 ET). Posts to DAILYSMALL_CHANNEL_ID (falls back to the mid/small channel). Never raises into the worker; DAILYSMALL_OFF=1 disables it."""
    import threading
    if os.environ.get('DAILYSMALL_OFF') == '1': return log('daily small job off (DAILYSMALL_OFF=1)')
    def loop():
        done = set()
        while True:
            try:
                n = dt.datetime.now(ET); nm = n.hour * 60 + n.minute
                if n.weekday() < 5 and 16 * 60 + 20 <= nm < 18 * 60 and n.date() not in done:
                    done.add(n.date()); import daily_small; fired, exits = daily_small.scan(); log(f'daily small job: {len(fired)} alerts, {len(exits)} exits')
            except Exception as e: log('daily small job error', str(e)[:120]); notify(f'\u26a0\ufe0f daily small job failed: {str(e)[:300]}')
            time.sleep(60)
    threading.Thread(target=loop, daemon=True).start(); log('daily small job on')


def run_highprob():
    """Dec 10 2026: high-probability DAILY bot (highprob.py; reports 695/697/700): 15:40 ET preview of flips forming (buy at the close), 16:20 ET confirm on the
    final bar. Posts to HIGHPROB_CHANNEL_ID (falls back to OPS_CHANNEL_ID, then the large-cap channel with a [HIGH-PROB] prefix). HIGHPROB_OFF=1 disables it."""
    import threading
    if os.environ.get('HIGHPROB_OFF') == '1': return log('high-prob job off (HIGHPROB_OFF=1)')
    def loop():
        done = set(); tries = {}
        while True:
            try:
                n = dt.datetime.now(ET); nm = n.hour * 60 + n.minute
                if n.weekday() < 5:
                    for mode, lo, hi in (('preview', 15 * 60 + 40, 15 * 60 + 52), ('close', 16 * 60 + 20, 18 * 60)):
                        key = (n.date(), mode)
                        if lo <= nm < hi and key not in done and time.time() - tries.get(key, 0) > 600:
                            tries[key] = time.time(); rc, tail = run_tail([sys.executable, '-u', 'highprob.py', '--mode', mode])   # own process: yfinance is not thread-safe
                            if rc != 3 or mode == 'preview': done.add(key)
                            log(f'high-prob {mode}: exit {rc}' + (' (bar not updated yet, retry in 10 min)' if rc == 3 else ''))
                            if rc not in (0, 3): notify(f'\u26a0\ufe0f high-prob {mode} failed (exit {rc}):\n```{tail[-600:]}```')
            except Exception as e: log('high-prob job error', str(e)[:120]); notify(f'\u26a0\ufe0f high-prob job failed: {str(e)[:300]}')
            time.sleep(30)
    threading.Thread(target=loop, daemon=True).start(); log('high-prob job on')


def run_tree():
    """Jan 2 2027 (Rey: "yea lets do tier a only ... delete the big trades replace it with this"): the TIER A tree in the old big-trades (expected-move) channel
    (tree_live.py; research 981 / 993 / 995 / 996). Start-up: seed the book from the last ~45 days if there is no ledger, then the one-time intro post (backtest +
    monthly heatmap + what to expect). Weekdays: 09:20 ET prep (1h / daily history), a scan after every 15m close 09:45-15:45, 15:47 preview (sell-at-the-close
    heads-up), 16:05 close (the final bar: 16:00 exits and 15:45 entries). Own processes (yfinance is not thread-safe). TREE_OFF=1 disables it."""
    import threading
    if os.environ.get('TREE_OFF') == '1': return log('tree job off (TREE_OFF=1)')
    def call(mode):
        rc, tail = run_tail([sys.executable, '-u', 'tree_live.py', '--mode', mode])
        if rc not in (0, 3): notify(f'\u26a0\ufe0f tier A {mode} failed (exit {rc}):\n```{tail[-600:]}```')
        return rc
    def loop():
        try:
            if not os.path.exists(os.path.join(ROOT, 'live', 'tree_ledger.json')): log('tier A: seeding the book'); call('seed')
            call('intro')
        except Exception as e: log('tier A start-up error', str(e)[:120])
        done, tries = set(), {}
        slots = [('prep', 9 * 60 + 20, 9 * 60 + 40, 300)] + [('scan', c, c + 12, 75) for c in range(9 * 60 + 45, 15 * 60 + 46, 15)] + [('preview', 15 * 60 + 47, 15 * 60 + 55, 120), ('close', 16 * 60 + 5, 17 * 60 + 30, 300)]
        while True:
            try:
                n = dt.datetime.now(ET); nm = n.hour * 60 + n.minute
                if n.weekday() < 5:
                    for mode, lo, hi, gap in slots:
                        key = (n.date(), mode, lo)
                        if not (lo <= nm < hi) or key in done or time.time() - tries.get(key, 0) < gap: continue
                        if mode == 'scan' and nm == lo and n.second < 25: continue            # give the feed ~25 s to print the closed bar
                        tries[key] = time.time(); rc = call(mode)
                        if rc != 3: done.add(key)
                        if len(done) > 400: done = {k for k in done if k[0] == n.date()}
            except Exception as e: log('tier A job error', str(e)[:120]); notify(f'\u26a0\ufe0f tier A job failed: {str(e)[:300]}')
            time.sleep(5)
    threading.Thread(target=loop, daemon=True).start(); log('tier A job on')


def run_expmove():
    """Dec 22 2026 (Rey: "replace the neg gamma flips and add this small caps and large cap signals"): nightly refit of the expected-move models (expmove.py)
    that pick the flips for the expected-move channel (the old neg-gamma channel). Builds at start-up if the models are older than the last close, then
    weekdays at 18:10 ET (after the sub-$5 daily scan, reusing its daily bars). EXPMOVE_OFF=1 disables it."""
    import threading
    if os.environ.get('EXPMOVE_OFF') == '1': return log('expmove job off (EXPMOVE_OFF=1)')
    def go(tag):
        try:
            import expmove as EM, daily_small as DS
            D = DS._LAST_D.get('d') if DS._LAST_D.get('day') == pd_today() else None
            M = EM.build(D_sc=D); log(f"expmove build ({tag}): {len(M.get('models', {}))} models, {len(M.get('daily', {}))} names")
            if M.get('nn') and M.get('nn') != 'ok': notify(f"\u26a0\ufe0f NN + BiLSTM training ({tag}) {M['nn'][:300]} - large caps fall back to the ridge")
            if len(M.get('models', {})) < 4: notify(f"\u26a0\ufe0f expected-move build ({tag}) fitted only {len(M.get('models', {}))} of 4 models: {sorted(M.get('models', {}))}")
        except Exception as e: log('expmove build error', str(e)[:160]); notify(f'\u26a0\ufe0f expected-move build failed ({tag}): {str(e)[:300]}')
    def loop():
        try:
            import expmove as EM
            if EM.stale(): go('start-up')
        except Exception as e: log('expmove start-up error', str(e)[:120])
        n0 = dt.datetime.now(ET); done = {n0.date()} if n0.hour * 60 + n0.minute >= 18 * 60 + 10 else set()
        while True:
            n = dt.datetime.now(ET); nm = n.hour * 60 + n.minute
            if n.weekday() < 5 and nm >= 18 * 60 + 10 and n.date() not in done: done.add(n.date()); go('nightly')
            time.sleep(120)
    threading.Thread(target=loop, daemon=True).start(); log('expmove job on')
def pd_today():
    import pandas as pd; return pd.Timestamp.now(tz='America/New_York').tz_localize(None).normalize()

def run_cross_watch():
    """Dec 1 2026: intraday CROSS alert for the sub-$5 daily vector (cross_watch.py): watch list built before the premarket, Webull quotes polled every ~30 s, one alert per name per day. CROSSWATCH_OFF=1 disables it."""
    import threading
    def loop():
        try:
            import cross_watch; cross_watch.run_loop()
        except Exception as e: log('cross watch stopped', str(e)[:120]); notify(f'\u26a0\ufe0f cross watch stopped: {str(e)[:300]}')
    threading.Thread(target=loop, daemon=True).start()


def run_fast_watch():
    """Dec 9 2026: 5m-close signals on the 15m / 1h vectors of the most volatile S&P names (fast_watch.py). FASTWATCH_OFF=1 disables it."""
    import threading
    def loop():
        try:
            import fast_watch; fast_watch.run_loop()
        except Exception as e: log('fast watch stopped', str(e)[:120]); notify(f'\u26a0\ufe0f fast watch stopped: {str(e)[:300]}')
    threading.Thread(target=loop, daemon=True).start()


def run_index_flow():
    """Dec 26 2026 (Rey: "add the forced buying to the large cap screener, only signal the indexes"): month-end / turn-of-month flow trades on QQQ and SPY's 15m vectors,
    posted in #large-cap (index_flow.py, research 903). Alerts only. INDEXFLOW_OFF=1 disables it."""
    import threading
    def loop():
        try:
            import index_flow; index_flow.run_loop()
        except Exception as e: log('index flow stopped', str(e)[:120]); notify(f'\u26a0\ufe0f index flow stopped: {str(e)[:300]}')
    threading.Thread(target=loop, daemon=True).start()


def main():
    setup(); webull_env(); log('screener worker up; args', ARGS)
    run_midsmall()
    if os.environ.get('RUN_BOT') == '1': run_bot()
    run_site_push(); run_note_refresh(); run_gamma_job(); run_daily_small(); run_highprob(); run_cross_watch(); run_fast_watch(); run_expmove(); run_index_flow(); run_tree()
    done, warned = None, None
    while True:
        now = dt.datetime.now(ET)
        if not (in_window(now) or os.environ.get('FORCE_START')) or done == now.date():
            nxt = next_start(now); log('idle until', nxt.strftime('%a %Y-%m-%d %H:%M ET')); time.sleep(max(30, min(1800, (nxt - now).total_seconds()))); continue
        age, last = optvol_age_days()
        if age is None: notify('⚠️ screener: the options-ratio file is missing - run tools/weekly_ratio.sh on the Mac (it commits + pushes it).')
        elif age > MAX_AGE and warned != now.date() and not (os.environ.get('WEBULL_APP_KEY') and os.environ.get('WEBULL_APP_SECRET')): notify(f'⚠️ screener: the options-ratio file is {age} days old (last row {last}). Run tools/weekly_ratio.sh on the Mac.'); warned = now.date()
        restarts = 0; SCREENER_RUNNING['on'] = True
        while restarts < 8:
            t0 = time.time(); log('starting live_screener.py', ' '.join(ARGS))
            rc, tail = run_tail([sys.executable, '-u', 'live_screener.py'] + ARGS)
            if rc == 0: log('screener finished for the day'); break
            restarts += 1; notify(f'⚠️ screener stopped (exit {rc}) after {(time.time() - t0) / 60:.0f} min - restarting ({restarts}/8)' + (f'\n```{tail}```' if restarts in (1, 8) else '')); time.sleep(30)
        else: notify('🛑 screener crashed 8 times today - not restarting until tomorrow. Check the Render logs.')
        SCREENER_RUNNING['on'] = False
        if os.environ.get('WEBULL_APP_KEY') and os.environ.get('WEBULL_APP_SECRET'):      # Nov 26 2026: today's option volume from the Webull API, after the close
            try:
                for k in range(4):                                    # Dec 2 2026: the token check hit Webull's 429 (rate limit) at 16:16; wait and retry before bothering Discord
                    rc, tail = run_tail([sys.executable, '-u', 'tools/webull_optvol.py']); log('webull optvol rc', rc, 'try', k + 1, tail[-200:])
                    if rc == 0 or not ('429' in tail or 'TOO_MANY' in tail): break
                    time.sleep(300)
                if rc != 0: notify(f'⚠️ Webull option-volume pull failed (exit {rc}, {k + 1} tries):\n```{tail[-600:]}```')
            except Exception as e: log('webull optvol error', str(e)[:100])
        done = dt.datetime.now(ET).date()
        if os.environ.get('SERVICE_ONCE'): return


if __name__ == '__main__':
    main()
