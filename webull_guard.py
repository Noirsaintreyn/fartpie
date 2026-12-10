"""ONE gate for every Webull login in this service (Dec 10 2026).

Why: Webull locks the OpenAPI login (HTTP 417 VERIFY_FAILURE_EXCEED_LIMIT) after 5 failed verifications, and every further attempt extends the lock.
From Dec 2 the saved token was expired; the live price feed (webull_feed: fast_watch / cross_watch / live_screener), the neg-gamma heatmap pull,
the 16:15 chain logger and the 16:16 ratio pull each started a NEW login on every poll -> locked.

Rules (state in live/webull_login_state.json on the persistent disk, shared by the screener, the bot and the job subprocesses):
  * after a 417 nobody contacts Webull for WEBULL_LOCK_HOLD_H hours (default 6)
  * while the login is broken, only an INTERACTIVE caller (Rey's own /gex, which can renew the token) may try; background callers raise at once
    and fall back to Yahoo / skip, with no Webull call
  * the first successful login sets ok=True and everything resumes without a restart
  * a missing state file starts LOCKED for the hold window (this file was added during the Dec 10 lockout)."""
import json, os, time
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT = os.path.dirname(os.path.abspath(__file__)); STATE = os.path.join(ROOT, 'live', 'webull_login_state.json')
HOLD = float(os.getenv('WEBULL_LOCK_HOLD_H', '6')) * 3600

def _save(s):
    os.makedirs(os.path.dirname(STATE), exist_ok=True); tmp = STATE + '.tmp'
    with open(tmp, 'w') as f: json.dump(s, f)
    os.replace(tmp, STATE)
def _load():
    try:
        with open(STATE) as f: return json.load(f)
    except FileNotFoundError:
        s = {'ok': False, 'block_until': time.time() + HOLD, 'why': 'started locked (Dec 10 2026 lockout)', 'at': time.time()}; _save(s); return s
    except Exception:
        return {}
def _et(ts): return datetime.fromtimestamp(ts, ZoneInfo('America/New_York')).strftime('%a %H:%M ET')

def allowed(interactive=False):
    s = _load()
    if s.get('block_until', 0) > time.time(): return False
    return interactive or s.get('ok') is not False
def gate(interactive=False):
    """raise (with no Webull call) if this caller must not log in now."""
    s = _load(); bu = s.get('block_until', 0)
    if bu > time.time(): raise RuntimeError(f'LOCKED_WAIT not contacting Webull until {_et(bu)} so the login lock can clear')
    if not interactive and s.get('ok') is False: raise RuntimeError('LOGIN_BROKEN Webull login not working - run /gex in Discord and approve the request in the Webull app')
def good():
    s = _load()
    if s.get('ok') is not True or s.get('block_until', 0): _save({'ok': True, 'block_until': 0, 'why': '', 'at': time.time()})
def bad(e):
    m = str(e); s = _load(); s.update(ok=False, why=m[:200], at=time.time())
    if '417' in m or 'VERIFY_FAILURE' in m: s['block_until'] = time.time() + HOLD
    _save(s)
def status():
    s = _load(); bu = s.get('block_until', 0)
    return 'locked until ' + _et(bu) if bu > time.time() else ('ok' if s.get('ok') else 'broken: ' + (s.get('why') or '?')[:80])
