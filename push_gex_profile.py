"""Push the GEX-by-strike profile (the SAME Webull option chain + math as the Discord heatmap, gex_heatmap.py / webull_greeks.py) to the site chart.
Read-only; no orders. gex_heatmap.py calls push_df() after every heatmap, so the site updates whenever the Discord heatmap does. Standalone:
  python3 push_gex_profile.py QQQ SPY TSLA        (needs the chain files from webull_options_log.py; BACKEND_URL and SITE_TOKEN in the environment)
Chart draws it as zone bands + a volume-profile-style bar column (red = dealers short gamma at that strike)."""
import os, sys, requests, numpy as np, pandas as pd
try:
    from dotenv import load_dotenv; load_dotenv('.env'); load_dotenv('discord_bot/.env')
except Exception: pass
import webull_greeks as WG
def pack(sym, df, now):
    d = WG.chain(df); S = float(df['spot'].iloc[0]); g = WG.greeks(d, S, now); g['gex'] = g.sgn * g.gamma * g.oi * 100 * S * S * 0.01
    g = g[g.exp.dt.normalize() >= now.normalize()]; g = g[(g.K > S * .85) & (g.K < S * 1.15)]
    net = g.groupby('K').gex.sum(); call = g[g.call].groupby('K').gex.sum().reindex(net.index).fillna(0.0); put = g[~g.call].groupby('K').gex.sum().reindex(net.index).fillna(0.0)
    sm = WG.summarize(sym, df, now); f = lambda v: None if v is None or v != v else round(float(v), 2)
    return dict(asof=str(now.date()), spot=f(S), zero_gamma=f(sm.get('gamma_flip')), call_wall=f(sm.get('call_wall')), put_wall=f(sm.get('put_wall')),
                strikes=[round(float(k), 2) for k in net.index], net=[round(float(v), 0) for v in net], call=[round(float(v), 0) for v in call], put=[round(float(v), 0) for v in put])
def send(symbols):
    url, tok = os.environ.get('BACKEND_URL', '').rstrip('/'), os.environ.get('SITE_TOKEN', '')
    if not url or not tok: print('gex profile push off (BACKEND_URL / SITE_TOKEN not set)'); return
    r = requests.post(url + '/api/site/gexprofile', json={'symbols': symbols}, headers={'X-Site-Token': tok}, timeout=30); print('gex profile push', r.status_code, r.text[:100])
def push_df(sym, df, now):
    try: send({sym.upper(): pack(sym, df, now)})
    except Exception as e: print('gex profile push failed', sym, repr(e)[:120])
if __name__ == '__main__':
    now = pd.Timestamp.now(tz='America/New_York').tz_localize(None); out = {}
    for sym in (sys.argv[1:] or ['QQQ', 'SPY']):
        try: df, f = WG.load(sym.upper()); out[sym.upper()] = pack(sym.upper(), df, now)
        except BaseException as e: print('skip', sym, str(e)[:100])
    if out: send(out)
