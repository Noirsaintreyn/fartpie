"""Push the options-flow profile (gamma, vanna, charm, vega, put/call volume, skew, IV) (the SAME Webull option chain + math as the Discord heatmap, gex_heatmap.py / webull_greeks.py) to the site chart.
Read-only; no orders. gex_heatmap.py calls push_df() after every heatmap, so the site updates whenever the Discord heatmap does. Standalone:
  python3 push_gex_profile.py QQQ SPY TSLA        (needs the chain files from webull_options_log.py; BACKEND_URL and SITE_TOKEN in the environment)
Chart draws it as zone bands + a volume-profile-style bar column (red = dealers short gamma at that strike)."""
import os, sys, requests, numpy as np, pandas as pd
try:
    from dotenv import load_dotenv; load_dotenv('.env'); load_dotenv('discord_bot/.env')
except Exception: pass
import webull_greeks as WG
def pack(sym, df, now):
    """per-strike layers (all dealer-convention $, calls +, puts -): gamma ($/1%), vanna, charm, vega, plus contract volume calls/puts; and the whole-chain summary the neg-gamma flip model reads."""
    d = WG.chain(df); S = float(df['spot'].iloc[0]); g = WG.greeks(d, S, now); m = g.oi * 100
    g['gex'] = g.sgn * g.gamma * m * S * S * 0.01; g['van'] = g.sgn * g.vanna * m * S; g['chm'] = g.sgn * g.charm * m * S; g['veg'] = g.vega * m
    g = g[g.exp.dt.normalize() >= now.normalize()]; g = g[(g.K > S * .85) & (g.K < S * 1.15)]
    by = lambda c: g.groupby('K')[c].sum()
    net = by('gex'); ix = net.index
    cv = g[g.call].groupby('K').vol.sum().reindex(ix).fillna(0.0); pv = g[~g.call].groupby('K').vol.sum().reindex(ix).fillna(0.0)
    sm = WG.summarize(sym, df, now); f = lambda v: None if v is None or v != v else round(float(v), 2)
    c_oi = float(d[d.call].oi.sum()); p_oi = float(d[~d.call].oi.sum()); c_v = float(d[d.call].vol.sum()); p_v = float(d[~d.call].vol.sum())
    summ = dict(gex=f(sm.get('gex')), dex=f(sm.get('dex')), vanna=f(sm.get('vanna')), vega=f(sm.get('vega')), charm=f(sm.get('charm')), iv=f(sm.get('iv')), skew=f(sm.get('skew')),
                pcv=f(p_v / c_v) if c_v > 0 else None, pcoi=f(p_oi / c_oi) if c_oi > 0 else None, act=f(c_v + p_v), expiry=sm.get('expiry'))
    r0 = lambda x: [round(float(v), 0) for v in x]
    return dict(asof=str(now.date()), spot=f(S), zero_gamma=f(sm.get('gamma_flip')), call_wall=f(sm.get('call_wall')), put_wall=f(sm.get('put_wall')), sum=summ,
                strikes=[round(float(k), 2) for k in ix], net=r0(net), vanna=r0(by('van')), charm=r0(by('chm')), vega=r0(by('veg')), cvol=r0(cv), pvol=r0(pv))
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
