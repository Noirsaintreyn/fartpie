"""Push the GEX-by-strike profile (same numbers as the Discord heatmap, discord_bot/gexchart.profile) to the site chart. Read-only; no orders.
Run on the Mac where Theta data lives (after gexchart.refresh), e.g. 16:20 ET:   python3 push_gex_profile.py QQQ SPY TSLA AAPL
Needs BACKEND_URL and SITE_TOKEN in .env.  The chart draws it as zone bands + a volume-profile-style bar column (red = dealer short gamma at that strike)."""
import os, sys, json, requests, numpy as np
try:
    from dotenv import load_dotenv; load_dotenv()
except Exception: pass
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'discord_bot'))
import gexchart as GX
def pack(tk):
    P = GX.profile(tk); G = P['G']; spot = P['spot']; G = G[(G.index > spot * .8) & (G.index < spot * 1.2)]
    f = lambda v: None if v != v else round(float(v), 2)
    return dict(asof=str(P['asof'].date()), spot=f(spot), zero_gamma=f(P['zero_gamma']), call_wall=f(P['call_wall']), put_wall=f(P['put_wall']),
                strikes=[round(float(k), 2) for k in G.index], net=[round(float(v), 0) for v in G.net], call=[round(float(v), 0) for v in G.call], put=[round(float(v), 0) for v in G.put])
if __name__ == '__main__':
    out = {}
    for tk in (sys.argv[1:] or ['QQQ', 'SPY']):
        try: out[tk.upper()] = pack(tk)
        except Exception as e: print('skip', tk, str(e)[:100])
    r = requests.post(os.environ['BACKEND_URL'].rstrip('/') + '/api/site/gexprofile', json={'symbols': out}, headers={'X-Site-Token': os.environ['SITE_TOKEN']}, timeout=30)
    print(r.status_code, r.text[:200])
