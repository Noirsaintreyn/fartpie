"""Dec 23 2026 (Rey: "wire that nn bilstm model into the discord"): the NN + BiLSTM expected-move model for LARGE-CAP 15m / 1h flips (research 837 B, HYB24).
A bidirectional LSTM (16 units each way) reads the 32 bars up to the flip bar (return / ATR, range / ATR, volume vs its 20-bar median, (close - vector level) / ATR,
vector state); an MLP (32 -> 16) joins it with the ridge's 15 inputs (daily state at the prior close + the flip bar) and predicts log(1 + run to the vector exit).
Trained nightly (python3 expmove_nn.py --train, its own process: torch stays out of the screener) on the flips that exited in the last 24 months (latest 12,000),
2 seeds averaged, 8 epochs. Top fifth = forecast >= the 80th percentile of its forecasts on the last 12 months of flips. Scoring is plain numpy (no torch needed).
Research (out of sample, 2018-26): Spearman with the run 0.359 vs the ridge's 0.340 on 15m (every era), 0.301 vs 0.287 on 1h; the top fifth's median run is the same
(2.0% / 4.2%), so it re-ranks more than it changes the picks. Sub-$5 stays on the ridge (the hybrid was not better there). Read-only: nothing here places an order."""
import json, os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); LIVE = os.getenv('LIVE_DIR', os.path.join(HERE, 'live')); WF = os.path.join(LIVE, 'expmove_nn.json')
STATS = {'15m': 'Out of sample 2018-26: rank correlation 0.359 vs the ridge 0.340, better in every era; top fifth ran a median 2.0% vs 0.3% for the bottom fifth',
         '1h': 'Out of sample 2018-26: rank correlation 0.301 vs the ridge 0.287, better in every era; top fifth ran a median 4.2% vs 0.9% for the bottom fifth'}
OOS = {'15m': {'19-21': (.34, .37), '22-23': (.36, .38), '24-26': (.31, .33)}, '1h': {'19-21': (.29, .31), '22-23': (.30, .32), '24-26': (.27, .27)}}   # (ridge, NN+BiLSTM) rho, 837
_W = {}


def _load():
    try:
        m = os.path.getmtime(WF)
        if _W.get('m') != m: _W.update(m=m, w=json.load(open(WF)))
        return _W['w']
    except Exception: return None


sig = lambda z: 1 / (1 + np.exp(-z))
def _lstm(x, wi, wh, bi, bh):
    H = wh.shape[1]; h = np.zeros(H); c = np.zeros(H)
    for t in range(len(x)):
        g = wi @ x[t] + bi + wh @ h + bh; i, f, gg, o = sig(g[:H]), sig(g[H:2 * H]), np.tanh(g[2 * H:3 * H]), sig(g[3 * H:])
        c = f * c + i * gg; h = o * np.tanh(c)
    return h


def _forward(P, xs, sq):
    A = {k: np.asarray(v, float) for k, v in P.items()}
    hf = _lstm(sq, A['l.weight_ih_l0'], A['l.weight_hh_l0'], A['l.bias_ih_l0'], A['l.bias_hh_l0'])
    hb = _lstm(sq[::-1], A['l.weight_ih_l0_reverse'], A['l.weight_hh_l0_reverse'], A['l.bias_ih_l0_reverse'], A['l.bias_hh_l0_reverse'])
    z = np.r_[xs, hf, hb]; z = np.maximum(A['f.0.weight'] @ z + A['f.0.bias'], 0); z = np.maximum(A['f.2.weight'] @ z + A['f.2.bias'], 0)
    return float((A['f.4.weight'] @ z + A['f.4.bias']).ravel()[0])


def score(tf, x, sq, W=None):
    """x: dict with expmove.FEAT; sq: (32, 5) pre-flip sequence. -> dict(run, top, cut_run, n) or None"""
    import expmove as EM
    W = W or _load(); m = (W or {}).get(f'lc|{tf}')
    if not m or sq is None: return None
    X = EM._X(pd.DataFrame([x]))
    if X.isna().any(axis=None): return None
    xs = (X.values[0] - np.array(m['mu'])) / np.array(m['sd']); s = (np.asarray(sq, float) - np.array(m['smu'])) / np.array(m['ssd'])
    p = float(np.mean([_forward(P, xs, s) for P in m['seeds']])) * m['ys'] + m['ym']
    return dict(run=float(np.expm1(p)), top=bool(p >= m['cut80']), cut_run=float(np.expm1(m['cut80'])), n=m['n'], asof=m['asof'])


def train(L, asof, months=24, seeds=(0, 1), epochs=8):
    import torch, expmove as EM; torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
    asof = pd.Timestamp(asof); w = L[(L.exit < asof) & (L.t >= asof - pd.DateOffset(months=months))].sort_values('t')
    X = EM._X(w); S = w[EM.SCOLS].values.astype(np.float32); y = np.log1p(w.run.values)
    ok = X.notna().all(axis=1).values & np.isfinite(S).all(1) & np.isfinite(y); w, X, S, y = w[ok].iloc[-12000:], X[ok].values[-12000:], S[ok][-12000:], y[ok][-12000:]
    if len(w) < 500: return None
    S = S.reshape(-1, EM.SEQ, 5); mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1; smu, ssd = S.reshape(-1, 5).mean(0), S.reshape(-1, 5).std(0); ssd[ssd == 0] = 1
    ym, ys = y.mean(), y.std() or 1.0; Xz, Sz, yz = (X - mu) / sd, (S - smu) / ssd, (y - ym) / ys
    T = lambda a: torch.tensor(np.asarray(a, np.float32))
    class Net(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.l = torch.nn.LSTM(5, 16, batch_first=True, bidirectional=True)
            s.f = torch.nn.Sequential(torch.nn.Linear(Xz.shape[1] + 32, 32), torch.nn.ReLU(), torch.nn.Linear(32, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
        def forward(s, x, q):
            h = s.l(q)[1][0]; return s.f(torch.cat([x, h[0], h[1]], 1)).squeeze(1)
    xa, qa, ya = T(Xz), T(Sz), T(yz); seedP, preds = [], []
    for sd_ in seeds:
        torch.manual_seed(sd_); rng = np.random.default_rng(sd_); m = Net(); opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-4)
        for ep in range(epochs):
            m.train(); perm = rng.permutation(len(Xz))
            for k in range(0, len(perm), 512):
                ix = perm[k:k + 512]; opt.zero_grad(); torch.nn.functional.mse_loss(m(xa[ix], qa[ix]), ya[ix]).backward(); opt.step()
        m.eval()
        with torch.no_grad(): preds.append(m(xa, qa).numpy())
        seedP.append({k: v.detach().numpy().tolist() for k, v in m.state_dict().items()})
    p = np.mean(preds, 0) * ys + ym; rec = (w.t >= asof - pd.DateOffset(months=12)).values
    return dict(asof=f'{asof:%Y-%m-%d}', n=int(len(w)), mu=mu.tolist(), sd=sd.tolist(), smu=smu.tolist(), ssd=ssd.tolist(), ym=float(ym), ys=float(ys),
                cut80=float(np.quantile(p[rec] if rec.sum() >= 100 else p, .8)), seeds=seedP)


def main():
    import expmove as EM
    t0 = time.time(); L = pd.read_parquet(EM.LEDGER); L['t'] = pd.to_datetime(L.t); L['exit'] = pd.to_datetime(L.exit); asof = EM._now(); out = {}
    for tf in ('15m', '1h'):
        m = train(L[(L.book == 'lc') & (L.tf == tf)], asof)
        if m: out[f'lc|{tf}'] = m
        print(f"nn lc {tf}: " + (f"trained on {m['n']} flips, top-fifth cut run +{np.expm1(m['cut80']):.1%}" if m else 'NOT trained (too few flips with sequences)'), flush=True)
    if not out: sys.exit('no NN model trained')
    json.dump(out, open(WF + '.tmp', 'w')); os.replace(WF + '.tmp', WF); print(f'nn done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    if '--train' in sys.argv: main()


# ---------------------------------------------------------------- the card posted with a large-cap expected-move signal
def card(tk, tf, q, i, r, out):
    """q: bars of tf (bar-start index), i: flip bar, r: expmove.score_bars result (NN fields + 'seq'). -> PNG path"""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle
    from matplotlib.colors import LinearSegmentedColormap
    import expmove as EM
    BG, PANEL, T1, T2, MUT, GRID, BLUE, RED, GRAY = '#05080f', '#0a1322', '#dfe7f1', '#b8c4d4', '#7d8ca0', '#1a2638', '#3d93ff', '#ff4d5e', '#8a96a8'
    W = _load() or {}; m = W.get(f'lc|{tf}', {})
    reg, lv, atr, _ = EM.run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q)))); lv = np.asarray(lv, float)
    a = max(0, i - 47); Q = q.iloc[a:i + 1]; n = len(Q); x = np.arange(n); w0 = n - EM.SEQ
    fig = plt.figure(figsize=(12, 6.75), dpi=110, facecolor=BG)
    fig.text(.035, .935, f"{tk} \u00b7 {tf} vector flip \u00b7 {pd.Timestamp(r['t']):%a %b %d %H:%M} ET", color=T1, fontsize=17, weight='bold')
    fig.text(.035, .895, 'NN + BiLSTM expected move: a bidirectional LSTM reads the bars into the flip, an MLP joins it with the stock\u2019s state', color=MUT, fontsize=10)
    fig.text(.965, .925, f"{r['run']:+.1%}", color=BLUE if r['top'] else T1, fontsize=30, weight='bold', ha='right')
    fig.text(.965, .885, ('TOP FIFTH' if r['top'] else 'below the top fifth') + f" \u00b7 cut +{r['cut_run']:.1%} \u00b7 ridge {r.get('ridge_run', float('nan')):+.1%}", color=T2, fontsize=10, ha='right')
    # A: price into the flip, the BiLSTM window shaded
    ax = fig.add_axes([.135, .43, .44, .41], facecolor=PANEL)
    ax.axvspan(w0 - .5, n - .5, color=BLUE, alpha=.07, lw=0)
    for k, (o_, h_, l_, c_) in enumerate(Q[['open', 'high', 'low', 'close']].values):
        col = '#4da3ff' if c_ >= o_ else RED; ax.plot([k, k], [l_, h_], color=col, lw=.8); ax.add_patch(Rectangle((k - .32, min(o_, c_)), .64, max(abs(c_ - o_), 1e-9), color=col, lw=0))
    ax.plot(x, lv[a:i + 1], color=GRAY, lw=1, ls=(0, (3, 2)), label='vector level')
    ax.annotate('flip', (n - 1, Q.high.iat[-1]), xytext=(n - 4, Q.high.max() + (Q.high.max() - Q.low.min()) * .08), color=T1, fontsize=9, arrowprops=dict(arrowstyle='->', color=T1, lw=.8))
    ax.text(w0, Q.high.max() + (Q.high.max() - Q.low.min()) * .1, f'what the BiLSTM reads: the last {EM.SEQ} bars', color=BLUE, fontsize=9, va='bottom')
    ax.set_xlim(-.8, n - .2); ax.set_ylim(Q.low.min() - (Q.high.max() - Q.low.min()) * .05, Q.high.max() + (Q.high.max() - Q.low.min()) * .2)
    ax.tick_params(colors=MUT, labelsize=8); ax.set_xticks([]); [s.set_color(GRID) for s in ax.spines.values()]; ax.grid(axis='y', color=GRID, lw=.5)
    # B: the sequence as the network sees it (standardized)
    bx = fig.add_axes([.135, .2, .44, .2], facecolor=PANEL); S = np.asarray(r.get('seq') or np.zeros((EM.SEQ, 5)), float)
    if m: S = (S - np.array(m['smu'])) / np.array(m['ssd'])
    cm = LinearSegmentedColormap.from_list('d', [RED, '#2b3445', BLUE]); bx.imshow(np.clip(S.T, -2.5, 2.5), aspect='auto', cmap=cm, vmin=-2.5, vmax=2.5, extent=(w0 - .5, n - .5, 4.5, -.5))
    bx.set_xlim(-.8, n - .2); bx.set_yticks(range(5)); bx.set_yticklabels(['return / ATR', 'range / ATR', 'volume vs median', 'distance to level', 'vector state'], color=T2, fontsize=8)
    bx.set_xticks([]); [s.set_color(GRID) for s in bx.spines.values()]; bx.tick_params(length=0)
    bx.set_title('the sequence as the network sees it (z-scores: blue high, red low)', color=T2, fontsize=8.5, loc='left')
    # C: the network
    cx = fig.add_axes([.6, .43, .365, .41], facecolor=BG); cx.set_xlim(0, 10); cx.set_ylim(0, 10); cx.axis('off')
    def box(x0, y0, w, h, t, s, ec):
        cx.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle='round,pad=0.08,rounding_size=0.25', fc=PANEL, ec=ec, lw=1.2)); cx.text(x0 + w / 2, y0 + h * .62, t, color=T1, fontsize=10, ha='center', weight='bold'); cx.text(x0 + w / 2, y0 + h * .28, s, color=MUT, fontsize=7.5, ha='center')
    box(.2, 6.6, 4.2, 2.4, 'BiLSTM', f'{EM.SEQ} bars \u00d7 5 \u2192 16 + 16 (\u2192 \u2190)', BLUE)
    box(.2, 2.2, 4.2, 2.4, 'Stock state', '15 inputs: ATR, RV d/w/m, SMA dist,\nreturns, $vol, flip bar', GRAY)
    box(5.4, 4.4, 2.2, 2.4, 'MLP', '32 \u2192 16', T2)
    box(8.0, 4.4, 1.9, 2.4, 'run', f"{r['run']:+.1%}", BLUE if r['top'] else T2)
    for (x1, y1, x2, y2) in ((4.5, 7.8, 5.35, 6.1), (4.5, 3.4, 5.35, 5.1), (7.65, 5.6, 7.95, 5.6)): cx.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='->', color=MUT, lw=1))
    cx.text(5, .6, f"refit nightly on the last 24 months of flips ({m.get('n', '?')}), 2 seeds averaged", color=MUT, fontsize=8, ha='center')
    # D: out-of-sample skill vs the ridge
    dx = fig.add_axes([.64, .2, .32, .17], facecolor=PANEL); E = OOS.get(tf, {}); k = np.arange(len(E))
    dx.bar(k - .19, [v[0] for v in E.values()], .36, color=GRAY, label='ridge'); dx.bar(k + .19, [v[1] for v in E.values()], .36, color=BLUE, label='NN + BiLSTM')
    for j_, v in enumerate(E.values()): dx.text(j_ + .19, v[1] + .008, f'{v[1]:.2f}', color=T2, fontsize=7.5, ha='center')
    dx.set_xticks(k); dx.set_xticklabels(list(E), color=T2, fontsize=8); dx.set_ylim(0, .52); dx.tick_params(colors=MUT, labelsize=7.5); dx.grid(axis='y', color=GRID, lw=.5); [s.set_color(GRID) for s in dx.spines.values()]
    dx.set_title('out-of-sample rank correlation with the run, by era', color=T2, fontsize=8.5, loc='left'); dx.legend(fontsize=7.5, frameon=False, labelcolor=T2, loc='upper left', ncol=2)
    fig.text(.035, .1, 'Forecast = run to the vector exit (the highest high before the vector flips back bear). Exit stays the vector flip.', color=MUT, fontsize=8)
    fig.text(.035, .07, f"{STATS.get(tf, '')}. It ranks how far a move runs, not whether the trade makes money.", color=MUT, fontsize=8)
    fig.savefig(out, facecolor=BG); plt.close(fig); return out
