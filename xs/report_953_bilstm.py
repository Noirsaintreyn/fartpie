"""953 (declared in IDEOLOGY before results, with the flip-sequence amendment): BiLSTM on (A) the last 64 bars and (A2) the last <= 64 prior flips, target XR.
B = boosting on the 949b features; C / C2 / C3 = B + out-of-fold BiLSTM scores. Placebo = BiLSTM on shuffled XR. Run from the repo root."""
import sys, time, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
import torch, torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
from report_952_tda import base_table, B949, HP
torch.set_num_threads(2); TFS = ['15m', '1h', '4h', 'D']; MAXF = 64; MINF = 8
E = base_table(); E['val'] = (E.t >= '2021-07-01') & (E.t < '2022-01-01'); E['fit'] = (E.half == 'train') & ~E.val
z = np.load('/home/claude/data938/seq953.npz'); SB = dict(zip(z['ids'].tolist(), range(len(z['ids'])))); SBAR = z['S']
# ---- static inputs
for k, tf in enumerate(TFS): E[f'tf_{tf}'] = (E.tf == tf).astype(float)
E['latrp'] = np.log(E.atrp); STAT = ['side', 'stop_atr', 'latrp'] + [f'tf_{tf}' for tf in TFS]
# ---- flip sequences (prior flips of the same name and timeframe; every prior trade has exited by the current flip bar)
E = E.sort_values('t'); FF = ['same', 'R', 'XR', 'mfe', 'lbars', 'stop_atr', 'FLIPBAR', 'WIN', 'lgap']; FSEQ = {}
for (tk, tf), g in E.groupby(['tk', 'tf']):
    side = g.side.values; R = g.R.values; XR = g.XR.values; mfe = np.clip(g.mfe.values, 0, 20); lb = np.log1p(g.bars.values); st = g.stop_atr.values; fb = g.FLIPBAR.values; w = g.WIN.values; tt = g.t.values
    for n, rid in enumerate(g.index):
        if n < MINF: continue
        a = max(0, n - MAXF); gap = np.log1p((tt[n] - tt[a:n]).astype('timedelta64[h]').astype(float) / 24)
        FSEQ[rid] = np.stack([side[a:n] * side[n], R[a:n], XR[a:n], mfe[a:n], lb[a:n], st[a:n], fb[a:n], w[a:n], gap], axis=1).astype(np.float32)
print(f"953 on {len(E):,} flips: bar sequences {len(SB):,}, flip sequences {len(FSEQ):,} (>= {MINF} prior flips)", flush=True)

class Net(nn.Module):
    def __init__(s, din, dst):
        super().__init__(); s.lstm = nn.LSTM(din, 32, batch_first=True, bidirectional=True); s.head = nn.Sequential(nn.Linear(64 + dst, 32), nn.ReLU(), nn.Dropout(.2), nn.Linear(32, 1))
    def forward(s, x, st, lens=None):
        if lens is not None: x = pack_padded_sequence(x, lens, batch_first=True, enforce_sorted=False)
        _, (h, _) = s.lstm(x); return s.head(torch.cat([h[0], h[1], st], 1)).squeeze(1)

def tensors(rids, kind):
    if kind == 'bar':
        X = SBAR[[SB[r] for r in rids]]; return torch.tensor(X), None
    seqs = [FSEQ[r] for r in rids]; L = np.array([len(q) for q in seqs]); X = np.zeros((len(seqs), MAXF, len(FF)), np.float32)
    for k, q in enumerate(seqs): X[k, :len(q)] = q
    return torch.tensor(X), torch.tensor(L)

def train(rid_fit, rid_val, kind, seed, y_override=None):
    torch.manual_seed(seed); np.random.seed(seed)
    Xf, Lf = tensors(rid_fit, kind); Xv, Lv = tensors(rid_val, kind)
    mask = (Xf.abs().sum(2) > 0) if kind == 'flip' else torch.ones(Xf.shape[:2], dtype=bool)
    mu = Xf[mask].mean(0); sd = Xf[mask].std(0) + 1e-6; nrm = lambda X: (X - mu) / sd
    Sf = E.loc[rid_fit, STAT].values.astype(np.float32); smu, ssd = Sf.mean(0), Sf.std(0) + 1e-6
    st_f = torch.tensor((Sf - smu) / ssd); st_v = torch.tensor(((E.loc[rid_val, STAT].values - smu) / ssd).astype(np.float32))
    yf = torch.tensor((y_override if y_override is not None else E.loc[rid_fit, 'XR'].values).astype(np.float32)); yv = torch.tensor(E.loc[rid_val, 'XR'].values.astype(np.float32))
    Xf, Xv = nrm(Xf), nrm(Xv)
    if kind == 'flip':                       # keep padding at zero after normalising
        Xf = Xf * (torch.arange(MAXF)[None, :, None] < Lf[:, None, None]); Xv = Xv * (torch.arange(MAXF)[None, :, None] < Lv[:, None, None])
    net = Net(Xf.shape[2], st_f.shape[1]); opt = torch.optim.Adam(net.parameters(), 1e-3); lossf = nn.HuberLoss(delta=1.0); best = (1e9, None); bad = 0
    for ep in range(30):
        net.train(); perm = torch.randperm(len(yf))
        for b in range(0, len(perm), 256):
            ix = perm[b:b + 256]; opt.zero_grad(); out = net(Xf[ix], st_f[ix], Lf[ix] if Lf is not None else None); l = lossf(out, yf[ix]); l.backward(); opt.step()
        net.eval()
        with torch.no_grad(): vl = lossf(net(Xv, st_v, Lv), yv).item()
        if vl < best[0] - 1e-4: best = (vl, {k: v.clone() for k, v in net.state_dict().items()}); bad = 0
        else:
            bad += 1
            if bad >= 4: break
    net.load_state_dict(best[1]); net.eval()
    def predict(rids):
        X, L = tensors(rids, kind); X = nrm(X)
        if kind == 'flip': X = X * (torch.arange(MAXF)[None, :, None] < L[:, None, None])
        St = torch.tensor(((E.loc[rids, STAT].values - smu) / ssd).astype(np.float32)); out = []
        with torch.no_grad():
            for b in range(0, len(rids), 4096): out.append(net(X[b:b + 4096], St[b:b + 4096], L[b:b + 4096] if L is not None else None).numpy())
        return np.concatenate(out)
    return predict, ep + 1, best[0]

def has(kind): return E.index.isin(list(SB.keys())) if kind == 'bar' else E.index.isin(list(FSEQ.keys()))
for kind in ('bar', 'flip'):
    ok = has(kind); fit = E.index[ok & E.fit]; val = E.index[ok & E.val]; allr = E.index[ok]; t0 = time.time()
    preds = []
    for seed in (0, 1, 2):
        p, ne, vl = train(fit, val, kind, seed); preds.append(p(allr)); print(f"  {kind} seed {seed}: {ne} epochs, val Huber {vl:.4f} ({time.time() - t0:.0f}s)", flush=True)
    E.loc[allr, f'S_{kind}'] = np.mean(preds, axis=0)
    p, ne, vl = train(fit, val, kind, 9, y_override=np.random.default_rng(9).permutation(E.loc[fit, 'XR'].values)); E.loc[allr, f'P_{kind}'] = p(allr)
    print(f"  {kind} placebo: {ne} epochs, val Huber {vl:.4f}", flush=True)
    # out-of-fold scores in 2019-21: train on two years, predict the third (early stop on the last 15% of the fitting years by time)
    E[f'O_{kind}'] = np.nan
    for yr in (2019, 2020, 2021):
        tr = E.index[ok & (E.half == 'train') & (E.yr != yr)]; ts = E.loc[tr].t; cut = ts.quantile(.85); f_ = tr[ts.values < cut]; v_ = tr[ts.values >= cut]
        p, ne, vl = train(f_, v_, kind, 5); hold = E.index[ok & (E.yr == yr)]; E.loc[hold, f'O_{kind}'] = p(hold)
    E.loc[E.index[ok & (E.half == 'test')], f'O_{kind}'] = E.loc[E.index[ok & (E.half == 'test')], f'S_{kind}']
    print(f"  {kind} out-of-fold done ({time.time() - t0:.0f}s)", flush=True)
E.to_pickle('/home/claude/data938/events953.pkl')

print('\nTEST-YEARS TOP FIFTH (cut = 80th percentile of training-period predictions, per timeframe). cells: WIN / R / XR / peak (n) | eras R')
def top(G, col):
    tr = G[(G.half == 'train') & G[col].notna()]; te = G[(G.half == 'test') & G[col].notna()]; c = np.quantile(tr[col], .8); return te[te[col] >= c], te
def line(tp): return f"{tp.WIN.mean():.1%} / {tp.R.mean():+.2f} / {tp.XR.mean():+.2f} / {tp.mfe.median():.2f} (n {len(tp)}) | " + ' ; '.join(f"{e} {q.R.mean():+.2f}" for e, q in tp.groupby('era') if len(q) >= 15)
res = {a: [] for a in ('A', 'A2', 'C', 'C2', 'C3')}
for tf in TFS:
    G = E[E.tf == tf].copy(); trn = G[G.half == 'train']; fsb = [f for f in B949 if not (tf == 'D' and f == 'TODm')]
    mB = HGBR(**HP).fit(trn[fsb], trn.XR); G['B'] = mB.predict(G[fsb])
    for nm, extra in (('C', ['O_bar']), ('C2', ['O_flip']), ('C3', ['O_bar', 'O_flip'])):
        m = HGBR(**HP).fit(trn[fsb + extra], trn.XR); G[nm] = m.predict(G[fsb + extra])
    G['A'] = G.S_bar; G['A2'] = G.S_flip; G['PA'] = G.P_bar; G['PA2'] = G.P_flip
    tpB, teB = top(G, 'B'); print(f"  -- {tf}: all test flips {teB.WIN.mean():.1%} / {teB.R.mean():+.2f} / {teB.XR.mean():+.2f}\n     B  (949b boosting)   {line(tpB)}")
    for nm in ('A', 'A2', 'PA', 'PA2', 'C', 'C2', 'C3'):
        tp, te = top(G, nm)
        if nm in ('A', 'A2', 'PA', 'PA2'):        # compare with B on the same flips (those that have a sequence)
            sub = G[G[nm].notna()]; tpb, _ = top(sub, 'B'); ref = tpb
        else: ref = tpB
        ne = sum(q[q.index.isin(tp.index)].R.mean() > q.R.mean() for _, q in te.groupby('era') if q.index.isin(tp.index).sum() >= 15)
        good = tp.R.mean() > ref.R.mean() and tp.XR.mean() > ref.XR.mean() and ne >= 4
        if nm in res: res[nm] += [tf] if good else []
        lab = {'A': 'A  BiLSTM bars', 'A2': 'A2 BiLSTM flips', 'PA': '   placebo bars', 'PA2': '   placebo flips', 'C': 'C  B + bar score', 'C2': 'C2 B + flip score', 'C3': 'C3 B + both'}[nm]
        print(f"     {lab:20s} {line(tp)}" + (f"  [B on same flips: {ref.R.mean():+.2f}R / XR {ref.XR.mean():+.2f}]" if nm in ('A', 'A2', 'PA', 'PA2') else '') + f" | eras beating all {ne}/5 -> {'ok' if good else '-'}")
    corr = G[G.half == 'test'][['XR', 'B', 'A', 'A2']].corr().loc['XR']; print(f"     test corr with XR: B {corr.B:+.3f}, A {corr.A:+.3f}, A2 {corr.A2:+.3f}")
for k, v in res.items(): print(f"  PASS {k}: {len(v)}/4 ({', '.join(v) or 'none'}) -> {'PASS' if len(v) >= 3 else 'FAIL'}")
