"""Info-only context for the sub-$5 daily alert (Nov 30 2026, reports 561/562). NOT part of the grade, NOT a gate, NOT used to size.
Quarter-anchored VWAP at the PRIOR session (same information as the research tag): typical price (H+L+C)/3 x volume, cumulative from the first session of the calendar quarter,
sigma = volume-weighted std of typical price around VWAP, needs >= 10 sessions after the anchor. z = (prior close - VWAP) / sigma (a long flip, so + = trade side).
Research reading (descriptive leads, not admitted): flips 1-2 sigma above the quarterly VWAP did better on small caps (+6.2pp winsorized r, t+2.5 test); flips 1-2 sigma BELOW did worse in 2019-21 and 2022-23 (n small, not 2024-26)."""
import numpy as np, pandas as pd
def qvwap_z(q, day=None, minb=10):
    q = q[q.index < pd.Timestamp(day)] if day is not None else q.iloc[:-1]
    if len(q) < minb + 2: return None
    key = q.index.year * 10 + q.index.quarter; k = key[-1]; w = q[key == k]
    if len(w) <= minb: return None
    tp = ((w.high + w.low + w.close) / 3).values; v = w.volume.values.astype(float)
    if v.sum() <= 0: return None
    m = (tp * v).sum() / v.sum(); sd = np.sqrt(max((tp ** 2 * v).sum() / v.sum() - m ** 2, 0))
    if sd <= 0: return None
    return dict(z=float((w.close.values[-1] - m) / sd), vwap=float(m), sd=float(sd), n=int(len(w)))
def line(c):
    if not c: return ''
    z = c['z']; where = 'above' if z > 0 else 'below'
    return f"ℹ ctx (not graded): {abs(z):.1f}σ {where} quarterly VWAP {c['vwap']:.2f}"
