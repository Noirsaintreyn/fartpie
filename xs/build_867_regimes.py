"""867: monthly macro regimes (only data published by the start of each month) + sector ETF monthly returns (IDEOLOGY 867)."""
import numpy as np, pandas as pd, yfinance as yf, warnings; warnings.filterwarnings('ignore')
D = '/home/claude/data867/'
def fred(s):
    x = pd.read_csv(D + f'fred_{s}.csv'); x.columns = ['date', s]; x['date'] = pd.to_datetime(x.date); x[s] = pd.to_numeric(x[s], errors='coerce'); return x.set_index('date')[s].dropna()
cpi, cfn = fred('CPIAUCSL'), fred('CFNAI'); dff, crv, baa = fred('DFF'), fred('T10Y2Y'), fred('BAA10Y')
months = pd.date_range('1998-01-01', '2026-12-01', freq='MS'); R = pd.DataFrame(index=months)
cfma = cfn.rolling(3).mean(); cyoy = cpi.pct_change(12) * 100
lagm = lambda s, k: s.reindex(months - pd.DateOffset(months=k)).values                       # value of month m-k
R['GROW_UP'] = lagm(cfma, 2) > lagm(cfma, 5); R['INFL_UP'] = lagm(cyoy, 2) > lagm(cyoy, 5)
R['QUAD'] = np.select([R.GROW_UP & ~R.INFL_UP, R.GROW_UP & R.INFL_UP, ~R.GROW_UP & R.INFL_UP], ['GOLDILOCKS', 'REFLATION', 'STAGFLATION'], 'SLOWDOWN')
me = lambda s: s.resample('ME').last()                                                         # month-end values; month m uses month m-1's end
f_me, c_me, b_me = me(dff), me(crv), me(baa)
prev = lambda s, k=1: s.reindex((months - pd.DateOffset(months=k)) + pd.offsets.MonthEnd(0)).values
d6 = prev(f_me) - prev(f_me, 7); R['FED'] = np.select([d6 > .25, d6 < -.25], ['HIKING', 'CUTTING'], 'HOLD')
R['CURVE'] = np.where(prev(c_me) < 0, 'INVERTED', 'NORMAL'); R['SLOPE'] = np.where(prev(c_me) - prev(c_me, 4) > 0, 'STEEPENING', 'FLATTENING')
R['CREDIT'] = np.where(prev(b_me) - prev(b_me, 4) > 0, 'WIDENING', 'TIGHTENING')
R.loc[np.isnan(lagm(cfma, 5)) | np.isnan(lagm(cyoy, 5)), 'QUAD'] = None
ETF = ['SPY', 'XLK', 'XLF', 'XLE', 'XLV', 'XLY', 'XLP', 'XLI', 'XLB', 'XLU', 'XLRE', 'XLC']
px = yf.download(ETF, start='1998-12-01', auto_adjust=True, progress=False)['Close']
mr = px.resample('ME').last().pct_change(); mr.index = mr.index.to_period('M').to_timestamp()
R = R.join(mr, how='left'); R.to_pickle(D + 'regimes_sectors.pkl')
print(R.QUAD.value_counts(), R.FED.value_counts(), R.CURVE.value_counts(), R.CREDIT.value_counts(), sep='\n')
print(R[['QUAD', 'FED', 'CURVE', 'SLOPE', 'CREDIT']].tail(14).to_string())
