do common.do
usebal
xtpqvar estimate y1 y2, lags(1) quantiles(0.1 0.5 0.9) method(sqvar) knots(1) sqgrid(15) notable
D sq e(b) e(V)
xtpqvar estimate y1 y2 if id==1, lags(1) quantiles(0.1 0.5 0.9) method(sqvar) knots(1) sqgrid(15) notable
D sq1 e(b) e(V)
xtpqvar irf, impulse(y1) theta(0.5 0.1) horizon(6) notable
D sq1 e(irf) e(irf_lo)
xtpqvar estimate y1 y2 if id==1, lags(1) quantiles(0.1 0.5) form(recursive) method(bayes) draws(22000) burn(2000) seed(6) notable
D by e(b) e(V)
xtpqvar irf, impulse(y1) theta(0.5 0.1) horizon(6) notable
D by e(irf) e(irf_lo) e(irf_hi)
xtpqvar estimate y1 y2 if id==1, lags(1) quantiles(0.1 0.5) method(bayes) loose ownlag(1) draws(22000) burn(2000) seed(6) notable
D byl e(b) e(V)
display "DONE-OK"
