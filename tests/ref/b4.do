do common.do
usebal
xtpqvar estimate y1 y2, lags(1) quantiles(0.1 0.5) estimator(mdg) reps(5000) seed(1) notable
D mdg e(b) e(V)
xtpqvar irf, impulse(y1) theta(0.5 0.1) horizon(6) reps(5000) seed(2) notable
D mdg e(irf) e(irf_lo) e(irf_hi)
xtpqvar estimate y1 y2, lags(1) quantiles(0.1 0.5) estimator(fe) vce(boot) reps(400) seed(8) notable
D gpx e(b) e(V)
xtpqvar estimate y1 y2, lags(1) quantiles(0.1 0.5) estimator(twfe) biascorr(spj) seed(4) notable
D twspj e(b)
display "DONE-OK"
