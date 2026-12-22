do n_common.do
xtpqvar estimate y1 y2, lags(2) quantiles(0.1 0.5 0.9) estimator(twfe) exog(w) notable
D n_tw e(b) e(V)
xtpqvar test cd, scores
D n_tw_cds r(table)
xtpqvar test equality
D n_tw_eq r(table)
xtpqvar test granger
D n_tw_gr r(table)
display "DONE-OK"
