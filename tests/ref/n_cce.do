do n_common.do
xtpqvar estimate y1 y2, lags(2) quantiles(0.1 0.5 0.9) estimator(cce) exog(w) notable
xtpqvar irf, impulse(y1) theta(0.5 0.1) horizon(6) notable
D n_cce e(irf) e(irf_lo) e(irf_dlo) e(irf_unit)
xtpqvar test cd, scores
D n_cce_cds r(table)
xtpqvar test homogeneity
D n_cce_hom r(table)
xtpqvar fevd, theta(0.5 0.1) horizon(6) notable
D n_cce e(fevd_unit)
display "DONE-OK"
