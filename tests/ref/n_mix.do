do n_common.do
xtpqvar estimate y1 y2, lags(2) quantiles(0.1 0.5 0.9) estimator(ife) exog(w) factors(0) notable
xtpqvar test cd, scores
D n_ife_cds r(table)
xtpqvar estimate y1 y2, lags(2) quantiles(0.1 0.5 0.9) estimator(fe) biascorr(spj) notable
D n_spj e(b) e(V)
xtpqvar forecast, unit(5) horizon(6) theta(.1 .9) origin(50) notable
D n_spjfc e(fc) e(fc_lo) e(fc_unit)
xtpqvar estimate y1 y2 if id==1, lags(1) quantiles(0.1 0.5 0.9) form(recursive) notable
D n_one e(b) e(V)
foreach i in cm cmlr {
    xtpqvar irf, impulse(y1) theta(0.5 0.1) horizon(6) ident(`i') notable
    D n_one_`i' e(irf) e(irf_lo)
}
useunb
xtpqvar estimate y1 y2, lags(1) quantiles(0.1 0.5 0.9) estimator(twfe) notable
D n_utw e(b) e(V)
display "DONE-OK"
