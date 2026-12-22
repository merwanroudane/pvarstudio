do common.do
usebal
xtpqvar estimate y1 y2, lags(1) quantiles(0.1 0.5 0.9) form(recursive) notable
D r_mg e(b) e(V)
foreach i in cm cmlr recursive {
    xtpqvar irf, impulse(y2) theta(0.5 0.1) horizon(6) ident(`i') shocksize(unit) notable
    D r_mg_`i' e(irf) e(irf_lo) e(irf_unit)
}
xtpqvar irf, impulse(y1) theta(0.5 0.1) horizon(5) lp notable shocksize(2)
D r_lp e(irf) e(irf_lo) e(irf_unit)
xtpqvar irf, impulse(y1) theta(0.5 0.1) horizon(5) density(kernel) notable
D r_kd e(irf)
xtpqvar heterog x, response(y2) horizon(3)
D r_het r(b) r(V) r(r2)
matrix S = J(3,1,.9), J(3,1,.1)
xtpqvar forecast, unit(5) horizon(6) scenario(S) density reps(4000) seed(3) notable
D r_fc e(fc) e(fc_lo) e(fc_hi) e(fc_unit) e(fc_pct)
xtpqvar estimate y1 y2, lags(2) quantiles(0.1 0.5 0.9) estimator(fe) biascorr(spj) notable
D r_spj e(b) e(V)
xtpqvar irf, impulse(y1) theta(0.5 0.1) horizon(6) notable
D r_spj e(irf) e(irf_lo)
xtpqvar forecast, unit(5) horizon(6) theta(.1 .9) origin(50) notable
D r_spjfc e(fc) e(fc_lo) e(fc_unit)
xtpqvar estimate y1 y2, lags(1) quantiles(0.1 0.5) estimator(ife) factors(1) biascorr(spj) notable
D r_ifespj e(b) e(V)
xtpqvar estimate y1 y2, lags(1) quantiles(0.1 0.5 0.9) estimator(fe) vce(cs) notable
D r_cs e(b) e(V)
xtpqvar irf, impulse(y1) theta(0.5 0.1) horizon(6) ident(cm) notable
D r_cs_cm e(irf) e(irf_lo)
xtpqvar estimate y1 y2 if id==1, lags(1) quantiles(0.1 0.5 0.9) form(recursive) notable
D r_one e(b) e(V)
foreach i in coexceed cm cmlr ols recursive {
    xtpqvar irf, impulse(y1) theta(0.5 0.1) horizon(6) ident(`i') notable
    D r_one_`i' e(irf) e(irf_lo)
}
useunb
xtpqvar estimate y1 y2, lags(1) quantiles(0.1 0.5 0.9) estimator(twfe) notable
D r_utw e(b) e(V)
xtpqvar estimate y1 y2, lags(1) quantiles(0.1 0.5 0.9) estimator(cce) notable
D r_ucce e(b) e(V)
xtpqvar test cd
D r_ucce r(table)
display "DONE-OK"
