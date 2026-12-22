do common.do
usebal
xtpqvar lagselect y1 y2, maxlag(3)
D q_lag r(bic)
xtpqvar lagselect y1 y2, maxlag(3) estimator(fe)
D q_lagfe r(bic)
foreach e in mg cce fe twfe ife {
    xtpqvar estimate y1 y2, lags(2) quantiles(0.1 0.5 0.9) estimator(`e') exog(w) notable
    D q_`e' e(b) e(V) e(b_unit) e(alpha)
    foreach i in coexceed ols {
        xtpqvar irf, impulse(y1) theta(0.5 0.1) horizon(6) ident(`i') notable
        D q_`e'_`i' e(irf) e(irf_lo) e(irf_hi) e(irf_dlo) e(irf_unit)
    }
    xtpqvar test cd
    D q_`e'_cd r(table)
    xtpqvar test cd, scores
    D q_`e'_cds r(table)
    xtpqvar test equality
    D q_`e'_eq r(table)
    xtpqvar test granger
    D q_`e'_gr r(table)
    if inlist("`e'","mg","cce") {
        xtpqvar test homogeneity
        D q_`e'_hom r(table)
    }
    xtpqvar fevd, theta(0.5 0.1) horizon(6) notable
    D q_`e' e(fevd) e(fevd_unit)
}
display "DONE-OK"
