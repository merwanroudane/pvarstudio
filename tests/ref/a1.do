do common.do
usebal
xtpsvarcsd csd y1 y2 y3, lags(2)
D csd r(cd) r(ic) r(khat)
xtpsvarcsd lagsel y1 y2, maxlag(4)
D lagsel r(units) r(counts)
xtpsvarcsd factors y1 y2 y3, kmax(5)
D factors r(ic) r(khat) r(evshare)
foreach m in ols fm ufm aug {
    xtpsvarcsd fmvar y1 y2, method(`m') lags(2) step(6) notable
    D fm_`m' e(b) e(V) e(irf) e(cd) e(roots) e(b_units) e(se_units) e(ic) e(evshare)
}
xtpsvarcsd fmvar y1 y2 y3, method(aug) factors(2) kernel(qs) trend step(6) notable
D fm_qs e(b) e(V) e(irf) e(cd)
xtpsvarcsd fmvar y1 y2, method(fm) kernel(bartlett) noconstant bwidth(3.5) step(6) notable
D fm_bt e(b) e(V) e(irf) e(cd)
foreach p in 1 2 {
    xtpsvarcsd pool y1 y2, lags(`p') step(6) notable cumulate(y1)
    D pool`p' e(b_fe) e(b_mg) e(b_iv) e(V_fe) e(V_mg) e(V_iv) e(irf) e(cd) e(hausman) e(hausman_df) e(swamy) e(delta) e(rootmg) e(roots)
}
xtpsvarcsd pool y1 y2, robust step(6) notable
D poolr e(V_fe)
foreach s in long short {
    xtpsvarcsd svar y1 y2, ident(`s') step(6) covariates(x) notable
    D svar_`s' e(irf) e(irf_common) e(irf_idio) e(irf_bar) e(fevd) e(lambda) e(lambda_summary) e(commonshocks) e(irf_fitted)
}
xtpsvarcsd svar y1 y2 y3, lags(2) levels step(6) notable
D svar3 e(irf) e(fevd) e(lambda)
foreach m in none panic panicca {
    xtpsvarcsd causality y1 y2 y3, method(`m') units
    D caus_`m' r(table) r(units) r(cd)
}
xtpsvarcsd causality y1 y2, method(panic) trend lags(2) mle factors(1)
D caus_tr r(table)
display "DONE-OK"
