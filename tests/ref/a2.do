do common.do
usebal
xtpsvarcsd proxy y1 y2 y3, cholesky reps(0) step(6) notable
D px_ch e(b) e(V) e(irf) e(B) e(B_se) e(fevd) e(cd) e(roots)
foreach r in nq mr jl lt {
    xtpsvarcsd proxy y1 y2 y3, proxies(z z2) rotation(`r') reps(0) step(6) notable
    D px_`r' e(irf) e(B) e(B_se) e(strength)
}
xtpsvarcsd proxy y1 y2, proxies(z) nopool mle trend lags(2) reps(0) step(6) notable
D px_np e(b) e(irf) e(B) e(B_se)
xtpsvarcsd proxy y1 y2, proxies(z) reps(1000) step(6) seed(1) notable nodots
D px_bs e(irf)
xtpsvarcsd proxy y1 y2, cholesky reps(1000) bias(kilian) breps(1000) step(6) seed(2) notable nodots
D px_kil e(irf) e(b)
display "DONE-OK"
