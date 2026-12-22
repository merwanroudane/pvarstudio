do common.do
usebal
keep if id<=3
xtpsvarcsd index y1 y2, bprior(.01 .001) draws(8000) burn(1500) thin(4) step(6) holdout(4) shockunit(1) chib seed(1) nodots notable
D ix e(theta) e(hyper) e(Omega) e(irf) e(forecast) e(turning) e(accuracy) e(ml_hm) e(ll_max) e(schwarz) e(ml_chib)
xtpsvarcsd index y1 y2, sigma2 rho(.9) predetermined(w) draws(8000) burn(1500) thin(4) step(6) shockunit(1) seed(1) nodots notable
D ix2 e(theta) e(hyper) e(Omega) e(accept) e(ll_max)
display "DONE-OK"
