do common.do
usebal
keep if id<=3
xtpsvarcsd tvp y1 y2, method(eb) draws(4000) thin(1) step(6) holdout(4) shockunit(1) seed(1) nodots notable
D eb e(theta) e(b_average) e(b_units) e(sd_units) e(Sigma_units) e(H) e(lpd) e(irf) e(forecast) e(accuracy) e(turning)
xtpsvarcsd tvp y1 y2, method(eb) optimize maxiter(1500) draws(100) thin(1) step(2) shockunit(1) seed(1) nodots notable
D ebo e(lpd) e(hyper)
xtpsvarcsd tvp y1 y2, draws(3000) burn(700) thin(1) step(6) holdout(4) shockunit(1) seed(1) nodots notable
D tg e(theta) e(b_average) e(b_units) e(sd_units) e(Sigma_units) e(H) e(irf) e(forecast)
display "DONE-OK"
