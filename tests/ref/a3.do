do common.do
usebal
keep if t>30
xtpsvarcsd hbayes y1 y2, draws(20000) burn(3000) thin(4) step(6) hdecomp seed(1) nodots notable
D hb e(b) e(V) e(lambda) e(irf) e(b_units) e(sd_units) e(factors) e(loadings) e(hdshare) e(cd) e(roots)
xtpsvarcsd hbayes y1 y2, factors(0) ident(long) draws(20000) burn(3000) thin(4) step(6) seed(1) nodots notable
D hb0 e(b) e(V) e(lambda) e(irf)
xtpsvarcsd hbayes y1 y2, factors(1 0) ident(mixed) trend draws(20000) burn(3000) thin(4) step(6) seed(1) nodots notable
D hbm e(b) e(V) e(lambda) e(irf)
display "DONE-OK"
