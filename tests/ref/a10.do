do common.do
discard
usebal
xtpsvarcsd hbayes y1 y2, factors(1 0) ident(mixed) trend draws(20000) burn(3000) thin(4) step(6) seed(1) nodots notable
D hg e(b) e(V) e(lambda) e(irf) e(Sigma_units)
display "DONE-OK"
