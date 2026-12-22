do common.do
discard
usebal
xtpsvarcsd hbayes y1 y2, draws(20000) burn(3000) thin(4) step(6) hdecomp seed(1) nodots notable
D hf e(b) e(V) e(lambda) e(irf) e(b_units) e(sd_units) e(factors) e(loadings) e(hdshare) e(cd) e(roots) e(Sigma_units)
display "DONE-OK"
