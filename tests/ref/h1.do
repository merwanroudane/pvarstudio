do common.do
usebal
keep if t>30
forvalues s=1/4 {
  capture noisily xtpsvarcsd hbayes y1 y2, draws(12000) burn(3000) thin(4) step(2) seed(`s') nodots notable
  if (_rc==0) matrix list e(lambda)
  if (_rc==0) matrix list e(Sigma_units)
}
display "DONE-OK"
