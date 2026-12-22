do common.do
useunb
capture noisily xtpsvarcsd csd y1 y2
D ucsd r(cd)
xtpsvarcsd pool y1 y2, step(6) notable
D upool e(b_fe) e(b_mg) e(b_iv) e(V_iv) e(irf) e(cd) e(swamy)
xtpsvarcsd svar y1 y2, step(6) notable
D usvar e(irf) e(fevd) e(lambda)
xtpsvarcsd causality y1 y2, method(none)
D ucaus r(table)
display "DONE-OK"
