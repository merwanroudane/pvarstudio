do common.do
usebal
keep if id<=3
xtpsvarcsd s4 y1 y2, draws(20000) burn(3000) thin(4) step(6) seed(1) nodots notable
D s4 e(p_di) e(p_csh) e(p_si) e(A) e(A_sd) e(Sigma) e(dic) e(pd) e(irf)
xtpsvarcsd s4 y1 y2, sampler(paper) draws(20000) burn(3000) thin(4) step(6) seed(1) nodots notable shockunit(2)
D s4p e(p_di) e(p_csh) e(p_si) e(A) e(Sigma) e(dic) e(irf)
display "DONE-OK"
