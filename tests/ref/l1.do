do common.do
set more off
import delimited g_unb.csv, clear asdouble
xtset id t
gen g = mod(id,7)
local rhs x L.y1 L.x w
foreach m in fe spj {
 foreach f in fe tfe {
  local j 0
  foreach v in "unadjusted" "robust" "cluster id" "cluster id t" "dkraay" "dkraay lag(3), nodfadj" "cluster g, ase" "cluster t" {
   local ++j
   qui xtlp y1 `rhs', method(`m') `f' vce(`v')
   mat r = e(N), e(N_g), e(df_r)
   D l_`m'_`f'_`j' e(b) e(V) r
  }
 }
}
foreach y in level diff cmltdiff cmltsum {
 qui xtlp y1 x w L.y1, method(spj) hor(0 4) ytransf(`y') vce(cluster id) shock(2)
 D l_tr_`y' e(b0) e(V0) e(b3) e(V3) e(b4) e(V4)
}
* other estimators
qui xtreg y1 x l.y1 l.x w, re vce(cluster id)
mat r = e(N), e(sigma_u), e(sigma_e)
D l_re e(b) e(V) r
qui xtreg y1 x l.y1 l.x w, re
D l_re0 e(b) e(V)
qui xtreg y1 x l.y1 l.x w, be
D l_be e(b) e(V)
qui xtivreg y1 l.y1 w (x = v l.v), fe
D l_iv0 e(b) e(V)
qui xtivreg y1 l.y1 w (x = v l.v), fe vce(cluster id)
D l_iv1 e(b) e(V)
qui reg y1 x l.y1 l.x w, vce(cluster id)
D l_pool e(b) e(V)
qui xtabond y1 x w, lags(1) vce(robust) twostep noconstant
D l_ab2 e(b) e(V)
qui xtabond y1 x w, lags(1) vce(robust) noconstant
D l_ab1 e(b) e(V)


exit
