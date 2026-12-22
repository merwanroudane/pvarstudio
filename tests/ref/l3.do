do common.do
import delimited g_unb.csv, clear asdouble
xtset id t
qui reghdfe y1 x l.y1 l.x w, absorb(id t) vce(dkraay)
D l_dk e(b) e(V)
foreach v of varlist y1 x v {
 qui reg `v' if 0==1 | 1
}

gen ly=l.y1
gen lv=l.v
gen ok = !missing(y1,ly,w,x,v,lv)
bys id: egen n=total(ok)
keep if ok & n>1
foreach v of varlist y1 ly w x v lv {
 bys id: egen m=mean(`v')
 replace `v'=`v'-m
 drop m
}
xtset id t
qui ivreg2 y1 ly w (x = v lv), cluster(id) nocons partial()
mat r = e(j), e(jdf), e(jp), e(widstat), e(idstat)
D l_ivj r e(b) e(V) e(first)
qui ivreg2 y1 ly w (x = v lv), nocons
mat r = e(j), e(sargan), e(widstat)
D l_ivs r

exit
