do common.do
import delimited g_unb.csv, clear asdouble
xtset id t
drop if id==50
xtvar y1 y2
D x9 e(b) e(V) e(J) e(df_J) e(N) e(Sigma)
xtvar y1 y2, onestep
D x10 e(b) e(V) e(J) e(df_J) e(N) e(Sigma)
import delimited g_unb.csv, clear asdouble
xtset id t
keep if id==50
gen a = y1
gen b = L.y1
gen byte one=1
_xtdpd_xtfod a b, nvarlist(fa fb) touse(one) touse2(one) ivar(id) tvar(t)
list id t a b fa fb
display "DONE-OK"
