do common.do
capture program drop P
program define P
    gettoken n 0 : 0
    pvar `0'
    D `n' e(b) e(V) e(J) e(J_df) e(N) e(Sigma) e(n)
end
import delimited g_bal.csv, clear asdouble
xtset id t
P p1 y1 y2
P p2 y1 y2, lags(2) instlags(1/4) overid
pvargranger
return list
D p2g r(pgstats)
pvarstable
D p2st r(Modulus)
pvarirf, oirf step(6) mc(0) nodraw save(g_pirf, replace)
pvarfevd, step(6) save(g_pfevd, replace)
preserve
use g_pirf, clear
describe
mkmat _all, matrix(M) nomissing
D p2irf M
use g_pfevd, clear
describe
mkmat _all, matrix(M) nomissing
D p2fevd M
restore
P p3 y1 y2, fd
P p4 y1 y2, td exog(x) vce(robust) instlags(1/2)
P p5 y1 y2, instlags(1/4) gmmstyle
P p6 y1 y2, instlags(1/3) vce(cluster id)
pvarsoc y1 y2, maxlag(3) pvaropts(instlags(1/4))
D psoc r(stats)
import delimited g_unb.csv, clear asdouble
xtset id t
P p7 y1 y2, instlags(1/3)
P p8 y1 y2, td fd exog(x)
display "DONE-OK"
