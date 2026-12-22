do common.do
capture program drop X
program define X
    gettoken n 0 : 0
    xtvar `0'
    D `n' e(b) e(V) e(J) e(df_J) e(rank_weight) e(N) e(Sigma) e(N_g)
end
import delimited g_bal.csv, clear asdouble
xtset id t
X x1 y1 y2
irf create a, step(6) set(g_irf, replace)
preserve
use g_irf.irf, clear
sort impulse response step
mkmat step irf stdirf oirf stdoirf cirf stdcirf coirf stdcoirf, matrix(M)
D x1irf M
keep if step>0 | 1
list impulse response step in 1/3
restore
varstable
D x1st r(Modulus)
vargranger
D x1g r(gstats)
X x2 y1 y2, fd lags(2) maxldep(2)
varwle
return list
vargranger
D x2g r(gstats)
matrix dir
X x3 y1 y2, collapse exogenous(x) endogenous(w) predetermined(v)
X x4 y1 y2, fd onestep
X x5 y1 y2, winitial(identity) collapse
X x7 y1 y2, vce(robust) maxldep(3) lags(2) collapse
xtvarsoc, maxlag(3)
return list
D x7soc r(results)
import delimited g_unb.csv, clear asdouble
xtset id t
X x6 y1 y2
X x8 y1 y2, fd collapse exogenous(x)
display "DONE-OK"
