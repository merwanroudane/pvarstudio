do common.do
import delimited g_bal.csv, clear asdouble
xtset id t
pvar y1 y2, td instlags(1/2) lags(2)
D p9 e(b) e(V) e(J) e(J_df) e(Sigma)
display "DONE-OK"
