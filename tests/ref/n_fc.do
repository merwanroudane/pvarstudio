do n_common.do
xtpqvar estimate y1 y2, lags(1) quantiles(0.1 0.5 0.9) form(recursive) notable
matrix S = J(3,1,.9), J(3,1,.1)
xtpqvar forecast, unit(5) horizon(6) scenario(S) density reps(40000) seed(3) notable nobands
D n_fc e(fc_pct)
display "DONE-OK"
