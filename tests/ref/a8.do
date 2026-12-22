do common.do
usebal
xtpsvarcsd proxy y1 y2 y3, cholesky reps(0) step(6) notable
D pb_ch e(b)
xtpsvarcsd proxy y1 y2, proxies(z) nopool mle trend lags(2) reps(0) step(6) notable
D pb_np e(b)
display "DONE-OK"
