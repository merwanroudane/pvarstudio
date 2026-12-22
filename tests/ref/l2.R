suppressMessages({library(plm);library(lpirfs);library(dplyr)}); d<-read.csv("g_bal.csv"); d<-d[order(d$id,d$t),]
w<-function(n,x) {x<-as.matrix(x); write.table(matrix(format(as.numeric(x),digits=16,scientific=TRUE,trim=TRUE),nrow(x)),paste0("l_",n,".txt"),quote=FALSE,row.names=FALSE,col.names=FALSE)}
f<-function(n,...) {r<-lp_lin_panel(data_set=d,endog_data="y1",shock="x",hor=5,confint=1,...); w(n,rbind(r$irf_panel_mean,r$irf_panel_up-r$irf_panel_mean))}
print(names(d))
f("r_a",cumul_mult=TRUE,diff_shock=FALSE,l_exog_data=c("w"),lags_exog_data=2,panel_model="within")
f("r_b",cumul_mult=FALSE,diff_shock=TRUE,c_exog_data="w",panel_model="within",panel_effect="twoways",robust_cov="vcovHC",robust_method="arellano",robust_type="HC0",robust_cluster="group")
f("r_c",cumul_mult=TRUE,diff_shock=FALSE,c_exog_data="w",panel_model="random")
f("r_d",cumul_mult=TRUE,diff_shock=FALSE,c_exog_data="w",panel_model="fd")
f("r_e",cumul_mult=TRUE,diff_shock=FALSE,c_exog_data="w",panel_model="pooling",robust_cov="Vcxt")
f("r_f",cumul_mult=TRUE,diff_shock=FALSE,c_exog_data="w",panel_model="within",robust_cov="vcovSCC",robust_type="HC0",robust_maxlag=2)
f("r_g",cumul_mult=TRUE,diff_shock=FALSE,c_exog_data="w",iv_reg=TRUE,instrum="v")
g<-function(n,...) {r<-lp_nl_panel(data_set=d,endog_data="y1",shock="x",hor=5,confint=1,cumul_mult=TRUE,diff_shock=FALSE,c_exog_data="w",panel_model="within",switching="y2",...); w(n,rbind(r$irf_s1_mean,r$irf_s1_up-r$irf_s1_mean,r$irf_s2_mean,r$irf_s2_up-r$irf_s2_mean))}
g("r_n1",use_logistic=TRUE,use_hp=FALSE,lag_switching=TRUE,gamma=2); g("r_n2",use_logistic=TRUE,use_hp=TRUE,lambda=100,lag_switching=TRUE,gamma=3,robust_cov="vcovHC",robust_method="arellano",robust_type="HC0",robust_cluster="group")
cat("DONE-OK\n")
