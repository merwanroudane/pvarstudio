suppressMessages(library(panelvar)); d<-read.csv("g_bal.csv"); w<-function(n,x) write.table(format(as.matrix(x),digits=16,scientific=FALSE,trim=TRUE),paste0(n,".txt"),quote=FALSE,row.names=FALSE,col.names=FALSE)
g<-function(n,...){a<-list(...);if(is.null(a$transformation))a$transformation<-"fod"; m<-suppressWarnings(do.call(pvargmm,c(list(dependent_vars=c("y1","y2"),data=d,panel_identifier=c("id","t"),progressbar=FALSE),a)))
 s<-m$steps; b<-switch(s,onestep=m$first_step,twostep=m$second_step,mstep=m$m_step); e<-switch(s,onestep=m$standard_error_first_step,twostep=m$standard_error_second_step,mstep=m$standard_error_m_step)
 w(paste0(n,"_b"),b); if(!is.null(e)) w(paste0(n,"_se"),e); w(paste0(n,"_S"),vcov(m)); h<-suppressWarnings(hansen_j_test(m)); w(paste0(n,"_J"),t(c(h$statistic,h$parameter,h$p.value))); if(s!="mstep") {z<-suppressWarnings(Andrews_Lu_MMSC(m)); w(paste0(n,"_soc"),t(unlist(z)))}; m}
m<-g("r1",lags=1,steps="twostep",transformation="fd"); 
w("r1_oirf",do.call(rbind,oirf(m,7))); w("r1_girf",do.call(rbind,girf(m,7,7))); w("r1_fevd",do.call(rbind,fevd_orthogonal(m,7))); w("r1_fe",do.call(rbind,lapply(fixedeffects(m),t))); w("r1_st",as.matrix(stability(m)$Modulus))
invisible(g("r2",lags=1,steps="onestep")); invisible(g("r3",lags=1,steps="twostep",system_instruments=TRUE,collapse=TRUE)); 
invisible(g("r4",lags=2,steps="twostep",system_instruments=TRUE,collapse=TRUE,predet_vars="v",exog_vars="x",transformation="fd")); invisible(g("r5",lags=1,steps="twostep",predet_vars="v",exog_vars="x",max_instr_dependent_vars=4,max_instr_predet_vars=3))
invisible(g("r6",lags=1,steps="onestep",system_instruments=TRUE,transformation="fd")); invisible(g("r7",lags=1,steps="onestep",system_instruments=TRUE,predet_vars="v")); 
r<-try(g("r8",lags=1,steps="mstep",collapse=TRUE)); r<-try(g("r9",lags=1,steps="twostep",pca_instruments=TRUE,pca_eigenvalue=1))
f<-pvarfeols(c("y1","y2"),2,"x",data=d,panel_identifier=c("id","t")); w("f1_b",f$OLS$coef); w("f1_se",f$OLS$se); w("f1_S",vcov(f)); w("f1_oirf",do.call(rbind,oirf(f,7)))
for(k in 1:2){h<-if(k==1) pvarhk(c("y1","y2"),data=d,panel_identifier=c("id","t")) else pvarhk(c("y1","y2"),"x",data=d,panel_identifier=c("id","t")); w(paste0("h",k,"_b"),h$HK$coef); w(paste0("h",k,"_se"),h$HK$se); w(paste0("h",k,"_ols"),h$OLS$coef)}
cat("DONE-OK\n")
