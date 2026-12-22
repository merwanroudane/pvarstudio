suppressMessages(library(bpvars)); arg<-commandArgs(TRUE)[1]; set.seed(1); C<-function(n,...) .Call(getNamespace("bpvars")[[paste0("_bpvars_",n)]],...)
w<-function(n,x) {x<-as.matrix(x); write.table(matrix(format(as.numeric(x),digits=16,scientific=TRUE,trim=TRUE),nrow(x)),paste0("h_",n,".txt"),quote=FALSE,row.names=FALSE,col.names=FALSE)}
Y<-ilo_dynamic_panel[1:10]; for(i in 1:10) colnames(Y[[i]])<-colnames(ilo_dynamic_panel[[1]]); w("Y",do.call(rbind,Y)); print(sapply(Y,dim)[,1]); print(colnames(Y[[1]])); print(head(Y[[1]],3))
if(arg=="cond") {
N<-4;K<-5;CC<-6; pr<-specify_prior_bvarPANEL$new(CC,N,1)$get_prior(); Ac<-array(rnorm(K*N*CC,sd=.3),c(K,N,CC)); S<-rWishart(CC,8,diag(N))/8; Si<-array(apply(S,3,solve),c(N,N,CC)); A<-matrix(rnorm(K*N,sd=.2),K,N); V<-rWishart(1,9,diag(K))[,,1]/9; Sg<-rWishart(1,9,diag(N))[,,1]/9; s<-.7;m<-.8;ww<-1.3;nu<-9.5
for(n in c("Ac","S","A","V","Sg")) w(paste0("in_",n),matrix(get(n),ncol=1)); R<-10000; st<-function(x) rbind(rowMeans(x),apply(x,1,sd))
w("m",st(rbind(replicate(R,C("sample_m",A,V,s,ww,pr))))); w("w",st(rbind(replicate(R,C("sample_w",V,pr))))); w("s",st(rbind(replicate(R,C("sample_s",A,V,Sg,m,pr))))); w("Sig",st(replicate(R,c(C("sample_Sigma",Si,s,nu,pr))))); w("AV",st(replicate(R,unlist(lapply(C("sample_AV",Ac,Si,s,m,ww,pr),c)))))
y<-Y[[1]][-1,]; x<-cbind(Y[[1]][-nrow(Y[[1]]),],1); w("AS",st(replicate(R,unlist(lapply(C("sample_A_c_Sigma_c",y,x,A,V,Sg,nu),c)))))
g<-c(7,8,10,20,50); w("nu",sapply(g,function(v) C("log_kernel_nu",v,S,Si,Sg,72,6L,4L,5L)))
w("m10",st(rbind(replicate(R,C("sample_m",A,V,s,10,pr)))))
cat("DONE-OK\n"); q("no")}
run<-function(n,sp,S=1500,p=1){e<-suppressMessages(estimate(estimate(sp,500,show_progress=FALSE),S,show_progress=FALSE)); q<-e$posterior; w(paste0(n,"_A"),cbind(c(apply(q$A_c,1:3,mean)),c(apply(q$A_c,1:3,sd)))); w(paste0(n,"_S"),cbind(c(apply(q$Sigma_c,1:3,mean)),c(apply(q$Sigma_c,1:3,sd)))); h<-rbind(q$nu,q$m,q$w,q$s); w(paste0(n,"_h"),cbind(rowMeans(h),apply(h,1,sd))); cat(n,format(Sys.time()),"\n"); invisible(e)}
qq<-function(e) suppressMessages(e)
if(arg=="panel") {
e<-run("panel",qq(specify_bvarPANEL$new(Y))); f<-forecast(e,3); w("panel_f",sapply(f,function(i) c(apply(i$forecasts,1:2,mean),apply(i$forecasts,1:2,sd))))
cf<-lapply(Y,function(i) {a<-matrix(NA,3,4); a[,1]<-tail(i[,1],1)+.02; a}); f<-forecast(e,3,conditional_forecast=cf); w("panel_c",sapply(f,function(i) c(apply(i$forecasts,1:2,mean),apply(i$forecasts,1:2,sd))))
}
if(arg=="rate") {sp<-qq(specify_bvarPANEL$new(Y,type=c("real","rate","rate","rate"))); f<-forecast(run("rate",sp),3); w("rate_f",sapply(f,function(i) c(apply(i$forecasts,1:2,mean),apply(i$forecasts,1:2,sd))))
}
if(arg=="jaro") {sp<-qq(specify_bvarPANEL$new(Y)); qq(sp$set_to_Jarocinski()); run("jaro",sp)}
if(arg=="group") run("group",qq(specify_bvarGroupPANEL$new(Y,group_allocation=c(1,1,1,2,2,2,2,3,3,3))))
if(arg=="gprior") run("gprior",qq(specify_bvarGroupPriorPANEL$new(Y,group_allocation=c(1,1,1,1,1,2,2,2,2,2)))); 
if(arg=="miss") {Ym<-Y; Ym[[2]][5:6,2]<-NA; Ym[[3]][20,]<-NA; run("miss",qq(specify_bvarPANEL$new(Ym,p=2,exogenous=ilo_exogenous_variables[1:10])))}
cat("DONE-OK\n")
