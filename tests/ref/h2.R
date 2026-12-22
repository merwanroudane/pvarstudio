suppressMessages(library(bpvars)); set.seed(5); C<-function(n,...) .Call(getNamespace("bpvars")[[paste0("_bpvars_",n)]],...)
w<-function(n,x) {x<-as.matrix(x); write.table(matrix(format(as.numeric(x),digits=16,scientific=TRUE,trim=TRUE),nrow(x)),paste0("h_",n,".txt"),quote=FALSE,row.names=FALSE,col.names=FALSE)}; r<-function(n,...) array(scan(paste0("h_in_",n,".txt"),quiet=TRUE),c(...))
N<-4;K<-5;CC<-6;S<-r("S",N,N,CC);Ac<-r("Ac",K,N,CC);A<-r("A",K,N);V<-r("V",K,K);Sg<-r("Sg",N,N);Si<-array(apply(S,3,solve),c(N,N,CC)); pr<-specify_prior_bvarPANEL$new(CC,N,1)$get_prior(); s<-.7;m<-.8;ww<-1.3;nu<-9.5;ga<-c(0,0,1,1,1,0); st<-function(x) rbind(rowMeans(x),apply(x,1,sd)); R<-10000
Ag<-array(c(A,A*.5+.1),c(K,N,2)); Sgg<-array(c(Sg,Sg*1.4),c(N,N,2)); Vi<-solve(V)
w("g_m",st(rbind(replicate(R,C("sample_m_gg",Ag,Vi,s,pr))))); w("g_s",st(rbind(replicate(R,C("sample_s_gg",Ag,Sgg,Vi,m,pr))))); w("g_Sig",st(replicate(R,c(C("sample_Sigma_g",Si,ga,s,nu,pr,2L))))); w("g_A",st(replicate(R,c(C("sample_A_g",Ac,Si,V,ga,s,m,pr,2L))))); w("g_V",st(replicate(R,c(C("sample_V_gg",Ac,Si,Ag,ga,s,m,ww,pr)))))
g<-c(7,8,10,20,50); w("g_nu",sapply(g,function(v) C("log_kernel_nu_gg",v,S,Si,Sgg,72,ga,6L,4L,5L)))
jp<-pr; jp$W<-diag(c(1,1,1,1,10)); jp$S_inv<-matrix(0,N,N); jp$M<-matrix(0,K,N); jp$eta<-0; jp$nu_s<-.001; jp$s_s<-.001; f<-function() {z<-C("sample_AV_jaro",Ac,Si,A+0,s+0,jp); unlist(lapply(z,c))}; z<-replicate(R,f()); print(dim(z)); w("g_j",st(z))
cat("DONE-OK\n")
