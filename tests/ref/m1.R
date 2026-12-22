suppressMessages({library(mlVAR);library(lavaan)}); d<-read.csv("g_bal.csv"); set.seed(2)
# longer panel simulated from a multilevel VAR
N<-40;T<-45;K<-3; M<-matrix(rnorm(N*K),N)%*%chol(matrix(c(1,.4,.2,.4,1,-.3,.2,-.3,1),3)); D<-NULL; F0<-matrix(c(.3,.1,0,.15,.25,-.1,0,.1,.35),3,byrow=TRUE); L<-t(chol(matrix(c(1,.3,.1,.3,1,.2,.1,.2,1),3)))
for(i in 1:N){F<-F0+matrix(rnorm(9,sd=.12),3); y<-matrix(0,T+20,K); for(t in 2:(T+20)) y[t,]<-F%*%y[t-1,]+L%*%rnorm(K); D<-rbind(D,data.frame(id=i,t=1:T,sweep(y[21:(T+20),],2,M[i,],"+")))}
names(D)[3:5]<-c("a","b","c"); D[5,3]<-NA; D<-D[-c(100,300),]; write.csv(D,"m_ml.csv",row.names=FALSE,na="")
w<-function(n,x) {x<-as.matrix(x); write.table(matrix(format(as.numeric(x),digits=16,scientific=TRUE,trim=TRUE),nrow(x)),paste0("m_",n,".txt"),quote=FALSE,row.names=FALSE,col.names=FALSE)}
f<-function(n,...) {r<-suppressWarnings(mlVAR(D,vars=c("a","b","c"),idvar="id",beepvar="t",verbose=FALSE,...)); w(paste0(n,"_fit"),r$fit$aic); r<-r$results; L<-dim(r$Beta$mean)[3]
 g<-function(z) do.call(cbind,lapply(1:L,function(l) z[,,l])); w(paste0(n,"_B"),rbind(g(r$Beta$mean),g(r$Beta$SE),g(r$Beta$SD))); w(paste0(n,"_mu"),rbind(r$mu$mean,r$mu$SE,r$mu$SD)); w(paste0(n,"_Sb"),r$Omega_mu$cov$mean); w(paste0(n,"_Se"),r$Theta$cov$mean); if(!is.null(r$Beta$subject)) w(paste0(n,"_Bu"),g(r$Beta$subject[[7]])); if(!is.null(r$Theta$cov$subject)) w(paste0(n,"_Su"),r$Theta$cov$subject[[7]])}
f("cc",lags=1,temporal="correlated",contemporaneous="correlated"); f("oo",lags=1:2,temporal="orthogonal",contemporaneous="orthogonal"); f("ff",lags=1,temporal="fixed",contemporaneous="fixed",scale=FALSE); f("cu",lags=1,temporal="correlated",contemporaneous="unique",scaleWithin=TRUE); f("ar",lags=1,temporal="correlated",contemporaneous="fixed",AR=TRUE)
cat("DONE-OK\n")
