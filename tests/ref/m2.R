suppressMessages(library(lavaan)); set.seed(5)
w<-function(n,x) {x<-as.matrix(x); write.table(matrix(format(as.numeric(x),digits=16,scientific=TRUE,trim=TRUE),nrow(x)),paste0("m_",n,".txt"),quote=FALSE,row.names=FALSE,col.names=FALSE)}
N<-250; F<-matrix(c(.4,.15,-.1,.3),2,byrow=TRUE); L<-t(chol(matrix(c(1,.3,.3,1),2))); B<-matrix(rnorm(2*N),N)%*%chol(matrix(c(.8,.3,.3,.6),2)); D<-NULL
for(i in 1:N){y<-matrix(0,25,2); for(t in 2:25) y[t,]<-F%*%y[t-1,]+L%*%rnorm(2); D<-rbind(D,data.frame(id=i,t=1:5,p=y[21:25,1]+B[i,1]+1,q=y[21:25,2]+B[i,2]-.5))}
write.csv(D,"m_ri.csv",row.names=FALSE); W<-reshape(D,idvar="id",timevar="t",direction="wide"); names(W)<-sub("\\.","",names(W))
m<-paste0("rp =~ ",paste0("1*p",1:5,collapse=" + "),"\nrq =~ ",paste0("1*q",1:5,collapse=" + "),"\n",paste0("wp",1:5," =~ 1*p",1:5,"\nwq",1:5," =~ 1*q",1:5,collapse="\n"),"\n",paste0("p",1:5," ~~ 0*p",1:5,"\nq",1:5," ~~ 0*q",1:5,collapse="\n"),"\n",
 paste0("wp",2:5," ~ f11*wp",1:4," + f12*wq",1:4,"\nwq",2:5," ~ f21*wp",1:4," + f22*wq",1:4,collapse="\n"),"\n",paste0("wp",2:5," ~~ s11*wp",2:5,"\nwq",2:5," ~~ s22*wq",2:5,"\nwp",2:5," ~~ s12*wq",2:5,collapse="\n"),"\nwp1 ~~ wp1 + wq1\nwq1 ~~ wq1\nrp ~~ rp + rq\nrq ~~ rq\nrp ~~ 0*wp1 + 0*wq1\nrq ~~ 0*wp1 + 0*wq1\n",paste0("p",1:5," ~ mp*1\nq",1:5," ~ mq*1",collapse="\n"))
r<-lavaan(m,data=W,estimator="ML",control=list(rel.tol=1e-10)); print(r); e<-parameterEstimates(r); g<-function(o,a,b) e[e$op==o&e$lhs==a&e$rhs==b,][1,c("est","se")]
w("ri",rbind(g("~","wp2","wp1"),g("~","wp2","wq1"),g("~","wq2","wp1"),g("~","wq2","wq1"),g("~~","wp2","wp2"),g("~~","wp2","wq2"),g("~~","wq2","wq2"),g("~~","rp","rp"),g("~~","rp","rq"),g("~~","rq","rq"),g("~~","wp1","wp1"),g("~~","wp1","wq1"),g("~~","wq1","wq1"),e[e$op=="~1"&e$lhs=="p1",][1,c("est","se")],e[e$op=="~1"&e$lhs=="q1",][1,c("est","se")],c(as.numeric(logLik(r)),0)))
cat("DONE-OK\n")
