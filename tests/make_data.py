"""Fixed simulated panels used for the Stata parity tests and as app sample data."""
import numpy as np, pandas as pd, sys, os
out = sys.argv[1] if len(sys.argv) > 1 else '.'
r = np.random.default_rng(20261222)
def panel(N, T, K, burn=50):
    f = r.normal(size=(T+burn, K)); rows = []
    A = np.array([[.5,.1,.05],[.2,.4,.1],[-.1,.15,.3]])[:K,:K]
    B = np.array([[1,0,0],[.4,.8,0],[.2,-.3,.7]])[:K,:K]
    for i in range(1, N+1):
        x = r.uniform(); l = .3+.5*x
        Ai = A + .1*(r.uniform(size=(K,K))-.5); mu = r.normal(size=K)
        e = l*f + np.sqrt(1-l*l)*r.normal(size=(T+burn,K)); w = r.normal(size=T+burn)
        z = .7*e[:,0]+r.normal(size=T+burn); z2 = .6*e[:,1]+r.normal(size=T+burn)
        y = np.zeros(K)
        for t in range(T+burn):
            y = Ai@y + B@e[t]*(1+.3*np.tanh(y[0])*np.array([0,1,0])[:K]) + .3*w[t]*np.array([1,0,.5])[:K]
            if t >= burn: rows.append([i, t-burn+1, *(y+mu), w[t], z[t], z2[t], x, r.normal()])
    return pd.DataFrame(rows, columns=['id','t']+[f'y{k+1}' for k in range(K)]+['w','z','z2','x','noise'])
d = panel(8, 60, 3); d.to_csv(os.path.join(out,'bal.csv'), index=False, float_format='%.10g')
u = d.copy(); u = u[~((u.id==2)&(u.t<=9)) & ~((u.id==5)&(u.t>51))]          # unequal T, no holes
u.to_csv(os.path.join(out,'unb.csv'), index=False, float_format='%.10g')
