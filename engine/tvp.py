"""Index model of Canova and Ciccarelli (2009) and time-varying panel VAR of
Canova and Ciccarelli (2004).

Python version of the Stata package xtpsvarcsd by Dr Merwan Roudane.
"""
import math
import numpy as np
from scipy.optimize import minimize
from . import nbx as nb
from .nbx import jit, ca
from .bayes import arvar, check_draws
from .core import ModelError, reg, ols, blk, irfkey, irfrow, chol, syminv


# ================================================================ index model
def design(N, G, q, comp, grp, all_):
    """In: d x M x (M+q) indicators; state r enters equation m with sum In[r,m]*s_t."""
    M = N * G
    In, bk, f = [], [], -1

    def add(e):
        A = np.zeros((M, M + q))
        A[:, :M] = np.outer(np.ones(M) if all_ else e, e)
        In.append(A)
        bk.append(f)
    if comp[0]:
        f += 1
        for g in np.unique(grp):
            add(np.repeat(grp == g, G).astype(float))
    if comp[1]:
        f += 1
        for i in range(N):
            add(np.repeat(np.arange(N) == i, G).astype(float))
    if comp[2]:
        f += 1
        for g in range(G):
            add(np.tile(np.arange(G) == g, N).astype(float))
    if q:
        f += 1
        for j in range(q):
            for g in range(G):
                A = np.zeros((M, M + q))
                A[:, M + j] = np.tile(np.arange(G) == g, N)
                In.append(A)
                bk.append(f)
    return np.array(In), np.array(bk, np.int64)


@jit
def _logdiag(L):
    return np.log(np.diag(L)).sum()


@jit
def _kf(y, X, Oi, ldO, sg, rho, tb, bv, a0, R0):
    T, M = y.shape
    d = len(a0)
    af, Pf = np.empty((T, d)), np.empty((T, d, d))
    a, P = a0.copy(), R0.copy()
    ll = -.5 * T * (M * np.log(2 * np.pi) + ldO)
    for t in range(T):
        ap = (1 - rho) * tb + rho * a
        Pp = rho ** 2 * P
        for i in range(d):
            Pp[i, i] += bv[i]
        XO = ca(X[t].T) @ Oi / sg[t]
        v = y[t] - X[t] @ ap
        w = XO @ v
        P = nb.sinv(nb.sinv(Pp) + XO @ X[t])
        ll -= .5 * (M * np.log(sg[t]) + 2 * _logdiag(nb.chol(Pp)) - 2 * _logdiag(nb.chol(P))
                    + (v * (Oi @ v)).sum() / sg[t] - (w * (P @ w)).sum())
        a = ap + P @ w
        af[t], Pf[t] = a, P
    return ll, af, Pf


@jit
def _ck(af, Pf, rho, tb, bv, a0, R0):
    T, d = af.shape
    th = np.empty((T + 1, d))
    th[T] = af[T - 1] + nb.chol(Pf[T - 1]) @ np.random.standard_normal(d)
    for t in range(T - 1, -1, -1):
        P = Pf[t - 1].copy() if t else R0.copy()
        a = af[t - 1].copy() if t else a0.copy()
        Pp = rho ** 2 * P
        for i in range(d):
            Pp[i, i] += bv[i]
        J = rho * P @ nb.sinv(Pp)
        th[t] = a + J @ (th[t + 1] - (1 - rho) * tb - rho * a) + nb.chol(P - rho * J @ P) @ np.random.standard_normal(d)
    return th


@jit
def _coef(th, In):
    A = np.zeros((In.shape[1], In.shape[2]))
    for r in range(len(th)):
        A += th[r] * In[r]
    return A


@jit
def _condraw(Om, mn, fix):
    M = len(mn)
    n = 0
    for x in fix:
        n += not np.isnan(x)
    if n == 0:
        return mn + nb.chol(Om) @ np.random.standard_normal(M)
    y = fix.copy()
    if n == M:
        return y
    a, b = np.empty(n, np.int64), np.empty(M - n, np.int64)
    i = j = 0
    for m in range(M):
        if np.isnan(fix[m]):
            b[j] = m
            j += 1
        else:
            a[i] = m
            i += 1
    Oa, Ob, Oba = np.empty((n, n)), np.empty((M - n, M - n)), np.empty((M - n, n))
    for r in range(n):
        for c in range(n):
            Oa[r, c] = Om[a[r], a[c]]
    for r in range(M - n):
        for c in range(M - n):
            Ob[r, c] = Om[b[r], b[c]]
        for c in range(n):
            Oba[r, c] = Om[b[r], a[c]]
    W = Oba @ np.linalg.inv(Oa)
    z = nb.chol(Ob - W @ Oba.T) @ np.random.standard_normal(M - n)
    da = np.empty(n)
    for r in range(n):
        da[r] = fix[a[r]] - mn[a[r]]
    z += W @ da
    for r in range(M - n):
        y[b[r]] = mn[b[r]] + z[r]
    return y


@jit
def _lnwish(W, S, v):
    n = W.shape[0]
    s = n * (n - 1) / 4 * np.log(np.pi)
    for j in range(n):
        s += math.lgamma(v / 2 - j / 2)
    return ((v - n - 1) / 2 * np.linalg.slogdet(W)[1] - .5 * (S * W).sum() + v / 2 * np.linalg.slogdet(S)[1]
            - v * n / 2 * np.log(2) - s)


@jit
def _resid(y, X, th):
    E = np.empty_like(y)
    for t in range(len(y)):
        E[t] = y[t] - X[t] @ th[t + 1]
    return E


@jit
def _drawb(Ph, blk, nbk, T, b1, b2, bf):
    v = np.zeros(len(blk))
    for r in range(len(blk)):
        v[r] = (Ph[:, r] ** 2).sum()
    for f in range(nbk):
        e, s = 0, 0.0
        for r in range(len(blk)):
            if blk[r] == f:
                e += 1
                s += v[r]
        bf[f] = nb.igam(b1 + T * e / 2, b2 + .5 * s)
    return v


@jit
def _chib(y, X, a0, R0, blk, nbk, tvp, Oms, bs, S1, z0, b1, b2, draws):
    T, M = y.shape
    Ois = nb.sinv(Oms)
    Oi = Ois.copy()
    bf = bs.copy()
    sg, tb = np.ones(T), np.zeros(len(blk))
    burn = 200
    l1, l2 = np.empty(draws), np.zeros(draws)
    for it in range(draws + burn):
        _, af, Pf = _kf(y, X, Oi, 0.0, sg, 1.0, tb, bf[blk], a0, R0)
        th = _ck(af, Pf, 1.0, tb, bf[blk], a0, R0)
        E = _resid(y, X, th)
        St = S1 + E.T @ E
        if it >= burn:
            l1[it - burn] = _lnwish(Ois, St, z0 + T)
        Oi = nb.wish(St, z0 + T)
        if tvp:
            _drawb(th[1:] - th[:-1], blk, nbk, T, b1, b2, bf)
    if tvp:
        for it in range(draws + burn):
            _, af, Pf = _kf(y, X, Ois, 0.0, sg, 1.0, tb, bf[blk], a0, R0)
            th = _ck(af, Pf, 1.0, tb, bf[blk], a0, R0)
            v = _drawb(th[1:] - th[:-1], blk, nbk, T, b1, b2, bf)
            po = 0.0
            for f in range(nbk):
                a, b = b1, b2
                for r in range(len(blk)):
                    if blk[r] == f:
                        a += T / 2
                        b += .5 * v[r]
                po += a * np.log(b) - math.lgamma(a) + (a - 1) * np.log(1 / bs[f]) - b / bs[f]
            if it >= burn:
                l2[it - burn] = po
    ll, _, _ = _kf(y, X, Ois, np.linalg.slogdet(Oms)[1], sg, 1.0, tb, bs[blk], a0, R0)
    pr = _lnwish(Ois, S1, z0)
    po = l1.max() + np.log(np.exp(l1 - l1.max()).mean())
    if tvp:
        for f in range(nbk):
            pr += b1 * np.log(b2) - math.lgamma(b1) + (b1 - 1) * np.log(1 / bs[f]) - b2 / bs[f]
        po += l2.max() + np.log(np.exp(l2 - l2.max()).mean())
    return ll + pr - po


@jit
def _index(y, X, Y, W, xx, In, blk, a0, R0, S0, z0, rho, tvp, exact, b1, b2, a1, a2, draws, burn, thin, H, fh, Cnd,
           t0, m0, sd, p, shk, st, ni, chib, seed, prog):
    np.random.seed(seed)
    T, M = y.shape
    d, q = len(a0), W.shape[1]
    G = shk[1]
    Om, S1 = S0.copy(), z0 * S0
    Oi = nb.sinv(S0)
    nbk = blk.max() + 1
    bf = np.full(nbk, .01 if tvp else 1e-10)
    bv = bf[blk]
    tb, mu, ps = np.zeros(d), np.zeros(nbk), np.ones(nbk)
    s2 = 0.0 if exact else .01
    sg = 1 + s2 * xx
    cc, ac = .005, 0
    nk = draws // thin
    c = G if shk[0] > 0 else M
    Td, Bd, Ls = np.empty((nk, d, T + 1)), np.empty((nk, nbk + 1)), np.empty(nk)
    Om1 = np.zeros((M, M))
    Rd = np.empty((ni, c, M, H + 1))
    Fd = np.empty((nk if fh else 0, M, fh))
    scale = np.outer(sd, sd)
    g = 0
    for it in range(1, burn + draws + 1):
        ll, af, Pf = _kf(y, X, Oi, np.linalg.slogdet(Om)[1], sg, rho, tb, bv, a0, R0)
        th = _ck(af, Pf, rho, tb, bv, a0, R0)
        E = _resid(y, X, th)
        Es = E.copy()
        for t in range(T):
            Es[t] /= sg[t]
        Oi = nb.wish(S1 + E.T @ Es, z0 + T)
        Om = nb.sinv(Oi)
        Ph = th[1:] - rho * th[:-1]
        if rho < 1:
            for r in range(d):
                f = blk[r]
                l1 = 1 / ps[f] + (1 - rho) ** 2 * T / bv[r]
                tb[r] = (mu[f] / ps[f] + (1 - rho) * Ph[:, r].sum() / bv[r]) / l1 + np.random.standard_normal() / np.sqrt(l1)
            for f in range(nbk):
                n, s, ss = 0, 0.0, 0.0
                for r in range(d):
                    if blk[r] == f:
                        n += 1
                        s += tb[r]
                l1 = n / ps[f] + .1
                mu[f] = s / ps[f] / l1 + np.random.standard_normal() / np.sqrt(l1)
                for r in range(d):
                    if blk[r] == f:
                        ss += (tb[r] - mu[f]) ** 2
                ps[f] = nb.igam(1 + n / 2, .1 + .5 * ss)
            Ph = Ph - (1 - rho) * tb
        if tvp:
            _drawb(Ph, blk, nbk, T, b1, b2, bf)
            bv = bf[blk]
        if not exact:
            v = np.empty(T)
            for t in range(T):
                v[t] = (E[t] * (Oi @ E[t])).sum()
            s2n = s2 + cc * np.random.standard_normal()
            if s2n > 0:
                l0 = -(a1 / 2 + 1) * np.log(s2) - a2 / (2 * s2) - .5 * (M * np.log(sg) + v / sg).sum()
                w = 1 + s2n * xx
                l1 = -(a1 / 2 + 1) * np.log(s2n) - a2 / (2 * s2n) - .5 * (M * np.log(w) + v / w).sum()
                if np.log(np.random.random()) < l1 - l0:
                    s2, sg = s2n, w
                    ac += 1
            if it <= burn and it % 50 == 0:
                if ac / 50 > .35:
                    cc *= 1.3
                if ac / 50 < .2:
                    cc *= .7
                ac = 0
            if it == burn:
                ac = 0
        prog[0] = it
        if it > burn and (it - burn) % thin == 0 and g < nk:
            Ls[g] = ll
            Td[g] = th.T
            Bd[g, :nbk] = bf
            Bd[g, nbk] = s2
            Om1 += Om
            g += 1
            if g % st == 0 and g // st <= ni:
                L = nb.chol(scale * Om)
                if shk[0] > 0:
                    L = L[:, (shk[0] - 1) * G:shk[0] * G].copy()
                x = th[t0].copy()
                R = np.zeros((H + 1, M, c))
                R[0] = L
                for h in range(1, H + 1):
                    x = (1 - rho) * tb + rho * x + np.sqrt(bv) * np.random.standard_normal(d)
                    A = ca(_coef(x, In)[:, :M])
                    for i in range(M):
                        for j in range(M):
                            A[i, j] *= sd[i] / sd[j]
                    S = np.zeros((M, c))
                    for l in range(1, min(p, h) + 1):
                        S += R[h - l]
                    R[h] = A @ S
                for h in range(H + 1):
                    for i in range(M):
                        for j in range(c):
                            Rd[g // st - 1, j, i, h] = R[h, i, j]
            if fh:
                n = len(Y)
                Yx = np.empty((n + fh, M))
                Yx[:n] = Y
                x = th[T].copy()
                for h in range(fh):
                    x = (1 - rho) * tb + rho * x + np.sqrt(bv) * np.random.standard_normal(d)
                    z = np.zeros(M + q)
                    ss = 0.0
                    for l in range(1, p + 1):
                        z[:M] += Yx[n + h - l]
                        ss += (Yx[n + h - l] ** 2).sum()
                    if n + h <= len(W):
                        z[M:] = W[n + h - 1]
                    fx = np.full(M, np.nan)
                    if h < Cnd.shape[1]:
                        fx = (Cnd[:, h] - m0) / sd
                    s = _condraw((1 + s2 * ss) * Om, _coef(x, In) @ z, fx)
                    Yx[n + h] = s
                    Fd[g - 1, :, h] = s * sd + m0
    Om1 /= g
    ml = np.nan
    if chib:
        bs = np.empty(nbk)
        for f in range(nbk):
            bs[f] = Bd[:, f].mean()
        ml = _chib(y, X, a0, R0, blk, nbk, tvp, Om1, bs, S1, z0, b1, b2, min(draws, 2000))
    return Td, Bd, Ls, Om1, Rd, Fd, ac / draws, ml


def fcast_out(Fd, Yall, n, N, G, fh, level, ids, hold):
    M = N * G
    key = np.array([[ids[m // G], m % G, h + 1] for m in range(M) for h in range(fh)], float)
    act = np.full((M, fh), np.nan)
    if hold:
        h = min(fh, hold)
        act[:, :h] = Yall[n:n + h].T
    s = nb.summ(Fd.reshape(len(Fd), -1), level)
    out = dict(forecast=np.column_stack([key, s, act.ravel()]))
    X = np.concatenate([np.broadcast_to(Yall[n - 3:n].T, (len(Fd), M, 3)), Fd], 2)
    P = np.full((M, fh, 2), np.nan)
    for h in range(fh):
        a = X[:, :, h + 2]
        P[:, h, 0] = ((X[:, :, h] < a) & (X[:, :, h + 1] < a) & (X[:, :, h + 3] < a)).mean(0)
        P[:, h, 1] = ((X[:, :, h] > a) & (X[:, :, h + 1] > a) & (X[:, :, h + 3] > a)).mean(0)
    out["turning"] = np.column_stack([key, P.reshape(-1, 2)])
    if hold:
        med = s[:, 2].reshape(M, fh)
        A = []
        for g in range(G):
            for h in range(min(fh, hold)):
                e = med[g::G, h] - act[g::G, h]
                b = Yall[n - 1, g::G] - act[g::G, h]
                r = np.sqrt((e ** 2).mean())
                A.append([g, h + 1, r, np.abs(e).mean(), r / np.sqrt((b ** 2).mean())])
        out["accuracy"] = np.array(A)
    return out


def index(Y, ids, tt, G, p=1, W=None, comp=(1, 1, 1), groups=None, loading="own", rho=1., tvp=True, sigma2=False,
          bprior=(5, .5), sigprior=(1, .01), df=None, draws=4000, burn=2000, thin=4, H=10, forecast=0, holdout=0, condition=None,
          irfdate=None, standardize=True, chib=False, level=68, shk=0, seed=1, cb=None):
    check_draws(draws, burn, thin)
    if np.isnan(Y).any() or (W is not None and np.isnan(W).any()):
        raise ModelError("index requires a balanced panel without gaps.")
    if not any(comp) and W is None:
        raise ModelError("Choose at least one component.")
    if chib and (sigma2 or rho < 1):
        raise ModelError("The Chib marginal likelihood needs the exact factorisation (no sigma2) and rho = 1.")
    fh = forecast or holdout
    N, M = len(ids), Y.shape[1]
    Yall = Y
    if holdout:
        Y = Y[:len(Y) - holdout]
    if len(Y) - p < 5:
        raise ModelError("Not enough time periods.")
    m0 = Y.mean(0)
    sd = Y.std(0, ddof=1) if standardize else np.ones(M)
    Y = (Y - m0) / sd
    Wr = np.zeros((len(Yall), 0)) if W is None else (W - W.mean(0)) / W.std(0, ddof=1)
    q = Wr.shape[1]
    grp = np.ones(N) if groups is None else np.asarray(groups)
    In, bk = design(N, G, q, comp, grp, loading == "all")
    d, T = len(In), len(Y) - p
    y = Y[p:]
    Z = sum(Y[p - l:p + T - l] for l in range(1, p + 1))
    xx = sum((Y[p - l:p + T - l] ** 2).sum(1) for l in range(1, p + 1))
    if q:
        Z = np.hstack([Z, Wr[p - 1:p + T - 1]])
        xx = xx + (Z[:, M:] ** 2).sum(1)
    X = np.einsum("rmk,tk->tmr", In, Z)
    Oi = np.eye(M)
    for _ in range(2):
        a0 = syminv(np.einsum("tmr,mn,tns->rs", X, Oi, X)) @ np.einsum("tmr,mn,tn->r", X, Oi, y)
        E = y - X @ a0
        S0 = E.T @ E / T
        if T < 2 * M:
            S0 = .5 * S0 + .5 * np.diag(np.diag(S0))
        Oi = syminv(S0)
    R0 = np.eye(d) * arvar(Y, p).mean()
    z0 = float(df or M + 50)
    st, ni = nb.irf_plan(draws // thin, M * (G if shk else M) * (H + 1))
    t0 = T if irfdate is None else max(1, int((tt[p:p + T] <= irfdate).sum()))
    C = np.empty((M, 0)) if condition is None else np.asarray(condition, float)
    a = (ca(y), ca(X), ca(Y), ca(Wr), xx, ca(In), bk, a0, R0, S0, z0, float(rho), tvp, not sigma2, float(bprior[0]), float(bprior[1]),
         float(sigprior[0]), float(sigprior[1]), draws, burn, thin, H, fh, ca(C), t0, m0, sd, p, np.array([shk, G]), st, ni, chib, seed)
    Td, Bd, Ls, Om, Rd, Fd, acc, ml = nb.run(_index, a, draws + burn, cb)
    key = irfkey(G if shk else M, M, H)
    if shk:
        key[:, 0] += (shk - 1) * G
    Rd = Rd.reshape(len(Rd), -1)
    Rd = Rd[np.isfinite(Rd).all(1)]
    s = nb.summ(Rd, level)
    nbk = bk.max() + 1
    K1 = M * (M + 1) / 2 + (nbk if tvp else 0) + (1 if sigma2 else 0)
    mx = (-Ls).max()
    out = dict(theta=np.column_stack([np.repeat(np.arange(d), T + 1), np.tile(tt[p - 1:p + T], d), nb.summ(Td.reshape(len(Td), -1), level)]),
               blk=bk, hyper=nb.summ(Bd, level), Omega=np.outer(sd, sd) * Om, ml_hm=-(mx + np.log(np.exp(-Ls - mx).mean())), ll_max=Ls.max(),
               npar=K1, schwarz=Ls.max() - .5 * K1 * np.log(T), accept=acc if sigma2 else np.nan, diag=nb.diag(Ls)[None], ml_chib=ml,
               chain=np.column_stack([Ls, Bd]), irf=np.column_stack([key, s[:, [2, 3, 4, 0, 1]]]), irfdate=tt[p + t0 - 1], T=T, d=d, kept=len(Ls),
               origin=tt[len(Y) - 1], horizon=fh)
    if fh:
        out.update(fcast_out(Fd, Yall, len(Y), N, G, fh, level, ids, holdout))
    return out


# ===================================================== time-varying panel VAR
def ownord(i, N, G):
    """Variable order for unit i: its own block first."""
    return np.r_[np.arange(i * G, (i + 1) * G), [j * G + g for j in range(N) if j != i for g in range(G)]].astype(int)


def ownreg(Y, i, N, G, p, det, t1, t2):
    o = ownord(i, N, G)
    Z = [Y[t1 - l:t2 - l][:, o] for l in range(1, p + 1)]
    return np.hstack(Z + ([np.ones((t2 - t1, 1))] if det else []))


def minn(p1, p2, p3, p4, sg, N, p, det):
    """Minnesota-type diagonal: tightness p1, decay p2, other units p3, exogenous p4."""
    v = [(p1 * (p3 if u else 1) / (l ** p2 * s)) ** 2 for l in range(1, p + 1) for u in range(N) for s in sg]
    return np.array(v + ([(p1 * p4) ** 2] if det else []))


def separable(E, N, G):
    T = len(E)
    Eb = E.reshape(T, N, G)
    H = np.einsum("tig,tih->gh", Eb, Eb) / (T * N)
    for _ in range(30):
        Sg = np.einsum("tig,gh,tjh->ij", Eb, syminv(H), Eb) / (T * G)
        if T * G < 3 * N:
            Sg = .5 * Sg + .5 * np.diag(np.diag(Sg))
        Sg /= np.trace(Sg) / N
        H = np.einsum("ij,tig,tjh->gh", syminv(Sg), Eb, Eb) / (T * N)
        H = (H + H.T) / 2
    return Sg, H


def ebfilter(y, X, Sg, H, h, sg, p, det, pm, full=False):
    """Empirical-Bayes filter; the state is (alpha_1..alpha_N, theta)."""
    N, T, k = X.shape
    G = len(H)
    kG, n = k * G, (N + 1) * k * G
    da, dt, db = (minn(x, h[3], h[4], h[5], sg, N, p, det) for x in h[:3])
    rho = h[6]
    m1 = np.zeros(kG)
    m1[[g * k + g for g in range(G)]] = pm
    m0 = (1 - h[8]) * m1
    a = np.r_[np.tile(h[8] * m1, N), m0]
    P = np.zeros((n, n))
    P[:N * kG, :N * kG] = np.kron(np.ones((N, N)), np.kron(H, np.diag(db))) + np.kron(np.eye(N), np.kron(H, np.diag(da)))
    P[N * kG:, N * kG:] = np.kron(H, np.diag(dt))
    Q0 = np.kron(H, np.diag(((1 - rho) ** 2 + h[7]) * dt))
    Ou = np.kron(Sg, H)
    ll, c = 0., N * kG
    path = np.empty((T, 2 * G))
    own = [c + g * k + g for g in range(G)]
    for t in range(T):
        a[c:] = rho * a[c:] + (1 - rho) * m0
        P[:c, c:] *= rho
        P[c:, :c] = P[:c, c:].T
        P[c:, c:] = rho ** 2 * P[c:, c:] + Q0
        Z = np.zeros((N * G, n))
        for i in range(N):
            for g in range(G):
                Z[i * G + g, i * kG + g * k:i * kG + (g + 1) * k] = X[i, t]
                Z[i * G + g, c + g * k:c + (g + 1) * k] = X[i, t]
        PZ = P @ Z.T
        F = Z @ PZ + Ou
        try:
            L = np.linalg.cholesky((F + F.T) / 2)
        except np.linalg.LinAlgError:
            return (np.nan,) * 4 if full else np.nan
        W = np.linalg.solve(L, np.column_stack([y[t] - Z @ a, PZ.T]))
        ll -= .5 * (N * G * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum() + W[:, 0] @ W[:, 0])
        a = a + W[:, 1:].T @ W[:, 0]
        P = P - W[:, 1:].T @ W[:, 1:]
        path[t] = np.r_[a[own], np.sqrt(np.maximum(np.diag(P)[own], 0))]
    return (ll, a, (P + P.T) / 2, path) if full else ll


@jit
def _ownback(C, ords, p, det):
    N, k, G = C.shape
    M = N * G
    A = np.empty((M, M * p))
    for i in range(N):
        for l in range(p):
            for j in range(M):
                for g in range(G):
                    A[i * G + g, l * M + ords[i, j]] = C[i, l * M + j, g]
    return A


@jit
def _tvfcast(Y, C, th0, tbar, rho, LO, LV, LS, LH, ords, p, det, fh):
    N, k, G = C.shape
    M = N * G
    n = len(Y)
    Yx = np.empty((n + fh, M))
    Yx[:n] = Y
    th = th0.copy()
    for h in range(fh):
        th = rho * th + (1 - rho) * tbar + LO @ np.random.standard_normal((k, G)) @ LV.T
        E = LS @ np.random.standard_normal((N, G)) @ LH.T
        for i in range(N):
            for g in range(G):
                s = E[i, g]
                for l in range(p):
                    for j in range(M):
                        s += Yx[n + h - l - 1, ords[i, j]] * (C[i, l * M + j, g] + th[l * M + j, g])
                if det:
                    s += C[i, k - 1, g] + th[k - 1, g]
                Yx[n + h, i * G + g] = s
    return Yx[n:].T.copy()


@jit
def _tvgibbs(y, Y, X, Sg0, H0, h, da, dt, db, a1, a2, pm, ords, p, det, draws, burn, thin, Hor, fh, shk, st, ni, seed, prog):
    np.random.seed(seed)
    N, T, k = X.shape
    G = H0.shape[0]
    M, kG = N * G, k * G
    nk = draws // thin
    rho = h[6]
    xi = np.empty(T)
    for t in range(1, T + 1):
        xi[t - 1] = a2 if a1 == 0 else a1 ** t + a2 * ((1 - a1 ** t) / (1 - a1) if a1 < 1 else t)
    V, Vi = np.diag(np.diag(H0)), np.diag(1 / np.diag(H0))
    PhI = np.diag(1 / db)
    w1 = w2 = k + 2
    s0, h0 = N + 2, G + 2
    W1, W2 = np.diag(da) * (w1 - k - 1), np.diag(dt) * (w2 - k - 1)
    Mu = np.zeros((k, G))
    for g in range(G):
        Mu[g, g] = pm
    T0 = (1 - h[8]) * Mu
    M0 = T0.copy()
    Mu = h[8] * Mu
    Ab = Mu.copy()
    O1i, O2i, Si, Hi = nb.sinv(W1), nb.sinv(W2), nb.sinv(Sg0), nb.sinv(H0)
    B = np.empty((N, k, G))
    for i in range(N):
        B[i] = Mu
    XX = np.empty((N, N, k, k))
    for i in range(N):
        for j in range(N):
            XX[i, j] = ca(X[i].T) @ X[j]
    Th = np.empty((T, G, k))
    for t in range(T):
        Th[t] = T0.T
    Td = np.empty((nk, G, T))
    Cd, Ud = np.empty((nk, G, k)), np.empty((nk, N, G, k))
    c = G if shk > 0 else M
    Rd = np.empty((ni, c * M * (Hor + 1)))
    Fd = np.empty((nk if fh else 0, M, fh))
    Sacc, Hacc = np.zeros((N, N)), np.zeros((G, G))
    P0, Kb = H0 * (h0 - G - 1), Sg0 * (s0 - N - 1)
    zero = np.zeros(M, np.int64)
    gk = 0
    for it in range(1, burn + draws + 1):
        # unit effects
        E = np.empty((T, N, G))
        for t in range(T):
            for i in range(N):
                for g in range(G):
                    E[t, i, g] = y[t, i * G + g] - (X[i, t] * Th[t, g]).sum()
        Q = np.empty((N * kG, N * kG))
        b = np.empty(N * kG)
        VO = nb.kron(Vi, O1i)
        OAV = O1i @ Ab @ Vi
        for i in range(N):
            R = np.zeros((T, G))
            for j in range(N):
                Q[i * kG:(i + 1) * kG, j * kG:(j + 1) * kG] = Si[i, j] * nb.kron(Hi, XX[i, j])
                R += Si[i, j] * E[:, j]
            Q[i * kG:(i + 1) * kG, i * kG:(i + 1) * kG] += VO
            b[i * kG:(i + 1) * kG] = ca((ca(X[i].T) @ R @ Hi + OAV).T).ravel()
        b = nb.ndraw(.5 * (Q + Q.T), b)
        A = np.zeros((k, G))
        for i in range(N):
            B[i] = b[i * kG:(i + 1) * kG].copy().reshape(G, k).T
            A += B[i]
        # common mean and dispersion of the unit effects
        Ab = ca(nb.ndraw(nb.kron(Vi, N * O1i + PhI), ca(((O1i @ A + PhI @ Mu) @ Vi).T).ravel()).reshape(G, k).T)
        A = W1.copy()
        for i in range(N):
            D = B[i] - Ab
            A += D @ Vi @ D.T
        O1i = nb.wish(A, w1 + N * G)
        # time-varying part: filter and simulation smoother given theta_0
        Yr = np.empty((T, N, G))
        for i in range(N):
            Yr[:, i] = y[:, i * G:(i + 1) * G] - X[i] @ B[i]
        K1 = nb.kron(V, nb.sinv(O2i))
        af, Pf = np.empty((T, kG)), np.empty((T, kG, kG))
        t0v = ca(T0.T).ravel()
        a = t0v.copy()
        Pn = np.zeros((kG, kG))
        for t in range(T):
            ap = rho * a + (1 - rho) * t0v
            Pi = nb.sinv(rho ** 2 * Pn + xi[t] * K1)
            Xt = ca(X[:, t])
            A = Xt.T @ Si
            D = Yr[t] - Xt @ ca(ap.reshape(G, k).T)
            Pn = nb.sinv(Pi + nb.kron(Hi, A @ Xt))
            a = ap + Pn @ ca((A @ D @ Hi).T).ravel()
            af[t], Pf[t] = a, Pn
        b = af[T - 1] + nb.chol(Pn) @ np.random.standard_normal(kG)
        Th[T - 1] = b.copy().reshape(G, k)
        for t in range(T - 2, -1, -1):
            Pn = Pf[t].copy()
            J = rho * Pn @ nb.sinv(rho ** 2 * Pn + xi[t + 1] * K1)
            b = af[t] + J @ (b - rho * af[t] - (1 - rho) * t0v) + nb.chol(Pn - rho * J @ Pn) @ np.random.standard_normal(kG)
            Th[t] = b.copy().reshape(G, k)
        # theta_0
        x0 = 1 + 1 / xi[0]
        w = M0.T + Th[0] / xi[0]
        for t in range(1, T):
            x0 += (1 - rho) ** 2 / xi[t]
            w = w + (1 - rho) / xi[t] * (Th[t] - rho * Th[t - 1])
        z = nb.chol(K1) @ np.random.standard_normal(kG) / np.sqrt(x0)
        T0 = ca((w / x0 + z.reshape(G, k)).T)
        # dispersion of the time-varying part
        D = T0 - M0
        A = W2 + D @ Vi @ D.T
        for t in range(T):
            D = ca(Th[t].T) - T0 if t == 0 else ca((Th[t] - rho * Th[t - 1]).T) - (1 - rho) * T0
            A += D @ Vi @ D.T / xi[t]
        O2i = nb.wish(A, w2 + (T + 1) * G)
        # residual covariances
        for t in range(T):
            for i in range(N):
                for g in range(G):
                    E[t, i, g] = Yr[t, i, g] - (X[i, t] * Th[t, g]).sum()
        A = Kb.copy()
        for t in range(T):
            A += E[t] @ Hi @ E[t].T
        Si = nb.wish(A, s0 + G * T)
        A = P0.copy()
        for t in range(T):
            A += E[t].T @ Si @ E[t]
        Hi = nb.wish(A, h0 + N * T)
        prog[0] = it
        if it > burn and (it - burn) % thin == 0 and gk < nk:
            Sgm, Hm = nb.sinv(Si), nb.sinv(Hi)
            s = np.trace(Sgm) / N
            Sacc += Sgm / s
            Hacc += Hm * s
            U = ca(Th[T - 1].T)
            Cd[gk] = (Ab + U).T
            C = np.empty((N, k, G))
            for i in range(N):
                C[i] = B[i] + U
                Ud[gk, i] = C[i].T
            for g in range(G):
                Td[gk, g] = Th[:, g, g]
            if fh:
                Fd[gk] = _tvfcast(Y, B, U, T0, rho, nb.chol(xi[T - 1] * nb.sinv(O2i)), np.sqrt(V), nb.chol(Sgm), nb.chol(Hm), ords, p, det, fh)
            gk += 1
            if gk % st == 0 and gk // st <= ni:
                L = nb.chol(nb.kron(Sgm, Hm))
                if shk > 0:
                    L = L[:, (shk - 1) * G:shk * G].copy()
                Rd[gk // st - 1] = nb.irf(_ownback(C, ords, p, det), L, Hor, zero)
    return Td, Cd, Ud, Rd, Fd, Sacc / gk, Hacc / gk


TVP_HYPER = (.2, .05, .2, 1, .5, 10, .95, .1, .9)
TVP_HNAMES = ["Tightness, unit part", "Tightness, time part", "Tightness, mean", "Lag decay", "Lags of other units",
              "Exogenous terms", "AR of the time part", "Time variation", "Share, unit part"]


def tvp(Y, ids, tt, G, p=1, det=1, method="gibbs", hyper=TVP_HYPER, optimize=False, maxiter=500, arch=None, pm=1.,
        draws=2000, burn=1000, thin=2, H=10, forecast=0, holdout=0, level=68, shk=0, seed=1, cb=None):
    check_draws(draws, burn, thin)
    h = np.array(hyper, float)
    if len(h) != 9 or (h < 0).any() or (h[[0, 1, 2, 4, 5, 7]] == 0).any() or h[6] > 1:
        raise ModelError("The nine hyperparameters must be positive, and the AR coefficient at most one.")
    if np.isnan(Y).any():
        raise ModelError("tvp requires a balanced panel without gaps.")
    fh = forecast or holdout
    N, M, Yall = len(ids), Y.shape[1], Y
    if holdout:
        Y = Y[:len(Y) - holdout]
    T, k = len(Y) - p, M * p + det
    if T < 6:
        raise ModelError("Not enough time periods.")
    a1, a2 = (0., h[7]) if arch is None else map(float, arch)
    if a1 > 1 or (a1 == 0 and a2 == 0):
        raise ModelError("arch(): the first value must not exceed one and both cannot be zero.")
    kG, y = k * G, ca(Y[p:])
    X = np.array([ownreg(Y, i, N, G, p, det, p, p + T) for i in range(N)])
    s2 = np.sqrt(arvar(Y, p).reshape(N, G).mean(0))
    E = np.column_stack([ols(*reg(Y[:, [j]], p, 1)[:2], 1)[1][:, 0] for j in range(M)])
    Sg, Hm = separable(E, N, G)
    ords = np.array([ownord(i, N, G) for i in range(N)], np.int64)
    nk = draws // thin
    st, ni = nb.irf_plan(nk, M * (G if shk else M) * (H + 1))
    out = {}
    if method == "eb":
        if optimize:
            lgt = lambda x: np.log(x / (1 - x))
            q0 = np.log(np.maximum(h, 1e-300))
            q0[6], q0[8] = lgt(min(h[6], .9999)), lgt(min(max(h[8], 1e-4), .9999))

            def par(q):
                r = np.exp(np.clip(q, -30, 30))
                r[[6, 8]] = r[[6, 8]] / (1 + r[[6, 8]])
                return r
            cnt = [0]

            def f(q):
                cnt[0] += 1
                if cb:
                    cb(min(.9, cnt[0] / (1.6 * maxiter)))
                v = ebfilter(y, X, Sg, Hm, par(q), s2, p, det, pm)
                return -v if np.isfinite(v) else 1e12
            o = minimize(f, q0, method="Nelder-Mead", options=dict(maxiter=maxiter, xatol=1e-3, fatol=1e-4, maxfev=4 * maxiter,
                         initial_simplex=np.vstack([q0, q0 + .5 * np.eye(9)])))
            h = par(o.x)
            out["converged"] = bool(o.success)
        ll, a, P, path = ebfilter(y, X, Sg, Hm, h, s2, p, det, pm, True)
        if not np.isfinite(ll):
            raise ModelError("The filter failed; change the hyperparameters.")
        from .core import NORM
        z = NORM.ppf(1 - (100 - level) / 200)
        out["lpd"] = ll
        TP = np.vstack([np.column_stack([np.full(T, g), tt[p:p + T], path[:, g], path[:, G + g], path[:, g],
                                         path[:, g] - z * path[:, G + g], path[:, g] + z * path[:, G + g]]) for g in range(G)])
        rng = np.random.default_rng(seed)
        nb.seed_nb(seed)
        Z = (a + rng.standard_normal((nk, len(a))) @ chol(P).T).reshape(nk, N + 1, G, k)
        Ud = Z[:, :N] + Z[:, N:]
        Cd = Ud.mean(1)
        tbar = np.zeros((k, G))
        tbar[range(G), range(G)] = (1 - h[8]) * pm
        LO = np.diag(np.sqrt(h[7] * minn(h[1], h[3], h[4], h[5], s2, N, p, det)))
        Fd = np.array([_tvfcast(Y, ca(z_[:N].transpose(0, 2, 1)), ca(z_[N].T), tbar, h[6], LO, chol(Hm), chol(Sg), chol(Hm), ords, p, det, fh)
                       for z_ in Z]) if fh else None
        L = chol(np.kron(Sg, Hm))
        L = L[:, (shk - 1) * G:shk * G] if shk else L
        Rd = np.array([irfrow(_ownback(ca(Ud[(j + 1) * st - 1].transpose(0, 2, 1)), ords, p, det), L, H) for j in range(ni)])
    else:
        f = lambda x: minn(x, h[3], h[4], h[5], s2, N, p, det)
        a = (y, ca(Y), ca(X), Sg, Hm, h, f(h[0]), f(h[1]), f(h[2]), a1, a2, float(pm), ords, p, det, draws, burn, thin, H, fh, shk, st, ni, seed)
        Td, Cd, Ud, Rd, Fd, Sg, Hm = nb.run(_tvgibbs, a, draws + burn, cb)
        TP = np.column_stack([np.repeat(np.arange(G), T), np.tile(tt[p:p + T], G), nb.summ(Td.reshape(nk, -1), level)])
    key = irfkey(G if shk else M, M, H)
    if shk:
        key[:, 0] += (shk - 1) * G
    Rd = Rd[np.isfinite(Rd).all(1)]
    s = nb.summ(Rd, level)
    U2 = Ud.reshape(nk, -1)
    out.update(SigmaN=Sg, H=Hm, hyper=h, theta=TP, b=nb.summ(Cd.reshape(nk, -1), level), b_units=U2.mean(0).reshape(N, kG),
               sd_units=U2.std(0, ddof=1).reshape(N, kG), irf=np.column_stack([key, s[:, [2, 3, 4, 0, 1]]]), T=T, k=k, kept=nk,
               origin=tt[len(Y) - 1], horizon=fh)
    if fh:
        out.update(fcast_out(Fd, Yall, len(Y), N, G, fh, level, ids, holdout))
    return out
