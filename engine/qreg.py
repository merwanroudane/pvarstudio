"""Quantile-regression kernels: interior point, constrained fit, Gibbs sampler, QIRF algebra.

Python version of the Mata engine of xtpqvar by Dr Merwan Roudane.
"""
import numpy as np
from . import nbx as nb
from .nbx import jit, ca


@jit
def _bound(v, dv):
    b = 1e20
    for i in range(len(v)):
        if dv[i] < 0:
            t = -v[i] / dv[i]
            if t < b:
                b = t
    return b


@jit
def _chol0(S):
    """Cholesky factor, NaN when S is not positive definite."""
    n = S.shape[0]
    L = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            s = S[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                if not s > 0:
                    return np.full((n, n), np.nan)
                L[i, i] = np.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    return L


@jit
def _solve(M, v):
    L = _chol0(M)
    if np.isfinite(L[0, 0]):
        x = nb.ltsolve(L, nb.lsolve(L, v))
        ok = True
        for t in x:
            if not np.isfinite(t):
                ok = False
        if ok:
            return x
    return np.linalg.pinv(M) @ v


@jit
def _wcross(X, q):
    Z = X.copy()
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i, j] *= q[i]
    return X.T @ Z


@jit
def rq(X, y, tau):
    """Frisch-Newton interior point (Portnoy and Koenker 1997)."""
    n, k = X.shape
    beta = .9995
    a = np.full(n, 1 - tau)
    bX = X.T @ a
    x = a.copy()
    s = 1 - x
    yv = np.linalg.lstsq(X, -y)[0]
    r = -y - X @ yv
    for i in range(n):
        if r[i] == 0:
            r[i] = .001
    z = np.maximum(r, 0.0)
    w = z - r
    gap = -(y * x).sum() - (yv * bX).sum() + w.sum()
    it = stall = 0
    gapold = gap
    while it < 100:
        obj = abs((y * x).sum())
        if gap <= 1e-10 * (1 + obj):
            break
        if stall >= 3 and gap <= 1e-7 * (1 + obj):
            break
        it += 1
        q = 1 / (z / x + w / s)
        rr = z - w
        M = _wcross(X, q)
        dy = _solve(M, X.T @ (q * rr))
        dx = q * (X @ dy - rr)
        ds = -dx
        dz = -z * (1 + dx / x)
        dw = -w * (1 + ds / s)
        fp = min(beta * min(_bound(x, dx), _bound(s, ds)), 1.0)
        fd = min(beta * min(_bound(w, dw), _bound(z, dz)), 1.0)
        if min(fp, fd) < 1:
            mu = (z * x).sum() + (w * s).sum()
            g = ((z + fd * dz) * (x + fp * dx)).sum() + ((w + fd * dw) * (s + fp * ds)).sum()
            mu = mu * (g / mu) ** 3 / (2 * n)
            dxdz = dx * dz
            dsdw = ds * dw
            xi = mu * (1 / x - 1 / s)
            dy = _solve(M, X.T @ (q * (rr + dxdz - dsdw - xi)))
            dx = q * (X @ dy + xi - rr - dxdz + dsdw)
            ds = -dx
            dz = mu / x - z - z * dx / x - dxdz
            dw = mu / s - w - w * ds / s - dsdw
            fp = min(beta * min(_bound(x, dx), _bound(s, ds)), 1.0)
            fd = min(beta * min(_bound(w, dw), _bound(z, dz)), 1.0)
        yo = yv
        x = x + fp * dx
        s = s + fp * ds
        yv = yv + fd * dy
        w = w + fd * dw
        z = z + fd * dz
        gap = (x * z).sum() + (s * w).sum()                # the same as primal minus dual, without its cancellation error
        if not np.isfinite(gap):
            yv = yo
            break
        stall = stall + 1 if gap > .5 * gapold else 0
        gapold = gap
    return -yv


@jit
def rqc(X, y, tau, ix):
    """Composite quantile regression with b[ix] >= 0; tau varies over the rows."""
    n, k = X.shape
    m = len(ix)
    beta, tol = .9995, 1e-10
    c1 = -y
    b = X.T @ (1 - tau)
    x1 = 1 - tau
    s1 = tau.copy()
    x2, z2 = np.ones(m), np.ones(m)
    yv = np.linalg.lstsq(X, -y)[0]
    rr = c1 - X @ yv
    d0 = 1e-3 * (1 + np.abs(rr).mean())
    z1 = np.maximum(rr, 0.0) + d0
    w1 = np.maximum(-rr, 0.0) + d0
    nb_, nc = np.sqrt((b * b).sum()), np.sqrt((c1 * c1).sum())
    stall, gapold = 0, np.inf

    def rt(v):
        o = np.zeros(k)
        for i in range(m):
            o[ix[i]] = v[i]
        return o
    for it in range(300):
        rp = b - X.T @ x1 - rt(x2)
        rd1 = c1 - X @ yv - z1 + w1
        rd2 = -yv[ix] - z2
        gap = (x1 * z1).sum() + (s1 * w1).sum() + (x2 * z2).sum()
        obj = abs((c1 * x1).sum())
        if (np.sqrt((rp * rp).sum()) <= tol * (1 + nb_) and np.sqrt((rd1 * rd1).sum() + (rd2 * rd2).sum()) <= tol * (1 + nc)
                and gap <= tol * (1 + obj)):
            break
        if stall >= 5 and gap <= 1e-7 * (1 + obj):
            break
        mu = gap / (2 * n + m)
        q1 = 1 / (z1 / x1 + w1 / s1)
        q2 = x2 / z2
        M = _wcross(X, q1)
        for i in range(m):
            M[ix[i], ix[i]] += q2[i]
        t1, t2, t3 = -x1 * z1, -s1 * w1, -x2 * z2
        for step in range(2):
            g1 = rd1 - t1 / x1 + t2 / s1
            g2 = rd2 - t3 / x2
            dy = _solve(M, rp + X.T @ (q1 * g1) + rt(q2 * g2))
            dx1 = q1 * (X @ dy - g1)
            dx2 = q2 * (dy[ix] - g2)
            dz1 = (t1 - z1 * dx1) / x1
            dw1 = (t2 + w1 * dx1) / s1
            dz2 = (t3 - z2 * dx2) / x2
            ap = min(1.0, beta * min(_bound(x1, dx1), _bound(s1, -dx1), _bound(x2, dx2)))
            ad = min(1.0, beta * min(_bound(z1, dz1), _bound(w1, dw1), _bound(z2, dz2)))
            if step == 0:
                mua = (((x1 + ap * dx1) * (z1 + ad * dz1)).sum() + ((s1 - ap * dx1) * (w1 + ad * dw1)).sum()
                       + ((x2 + ap * dx2) * (z2 + ad * dz2)).sum())
                sig = (mua / gap) ** 3
                t1 = sig * mu - (x1 * z1 + dx1 * dz1)
                t2 = sig * mu - (s1 * w1 - dx1 * dw1)
                t3 = sig * mu - (x2 * z2 + dx2 * dz2)
        if not (np.isfinite(dy).all() and np.isfinite(dx1).all()):
            break
        x1 = x1 + ap * dx1
        s1 = s1 - ap * dx1
        x2 = x2 + ap * dx2
        yv = yv + ad * dy
        z1 = z1 + ad * dz1
        w1 = w1 + ad * dw1
        z2 = z2 + ad * dz2
        stall = stall + 1 if gap > .5 * gapold else 0
        gapold = gap
    return -yv


@jit
def gibbs(Z, y, tau, mu, pv, niter, burn, thin, loose):
    """Kozumi and Kobayashi (2011) sampler, normal prior N(mu, diag(pv))."""
    T, k = Z.shape
    nk = (niter - burn) // thin
    tsq = 2 / (tau * (1 - tau))
    th = (1 - 2 * tau) / (tau * (1 - tau))
    b, nu, lam = mu.copy(), np.ones(T), 1.0
    Out = np.empty((nk, k))
    r = 0
    for ii in range(1, niter + 1):
        yt = y - th * nu
        res = yt - Z @ b
        g = .01 + nu.sum() + .5 * (res ** 2 / (tsq * nu)).sum()
        sig = g / np.random.gamma(.01 + 3 * T / 2, 1.0)
        w = 1 / (sig * tsq * nu)
        Q = _wcross(Z, w)
        for i in range(k):
            Q[i, i] += 1 / (pv[i] * lam)
        b = nb.ndraw(Q, Z.T @ (yt * w) + mu / (pv * lam))
        dv = np.maximum(np.abs(y - Z @ b), 1e-12)
        k2 = (th ** 2 + 2 * tsq) / (sig * tsq)
        for t in range(T):
            m = np.sqrt(th ** 2 + 2 * tsq) / dv[t]
            v0 = np.random.standard_normal() ** 2
            ww = m * v0
            x1 = m + m / (2 * k2) * (ww - np.sqrt(ww * (4 * k2 + ww)))
            nu[t] = 1 / (m * m / x1 if np.random.random() > m / (m + x1) else x1)
        if loose:
            lam = (6 + .5 * ((b - mu) ** 2 / pv).sum()) / np.random.gamma(3 + k / 2, 1.0)
        if ii > burn and (ii - burn) % thin == 0 and r < nk:
            Out[r] = b
            r += 1
    return Out


# ---------------------------------------------------------------- QIRF algebra
@jit
def unpack(C, off, gk, K, p, m, rec, wbar):
    A0, Al, om = np.zeros((K, K)), np.zeros((K, K * p)), np.zeros(K)
    for k in range(K):
        b = C[gk[k], off[k]:off[k + 1]]
        om[k] = b[0]
        for i in range(m):
            om[k] += b[1 + K * p + i] * wbar[i]
        for i in range(K * p):
            Al[k, i] = b[1 + i]
        if rec:
            for i in range(k):
                A0[k, i] = b[1 + K * p + m + i]
    return A0, Al, om


@jit
def _cmmom(C, off, grows, K, p, m, wbar):
    """Moments of the random-coefficient form (Chavleishvili and Manganelli 2024)."""
    G = len(grows)
    Eom, Eom2, mnu = np.zeros(K), np.zeros(K), np.zeros(K)
    Ea0, EA, Eoa, muB, S = np.zeros((K, K)), np.zeros((K, K * p)), np.zeros((K, K)), np.zeros((K, K * p)), np.zeros((K, K))
    Ek = np.zeros((K, K, K))
    for g in range(G):
        A0, Al, om = unpack(C, off, np.full(K, grows[g]), K, p, m, True, wbar)
        Eom += om / G
        Eom2 += om ** 2 / G
        Ea0 += A0 / G
        EA += Al / G
        for k in range(K):
            Eoa[k] += om[k] * A0[k] / G
            for i in range(K):
                for j in range(K):
                    Ek[k, i, j] += A0[k, i] * A0[k, j] / G
    for k in range(K):
        mnu[k] = Eom[k]
        muB[k] = EA[k]
        for j in range(k):
            mnu[k] += Ea0[k, j] * mnu[j]
            muB[k] += Ea0[k, j] * muB[j]
        for l in range(k):
            S[k, l] = Eom[k] * mnu[l]
            for j in range(k):
                S[k, l] += Ea0[k, j] * S[j, l]
            S[l, k] = S[k, l]
        S[k, k] = Eom2[k]
        for j in range(k):
            S[k, k] += 2 * Eoa[k, j] * mnu[j]
            for l in range(k):
                S[k, k] += Ek[k, j, l] * S[j, l]
    return S - np.outer(mnu, mnu), muB


@jit
def qirf(C, off, gk, grows, K, p, m, wbar, idn, Pimp, j, H, ssmode, ssval, sdj):
    """Quantile responses K x (H+1). idn: 1 coexceed, 2 cm, 3 cmlr, 4 ols, 5 recursive."""
    rec = idn == 2 or idn == 3 or idn == 5
    A0, Al, om = unpack(C, off, gk, K, p, m, rec, wbar)
    IA = np.linalg.inv(np.eye(K) - A0)
    Bl = IA @ Al
    if idn == 1 or idn == 4:
        s = Pimp[:, j].copy()
    elif idn == 5:
        s = IA[:, j].copy()
    else:
        V, mb = _cmmom(C, off, grows, K, p, m, wbar)
        L = _chol0(.5 * (V + V.T))
        if idn == 3:
            Ml = np.eye(K)
            for l in range(p):
                Ml -= mb[:, l * K:(l + 1) * K]
            Mi = np.linalg.inv(Ml)
            L = Ml @ _chol0(Mi @ V @ Mi.T)
        s = L[:, j].copy()
    if ssmode == 1:
        s = s * (sdj / s[j])
    elif ssmode == 2:
        s = s * (ssval / s[j])
    R = np.zeros((K, H + 1))
    R[:, 0] = s
    for h in range(1, H + 1):
        for l in range(1, min(p, h) + 1):
            for i in range(K):
                for c in range(K):
                    R[i, h] += Bl[i, (l - 1) * K + c] * R[c, h - l]
    return R


@jit
def qirf_delta(C, off, gk, grows, K, p, m, wbar, idn, Pimp, j, H, ssmode, ssval, sdj, V, step):
    D = np.empty((K * (H + 1), V.shape[0]))
    par = 0
    for k in range(K):
        for g in range(C.shape[0]):
            for c in range(off[k], off[k + 1]):
                o = C[g, c]
                C[g, c] = o + step
                Rp = qirf(C, off, gk, grows, K, p, m, wbar, idn, Pimp, j, H, ssmode, ssval, sdj)
                C[g, c] = o - step
                Rm = qirf(C, off, gk, grows, K, p, m, wbar, idn, Pimp, j, H, ssmode, ssval, sdj)
                C[g, c] = o
                D[:, par] = ((Rp - Rm) / (2 * step)).ravel()
                par += 1
    DV = D @ V
    out = np.empty(D.shape[0])
    for i in range(len(out)):
        out[i] = np.sqrt((DV[i] * D[i]).sum())
    return out.reshape(K, H + 1)


@jit
def fcpath(C, off, GK, hist, K, p, m, rec, wbar):
    """Forecasts along a quantile path; hist[0] is the origin. K x (H+1)."""
    H = GK.shape[0]
    R = np.empty((K, H + 1))
    R[:, 0] = hist[0]
    Hs = hist.copy()
    for h in range(H):
        A0, Al, om = unpack(C, off, GK[h], K, p, m, rec, wbar)
        y = om
        for l in range(p):
            for i in range(K):
                for c in range(K):
                    y[i] += Al[i, l * K + c] * Hs[l, c]
        for i in range(K):       # A0 is strictly lower triangular
            for c in range(i):
                y[i] += A0[i, c] * y[c]
        for l in range(p - 1, 0, -1):
            Hs[l] = Hs[l - 1]
        Hs[0] = y
        R[:, h + 1] = y
    return R


@jit
def fcdelta(C, off, GK, hist, K, p, m, rec, wbar, V, step):
    H = GK.shape[0]
    D = np.empty((K * (H + 1), V.shape[0]))
    par = 0
    for k in range(K):
        for g in range(C.shape[0]):
            for c in range(off[k], off[k + 1]):
                o = C[g, c]
                C[g, c] = o + step
                Rp = fcpath(C, off, GK, hist, K, p, m, rec, wbar)
                C[g, c] = o - step
                Rm = fcpath(C, off, GK, hist, K, p, m, rec, wbar)
                C[g, c] = o
                D[:, par] = ((Rp - Rm) / (2 * step)).ravel()
                par += 1
    DV = D @ V
    out = np.empty(D.shape[0])
    for i in range(len(out)):
        out[i] = np.sqrt((DV[i] * D[i]).sum())
    return out.reshape(K, H + 1)


@jit
def fcsim(C, off, H, hist, K, p, m, rec, wbar, reps, seed):
    np.random.seed(seed)
    G = C.shape[0]
    Y = np.empty((reps, K, H + 1))
    for r in range(reps):
        GK = np.random.randint(0, G, (H, K))
        Y[r] = fcpath(C, off, GK, hist, K, p, m, rec, wbar)
    return Y


@jit
def twoway(X, w, u, t, N, T):
    """Weighted projection off unit and time dummies by alternating projections."""
    n, k = X.shape
    Xt = X.copy()
    su, st = np.zeros(N), np.zeros(T)
    for i in range(n):
        su[u[i]] += w[i]
        st[t[i]] += w[i]
    for it in range(1000):
        Xo = Xt.copy()
        for g, s, M in ((u, su, N), (t, st, T)):
            a = np.zeros((M, k))
            for i in range(n):
                if w[i] != 0:
                    a[g[i]] += w[i] * Xt[i]
            for i in range(n):
                if s[g[i]] > 0:
                    Xt[i] -= a[g[i]] / s[g[i]]
        if np.abs(Xt - Xo).max() < 1e-11:
            break
    return Xt


@jit
def ipc_loop(Z, y, P, th, N, r):
    """Interactive-effects mean model: alternate slopes and principal components (Bai 2009)."""
    T = len(y) // N
    for it in range(10000):
        W = np.ascontiguousarray((y - Z @ th).reshape(N, T))
        if N <= T:
            Q = np.ascontiguousarray(np.linalg.eigh(W @ W.T)[1][:, N - r:])
            C = Q @ (Q.T @ W)
        else:
            Q = np.ascontiguousarray(np.linalg.eigh(W.T @ W)[1][:, T - r:])
            C = (W @ Q) @ Q.T
        new = P @ (y - np.ascontiguousarray(C).ravel())
        done = np.abs(new - th).max() < 1e-10
        th = new
        if done:
            break
    return th
