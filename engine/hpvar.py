"""Bayesian hierarchical panel VAR for forecasting: models of the R package bpvars (Sanchez-Martinez and Wozniak).

Y_c = X_c A_c + E_c, A_c, S_c | . ~ MNIW(A, V, (nu - N - 1) S, nu), A ~ MN(m M, V, s I), S ~ W(s I, N + 1), V ~ IW(w W, N + 1).
kind: 'panel' (global prior), 'jaro' (Jarocinski 2010), 'group' (units of a group share A and S),
'gprior' (one global prior for each group). The separate VARs of bpvars (bvars) are left out: they are time-series models.
A is K x N (regressors x equations), regressors: lags, constant, exogenous.
"""
import math
import numpy as np
from numba import njit
from .core import ModelError


@njit(cache=True)
def seed_(s):
    np.random.seed(s)


@njit(cache=True)
def _chi(n):
    return 2 * np.random.standard_gamma(n / 2)


@njit(cache=True)
def rw(S, nu):
    """Wishart with scale S."""
    n = len(S)
    L, B = np.linalg.cholesky(S), np.zeros((n, n))
    for i in range(n):
        B[i, i] = math.sqrt(_chi(nu - i))
        for j in range(i):
            B[i, j] = np.random.standard_normal()
    X = L @ B
    return X @ X.T


@njit(cache=True)
def sym(A):
    return .5 * (A + A.T)


@njit(cache=True)
def inv(A):
    """Inverse of a covariance matrix whose variances may differ by many orders of magnitude."""
    n = len(A)
    B = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            B[i, j] = .5 * (A[i, j] + A[j, i]) / math.sqrt(A[i, i] * A[j, j])
    B = np.linalg.inv(B)
    R = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            R[i, j] = .5 * (B[i, j] + B[j, i]) / math.sqrt(A[i, i] * A[j, j])
    return R


@njit(cache=True)
def nrm(r, c):
    X = np.empty((r, c))
    for i in range(r):
        for j in range(c):
            X[i, j] = np.random.standard_normal()
    return X


@njit(cache=True)
def rmn(A, V, S):
    """Matrix normal: V covariance of the rows, S of the columns."""
    return A + np.linalg.cholesky(V) @ nrm(*A.shape) @ np.linalg.cholesky(S).T


@njit(cache=True)
def riw(S, nu):
    return inv(rw(inv(S), nu))


@njit(cache=True)
def draw_AS(Y, X, A, Vi, S0, nu):
    """A_c, S_c given the prior MNIW(A, V, S0, nu)."""
    Vb, E = inv(X.T @ X + Vi), Y - X @ A                    # in deviations from A: no cancellation when V is tiny
    D = Vb @ (X.T @ E)
    E = E - X @ D
    S = riw(sym(S0 + E.T @ E + D.T @ (Vi @ D)), nu + len(Y))
    return rmn(A + D, Vb, S), S


@njit(cache=True)
def _lkw(x, l, k, d, sw):
    w = math.exp(x)
    return k * x - w / sw - .5 * d * np.log(w + l).sum()


@njit(cache=True)
def slice_w(w, R, W, sw, aw, eta, n):
    """w with A and V integrated out: V has scale w W + R and eta + n degrees of freedom. Slice sampler in log w."""
    h = 1 / np.sqrt(np.diag(W))
    l = np.maximum(np.linalg.eigvalsh(sym(h.reshape(-1, 1) * R * h)), 0.)
    k, d, x = aw + len(W) * eta / 2, eta + n, math.log(w)
    for _ in range(3):
        u = _lkw(x, l, k, d, sw) + math.log(1 - np.random.random())
        a = x - 2 * np.random.random()
        b = a + 2
        while _lkw(a, l, k, d, sw) > u and a > -200:
            a -= 2
        while _lkw(b, l, k, d, sw) > u and b < 200:
            b += 2
        while True:
            z = a + (b - a) * np.random.random()
            if _lkw(z, l, k, d, sw) >= u or b - a < 1e-12:
                x = z
                break
            if z < x:
                a = z
            else:
                b = z
    return math.exp(x)


@njit(cache=True)
def draw_AV(Ac, Si, s, m, w, M, W, eta, sw=0., aw=0.):
    """Global A and V given A_c and the inverses of S_c. With sw > 0, w is drawn first, given everything but A and V."""
    C, K, N = Ac.shape
    P = np.eye(N) / s
    A0 = m * M                                              # everything in deviations from the prior mean
    R, Q = np.zeros((K, N)), np.zeros((K, K))
    for c in range(C):
        P += Si[c]
        D = Ac[c] - A0
        a = D @ Si[c]
        R += a
        Q += a @ D.T
    S = inv(P)
    A = R @ S
    Q = sym(Q - R @ A.T)
    if sw > 0:
        w = slice_w(w, Q, W, sw, aw, eta, C * N)
    V = riw(sym(Q + w * W), eta + C * N)
    return rmn(A0 + A, V, S), V, w


@njit(cache=True)
def draw_m(A, Vi, s, M, mu, s2, f=1.):
    X = Vi @ M / f
    p = 1 / s2 + (X * M).sum() / s
    return (mu / s2 + (X * A).sum() / s) / p + np.random.standard_normal() / math.sqrt(p)


@njit(cache=True)
def draw_w(Vi, W, sw, aw, eta, asis=False):
    r = 1 / sw + .5 * (Vi * W).sum()
    g = np.random.standard_gamma(aw + len(W) * eta / 2)
    return g * r if asis else g / r


@njit(cache=True)
def draw_s(A, Vi, S, m, M, ss, ns, mu):
    D = A - m * M
    K, N = A.shape
    return (ss + ((Vi @ D) * D).sum() + np.trace(S)) / _chi(ns + K * N + N * mu)


@njit(cache=True)
def draw_S(Si, nu, s, mu):
    C, N, _ = Si.shape
    P = np.eye(N) / s
    for c in range(C):
        P += (nu - N - 1) * Si[c]
    return rw(sym(np.linalg.inv(sym(P))), C * nu + mu)


@njit(cache=True)
def ld(S):
    return 2 * np.log(np.diag(np.linalg.cholesky(S))).sum()


@njit(cache=True)
def lk_nu(nu, C, N, lds, ldS, tr, lam):
    """Kernel of nu: C inverse Wishart densities with mean S and the exponential prior with mean lam."""
    k = nu - N - 1
    a = 0.
    for i in range(N):
        a += math.lgamma((nu - i) / 2)
    return .5 * C * nu * (N * math.log(k) + ldS - N * math.log(2)) - C * a - .5 * (nu + N + 1) * lds - .5 * k * tr - nu / lam


@njit(cache=True)
def mh_nu(nu, sc, C, N, lds, ldS, tr, lam, it, ag, at):
    """Adaptive random walk on log(nu - N - 1)."""
    x = math.log(nu - N - 1)
    y = x + math.exp(sc) * np.random.standard_normal()
    n2 = N + 1 + math.exp(y)
    a = lk_nu(n2, C, N, lds, ldS, tr, lam) + y - lk_nu(nu, C, N, lds, ldS, tr, lam) - x if y < 12 else -1e300
    pr = min(1., math.exp(min(a, 0.))) if a == a else 0.
    if np.random.random() < pr:
        nu = n2
    return nu, sc + (it + 1) ** (-at) * (pr - ag), pr


@njit(cache=True)
def _xrow(y, t, p, Z, out):
    N = y.shape[1]
    for l in range(p):
        for j in range(N):
            out[l * N + j] = y[t - 1 - l, j]
    for j in range(Z.shape[1]):
        out[p * N + j] = Z[t, j]


@njit(cache=True)
def design(y, Z, p):
    T, N = y.shape
    X = np.empty((T - p, N * p + Z.shape[1]))
    for t in range(p, T):
        _xrow(y, t, p, Z, X[t - p])
    return X


@njit(cache=True)
def impute(y, mis, Z, A, S, p, Am, Sm):
    """Draws missing values from their distribution given all other data; periods before the sample: a wide prior."""
    T, N = y.shape
    Si = np.linalg.inv(S)
    x = np.empty(A.shape[0])
    for t in range(T):
        k = 0
        for j in range(N):
            k += mis[t, j]
        if k == 0:
            continue
        P, h = np.zeros((N, N)), np.zeros(N)
        if t >= p:
            _xrow(y, t, p, Z, x)
            P += Si
            h += Si @ (A.T @ x)
        else:
            for j in range(N):
                P[j, j] += 1 / Sm[j]
                h[j] += Am[j] / Sm[j]
        for l in range(1, p + 1):
            if p <= t + l < T:
                B = A[(l - 1) * N:l * N].T.copy()
                _xrow(y, t + l, p, Z, x)
                e = y[t + l] - A.T @ x + B @ y[t]
                P += B.T @ Si @ B
                h += B.T @ (Si @ e)
        i = np.flatnonzero(mis[t])
        o = np.flatnonzero(mis[t] == 0)
        Q, g = np.empty((k, k)), np.empty(k)
        for a in range(k):
            g[a] = h[i[a]]
            for b in o:
                g[a] -= P[i[a], b] * y[t, b]
            for b in range(k):
                Q[a, b] = P[i[a], i[b]]
        L = np.linalg.cholesky(np.linalg.inv(sym(Q)))
        d = L @ (L.T @ g) + L @ nrm(k, 1)[:, 0]
        for a in range(k):
            y[t, i[a]] = d[a]


@njit(cache=True)
def _pool(y, Z, t0, t1, p, g, ga, K):
    """Cross products of all units of group g."""
    N = y.shape[2]
    XX, XY, YY, T = np.zeros((K, K)), np.zeros((K, N)), np.zeros((N, N)), 0
    for c in range(len(y)):
        if ga[c] == g:
            x = design(y[c, t0[c]:t1[c]].copy(), Z[c, t0[c]:t1[c]].copy(), p)
            u = y[c, t0[c] + p:t1[c]].copy()
            XX += x.T @ x
            XY += x.T @ u
            YY += u.T @ u
            T += len(u)
    return XX, XY, YY, T


@njit(cache=True)
def _group(y, Z, t0, t1, p, G, ga, A, Vi, S0, nu, Ag, Sg):
    """Units of a group share the coefficients."""
    for g in range(G):
        XX, XY, YY, T = _pool(y, Z, t0, t1, p, g, ga, len(A))
        Vb, U = inv(XX + Vi), XY - XX @ A
        D = Vb @ U
        S = riw(sym(S0 + YY - A.T @ XY - U.T @ (A + D)), nu + T)
        Sg[g] = S
        Ag[g] = rmn(A + D, Vb, S)


@njit(cache=True)
def _pick(l):
    l = np.exp(l - l.max())
    u, k = np.random.random() * l.sum(), 0
    while k < len(l) - 1 and u > l[k]:
        u -= l[k]
        k += 1
    return k


@njit(cache=True)
def _lg(Y, X, Ag, Sg):
    """Log likelihood of one unit under each group."""
    G = len(Ag)
    l = np.empty(G)
    for g in range(G):
        e = Y - X @ Ag[g].copy()
        l[g] = -.5 * len(e) * ld(Sg[g].copy()) - .5 * ((e @ np.linalg.inv(Sg[g].copy())) * e).sum()
    return l


@njit(cache=True)
def _lp(a, si, Ag, Sg, Vi, nu):
    """Log prior density of the parameters of one unit under each group."""
    G, _, N = Ag.shape
    l = np.empty(G)
    for g in range(G):
        d = a - Ag[g]
        l[g] = .5 * nu * ld(Sg[g].copy()) - .5 * (nu - N - 1) * (Sg[g] * si).sum() - .5 * ((Vi @ d) * (d @ si)).sum()
    return l


@njit(cache=True)
def _stat(Sx, Si, Sgl):
    a = t = 0.
    for c in range(len(Sx)):
        a += ld(Sx[c].copy())
        t += (Sgl * Si[c]).sum()
    return a, t


@njit(cache=True)
def _jaro(Ac, Si, V, W, ss, ns):
    """Flat prior on A; V = s W."""
    C, K, N = Ac.shape
    P, R = np.zeros((N, N)), np.zeros((K, N))
    for c in range(C):
        P += Si[c]
        R += Ac[c].copy() @ Si[c].copy()
    Q = sym(np.linalg.inv(P))
    A = rmn(R @ Q, V, Q)
    q, Wi = 0., np.linalg.inv(W)
    for c in range(C):
        d = Ac[c] - A
        q += ((Wi @ d) * (d @ Si[c].copy())).sum()
    return A, (ss + q) / _chi(ns + C * N * K)


@njit(cache=True)
def _gprior(Ac, Si, ga, Ag, Sg, nu, s, m, w, M, W, hy, asis):
    """Global prior of each group with a common V."""
    eta, mu, lam, mm, s2, sw, aw, ss, ns = hy
    C, K, N = Ac.shape
    G = len(Ag)
    P, R, Q, A0 = np.zeros((G, N, N)), np.zeros((G, K, N)), np.zeros((K, K)), m * M
    H, n = np.zeros((G, N, N)), np.zeros(G)
    for g in range(G):
        P[g] = np.eye(N) / s
        H[g] = np.eye(N) / s
    for c in range(C):
        g = ga[c]
        D = Ac[c] - A0
        a = D @ Si[c].copy()
        P[g] += Si[c]
        H[g] += (nu - N - 1) * Si[c]
        R[g] += a
        Q += a @ D.T
        n[g] += 1
    for g in range(G):
        r = R[g].copy()
        Q -= r @ inv(P[g]) @ r.T
    if not asis:
        w = slice_w(w, sym(Q), W, sw, aw, eta, C * N)
    V = riw(sym(Q + w * W), eta + C * N)
    Vi = inv(V)
    X = Vi @ M
    pm, hm = 1 / s2, mm / s2
    for g in range(G):
        S = inv(P[g])
        Ag[g] = rmn(A0 + R[g].copy() @ S, V, S)
        Sg[g] = rw(inv(H[g]), n[g] * nu + mu)
        pm += (X * M).sum() / s
        hm += (X * Ag[g]).sum() / s
    m = hm / pm + np.random.standard_normal() / math.sqrt(pm)
    if asis:
        w = draw_w(Vi, W, sw, aw, eta, asis)
    q = ss
    for g in range(G):
        d = Ag[g] - m * M
        q += ((Vi @ d) * d).sum() + np.trace(Sg[g])
    return V, m, w, q / _chi(ns + G * (K * N + N * mu))


@njit(cache=True)
def _ch(A, n):
    """Cholesky factor of A[:n, :n] in place (lower part). A zero pivot leaves a zero column. Returns the log determinant."""
    l = 0.
    for j in range(n):
        d, a = A[j, j], A[j, j]
        for k in range(j):
            d -= A[j, k] ** 2
        d = math.sqrt(d) if d > 1e-14 * a else 0.
        A[j, j] = d
        l += 2 * math.log(d) if d > 0 else 0.
        for i in range(j + 1, n):
            v = A[i, j]
            for k in range(j):
                v -= A[i, k] * A[j, k]
            A[i, j] = v / d if d > 0 else 0.
    return l


@njit(cache=True)
def _fs(L, B, n, q):
    """Solves L X = B in place."""
    for i in range(n):
        for c in range(q):
            v = B[i, c]
            for k in range(i):
                v -= L[i, k] * B[k, c]
            B[i, c] = v / L[i, i] if L[i, i] > 0 else 0.


@njit(cache=True)
def _lsc(t, a, i):
    """Log density of t (V becomes T V T) with the unit coefficients, the global coefficients and w integrated out.
    With i[1] = 1 the global coefficients are drawn as well (z holds standard normals)."""
    Si, F, c0, c1, V, Vi, W, M, ga, h, z, out = a
    C, K, N = c0.shape
    ldV, k, eta, sw, m, s = h[0], h[1], h[2], h[3], h[4], h[5]
    G = i[0]
    u, st, q0, q1 = np.exp(-t), t.sum(), 0., 0.
    P0, B0 = np.empty((K, K)), np.zeros((K, N))
    for a1 in range(K):
        q0 += W[a1, a1] * Vi[a1, a1] * u[a1] ** 2
        for b1 in range(K):
            P0[a1, b1] = Vi[a1, b1] * u[a1] * u[b1] / s
            for n in range(N):
                B0[a1, n] += m * P0[a1, b1] * M[b1, n]
    for a1 in range(K):
        for n in range(N):
            q1 += m * M[a1, n] * B0[a1, n]
    r = -eta * st - k * math.log(1 / sw + .5 * q0) - .5 * G * N * (ldV + 2 * st) - .5 * G * q1
    L, b = np.zeros((G, N * K, N * K)), np.zeros((G, N * K, 1))
    for g in range(G):
        for n in range(N):
            for a1 in range(K):
                b[g, n * K + a1, 0] = B0[a1, n]
                for b1 in range(K):
                    L[g, n * K + a1, n * K + b1] = P0[a1, b1]
    R, X, H, S = np.empty((K, K)), np.empty((K, K + N)), np.empty((K, K)), np.empty((K, K + N))
    for c in range(C):
        f, g = F[c], ga[c]                                 # X'X = f f', X'Y = f c0, c1 = c0 Si
        for a1 in range(K):
            for b1 in range(K):
                v = 0.
                for d in range(K):
                    v += V[a1, d] / (u[a1] * u[d]) * f[d, b1]
                H[a1, b1] = v
        for a1 in range(K):
            for b1 in range(K):
                v = 1. if a1 == b1 else 0.
                for d in range(K):
                    v += f[d, a1] * H[d, b1]
                R[a1, b1] = v
                X[a1, b1] = f[b1, a1]
            for n in range(N):
                X[a1, K + n] = c1[c, a1, n]
        r -= .5 * N * _ch(R, K)
        _fs(R, X, K, K + N)
        for n in range(N):                                 # c0' (I + f'Vf)^-1 c0 Si, trace
            for a1 in range(K):
                S[a1, n] = c0[c, a1, n]
        _fs(R, S, K, N)
        for n in range(N):
            for a1 in range(K):
                r -= .5 * S[a1, n] * X[a1, K + n]
        for a1 in range(K):
            for b1 in range(K + N):
                v = 0.
                for d in range(K):
                    v += X[d, a1] * X[d, b1]
                S[a1, b1] = v
        for n in range(N):
            for a1 in range(K):
                b[g, n * K + a1, 0] += S[a1, K + n]
                for l in range(N):
                    for b1 in range(K):
                        L[g, n * K + a1, l * K + b1] += Si[c, n, l] * S[a1, b1]
    for g in range(G):
        r -= .5 * _ch(L[g], N * K)
        _fs(L[g], b[g], N * K, 1)
        for d in range(N * K):
            r += .5 * b[g, d, 0] ** 2
        if i[1]:
            for d in range(N * K - 1, -1, -1):
                v = b[g, d, 0] + z[g, d]
                for l in range(d + 1, N * K):
                    v -= L[g, l, d] * z[g, l]
                z[g, d] = v / L[g, d, d]                   # overwritten with the draw
                out[g, d % K, d // K] = z[g, d]
    return r


@njit(cache=True)
def _slice(t, d, a, i, B):
    """One slice sampling step from t along d, by stepping out (up to B) and shrinking."""
    u, n, y = 0., 0, 0.
    lo = -3 * np.random.random()
    hi, x, stage = lo + 3, 0., 0
    while n < 200:
        n += 1
        y = _lsc(t + x * d, a, i)
        if stage == 0:
            u, x, stage = y + math.log(1 - np.random.random()), lo, 1
        elif stage == 1:
            if y > u and lo > -B:
                lo -= 3
                x = lo
            else:
                x, stage = hi, 2
        elif stage == 2 and y > u and hi < B:
            hi += 3
            x = hi
        else:
            if stage == 3 and y >= u:
                return t + x * d
            if stage == 3:
                if x < 0:
                    lo = x
                else:
                    hi = x
            stage, x = 3, lo + (hi - lo) * np.random.random()
    return t


@njit(cache=True)
def _scale(Si, HH, HY, A, ga, V, M, m, s, W, sw, aw, eta):
    """Rescales V (all rows, then one row at random) by slice sampling, with unit and global coefficients and w integrated out,
    then draws w and the global coefficients. Without this step the chain can stay for very long where V and all
    deviations from the prior mean are close to zero."""
    C, K, N = HY.shape
    G = len(A)
    F, c0, c1 = np.zeros((C, K, K)), HY.copy(), np.zeros((C, K, N))
    for c in range(C):
        for a in range(K):
            for b in range(a + 1):
                F[c, a, b] = HH[c, a, b]
        _ch(F[c], K)
        _fs(F[c], c0[c], K, N)
        c1[c] = c0[c].copy() @ Si[c].copy()
    h, i = np.empty(6), np.zeros(2, np.int64)
    h[0], h[1], h[2], h[3], h[4], h[5] = ld(V), aw + K * eta / 2, eta, sw, m, s
    i[0] = G
    z, out = np.random.standard_normal((G, K * N)), np.zeros((G, K, N))
    a = Si, F, c0, c1, V, inv(V), W, M, ga, h, z, out
    t = _slice(np.zeros(K), np.ones(K), a, i, 14.)
    d = np.zeros(K)
    d[np.random.randint(K)] = 1.
    t = _slice(t, d, a, i, 14.)
    i[1] = 1
    _lsc(t, a, i)
    V = V.copy()
    for a1 in range(K):
        for b1 in range(K):
            V[a1, b1] *= math.exp(t[a1] + t[b1])
    return V, draw_w(inv(V), W, sw, aw, eta), out


@njit(cache=True)
def _nug(ga, Sg, Sc, Si):
    a = b = t = 0.
    C = len(ga)
    for c in range(C):
        a += ld(Sc[c].copy())
        b += ld(Sg[ga[c]].copy()) / C
        t += (Sg[ga[c]] * Si[c]).sum()
    return a, b, t


@njit(cache=True)
def _units(kind, y, mis, Z, t0, t1, p, ga, est, A, Vi, S0, nu, Ag, Sg, Ac, Sc, Si, HH, HY, a0, v0):
    """One pass over the units: missing values, coefficients, covariances, group membership."""
    N = y.shape[2]
    for c in range(len(y)):
        a, b = t0[c], t1[c]
        q, zz = y[c, a:b].copy(), Z[c, a:b].copy()
        if mis[c, a:b].sum() > 0:
            impute(q, mis[c, a:b].copy(), zz, Ac[c].copy(), Sc[c].copy(), p, a0[c], v0[c])
            y[c, a:b] = q
        Y, X = q[p:].copy(), design(q, zz, p)
        if kind == 2:
            if est:
                ga[c] = _pick(_lg(Y, X, Ag, Sg))
            Ac[c], Sc[c] = Ag[ga[c]], Sg[ga[c]]
            continue
        B, S = draw_AS(Y, X, Ag[ga[c]].copy() if kind == 3 else A, Vi, (nu - N - 1) * Sg[ga[c]] if kind == 3 else S0, nu)
        Ac[c], Sc[c] = B, S
        HH[c], HY[c] = X.T @ X, X.T @ Y
        Si[c] = inv(S)
        if kind == 3 and est:
            ga[c] = _pick(_lp(B, Si[c].copy(), Ag, Sg, Vi, nu))


def _run(kind, y, mis, Z, t0, t1, p, G, ga, est, M, W, hy, S, burn, thin, ag, at, asis, cb=None):
    """y: units x time x N, t0:t1 the periods of each unit. hy: eta, mu_S, lam, mu_m, s2_m, s_w, a_w, s_s, nu_s."""
    C, _, N = y.shape
    K = len(M)
    eta, mu, lam, mm, s2, sw, aw, ss, ns = hy
    y = y.copy()
    ga = ga.copy()
    any_ = mis.sum() > 0
    Ac, Sc, Si = np.zeros((C, K, N)), np.zeros((C, N, N)), np.zeros((C, N, N))
    Ag, Sg, Gi = np.zeros((G, K, N)), np.zeros((G, N, N)), np.zeros((G, N, N))
    v0, a0 = np.zeros((C, N)), np.zeros((C, N))
    Sgl = np.zeros((N, N))
    for c in range(C):
        for j in range(N):
            a0[c, j] = y[c, t0[c]:t1[c], j].mean()
            v0[c, j] = 4 * y[c, t0[c]:t1[c], j].var() + 1e-8
            Sc[c, j, j] = max(v0[c, j] / 8, 1e-8)
            Si[c, j, j] = 1 / Sc[c, j, j]
        Sgl += Sc[c] / C
    for g in range(G):
        Sg[g], Gi[g], Ag[g] = Sgl, np.linalg.inv(Sgl), M
    A, V = M.copy(), W.copy()
    nu, m, w, s, sc, pr = float(N + 5), mm, 1., 1., 0., 0.
    ng = G if kind in (2, 3) else 1
    oA, oS, oH = np.empty((S, C, K, N)), np.empty((S, C, N, N)), np.zeros((S, 4))
    oG, oQ, oV = np.zeros((S, ng, K, N)), np.zeros((S, ng, N, N)), np.zeros((S, K, K))
    oY, oa = np.zeros((S if any_ else 1, C, y.shape[1], N)), np.zeros((S, C), np.int64)
    HH, HY, g0 = np.zeros((C, K, K)), np.zeros((C, K, N)), np.zeros(max(C, G), np.int64)
    HG, YG = np.zeros((G, K, K)), np.zeros((G, K, N))
    acc = 0.
    n = burn + S * thin
    S00 = np.zeros((N, N))
    for it in range(n):
        if it > 0 and not asis:
            if kind == 0:
                V, w, B = _scale(Si, HH, HY, A.copy().reshape(1, K, N), g0, V, M, m, s, W, sw, aw, eta)
                A = B[0].copy()
            elif kind == 3:
                V, w, Ag = _scale(Si, HH, HY, Ag, ga, V, M, m, s, W, sw, aw, eta)
        if kind == 2 and not asis:
            for g in range(G):
                x1, x2, x3, x4 = _pool(y, Z, t0, t1, p, g, ga, K)
                HG[g], YG[g] = x1, x2
                Gi[g] = inv(Sg[g])
            V, w, B = _scale(Gi, HG, YG, A.copy().reshape(1, K, N), g0, V, M, m, s, W, sw, aw, eta)
            A = B[0].copy()
        Vi = inv(V)
        if kind == 2:
            _group(y, Z, t0, t1, p, G, ga, A, Vi, (nu - N - 1) * Sgl, nu, Ag, Sg)
        _units(kind, y, mis, Z, t0, t1, p, ga, est and it > 0, A, Vi, S00 if kind == 1 else (nu - N - 1) * Sgl, 0. if kind == 1 else nu, Ag, Sg, Ac, Sc, Si, HH, HY, a0, v0)
        if kind == 1:
            A, s = _jaro(Ac, Si, V, W, ss, ns)
            V = s * W
        elif kind == 3:
            a1, a2, a3 = _nug(ga, Sg, Sc, Si)
            nu, sc, pr = mh_nu(nu, sc, C, N, a1, a2, a3, lam, it, ag, at)
            V, m, w, s = _gprior(Ac, Si, ga, Ag, Sg, nu, s, m, w, M, W, hy, asis)
        else:
            if kind == 2:
                for g in range(G):
                    Gi[g] = inv(Sg[g])
            U, X1, X2 = (Ag, Sg, Gi) if kind == 2 else (Ac, Sc, Si)
            a1, a3 = _stat(X1, X2, Sgl)
            nu, sc, pr = mh_nu(nu, sc, len(X1), N, a1, ld(Sgl), a3, lam, it, ag, at)
            Sgl = draw_S(X2, nu, s, mu)
            A, V, w = draw_AV(U, X2, s, m, w, M, W, eta, 0. if asis else sw, aw)
            Vi = inv(V)
            m = draw_m(A, Vi, s, M, mm, s2, w if asis else 1.)
            if asis:
                w = draw_w(Vi, W, sw, aw, eta, asis)
            s = draw_s(A, Vi, Sgl, m, M, ss, ns, mu)
        if it >= burn:
            acc += pr / (n - burn)
            if (it - burn) % thin == thin - 1:
                j = (it - burn) // thin
                oA[j], oS[j], oV[j], oa[j] = Ac, Sc, V, ga
                if any_:
                    oY[j] = y
                oH[j, 0], oH[j, 1], oH[j, 2], oH[j, 3] = nu, m, w, s
                if kind == 2 or kind == 3:
                    oG[j], oQ[j] = Ag, Sg
                else:
                    oG[j, 0], oQ[j, 0] = A, Sgl
        if cb and it % 10 == 9:
            cb((it + 1) / n)
    return oA, oS, oH, oG, oQ, oV, oY, oa, acc


KIND = dict(panel=0, jaro=1, group=2, gprior=3)


def hyper(kind, N, K, **k):
    """Default prior values. eta = max(N + 1, K) gives a proper posterior of the K x K matrix V at every lag order."""
    if kind == "jaro":
        d = dict(eta=0., mu_S=0., lam=1., mu_m=0., s2_m=1., s_w=1., a_w=1., s_s=.001, nu_s=.001)
    else:
        d = dict(eta=max(N + 1., K), mu_S=N + 1., lam=72., mu_m=1., s2_m=1., s_w=1., a_w=1., s_s=1., nu_s=3.)
    return d | k


class HP:
    """Y: list of T_c x N arrays (NaN = missing). Z: list of exogenous arrays or None. first: 'own' conditions on the first p periods of each unit; 'mean' puts p unknown periods before them (bpvars).
    scale: standardizes each variable with its pooled mean and s.d. inside the sampler (the priors are not scale free); results are in the units of the data.
    asis: another parametrization of the draws of w, m and nu (kind 'panel'), used only in the tests."""

    def __init__(self, Y, p=1, kind="panel", Z=None, stationary=None, G=1, groups=None, pooled=False, first="own", draws=2000, burn=1000, thin=1, seed=1, target=.44, rate=.6, prior=None, asis=False, scale=False, cb=None):
        C, N = len(Y), Y[0].shape[1]
        self.C, self.N, self.p, self.kind = C, N, p, kind
        self.loc, self.sc = np.zeros(N), np.ones(N)
        if scale:
            q = np.vstack(Y)
            self.loc, self.sc = np.nanmean(q, 0), np.nanstd(q, 0)
            if (self.sc <= 0).any():
                raise ModelError("A variable is constant.")
            Y = [(y - self.loc) / self.sc for y in Y]
        if first == "mean":
            Y = [np.vstack([np.tile(np.nanmean(y, 0), (p, 1)), y]) for y in Y]
            Z = None if Z is None else [np.vstack([np.zeros((p, z.shape[1])), z]) for z in Z]
        d = 0 if Z is None else Z[0].shape[1]
        self.K = K = N * p + 1 + d
        T = max(map(len, Y))
        y, z, t0, t1 = np.zeros((C, T, N)), np.ones((C, T, 1 + d)), np.zeros(C, int), np.zeros(C, int)
        ms = np.zeros((C, T, N), np.int64)
        for c, a in enumerate(Y):
            t0[c], t1[c] = T - len(a), T
            if len(a) - p < 2 or (np.isfinite(a).sum(0) < 3).any():
                raise ModelError("Some unit has fewer than three observations of a variable.")
            b = np.isfinite(a)
            ms[c, t0[c]:] = ~b
            if first == "mean":
                ms[c, t0[c]:t0[c] + p] = 1                 # drawn with the other missing values
            y[c, t0[c]:] = np.where(b, a, np.nanmean(a, 0))
            if d:
                z[c, t0[c]:, 1:] = Z[c]
        self.y, self.mis, self.z, self.t0, self.t1, self.T, self.d = y, ms, z, t0, t1, T, d
        M = np.zeros((K, N))
        M[:N] = np.diag(np.where(np.zeros(N, bool) if stationary is None else stationary, 0., 1.))
        if pooled:
            XX, XY = 0, 0
            for c in range(C):
                x, yy = design(y[c, t0[c]:], z[c, t0[c]:], p), y[c, t0[c] + p:]
                k = ~ms[c, t0[c] + p:].any(1)
                XX, XY = XX + x[k].T @ x[k], XY + x[k].T @ yy[k]
            M = np.linalg.solve(XX, XY)
        if kind == "jaro":
            M = np.zeros((K, N))
        self.M, self.W = M, np.diag(np.r_[np.repeat(np.arange(1, p + 1.) ** 2, N), np.full(1 + d, 10.)])
        h = hyper(kind, N, K, **(prior or {}))
        if asis:
            h["lam"] = 1 / h["lam"]
        self.prior = h
        est = kind in ("group", "gprior") and groups is None
        ga = np.arange(C) % G if groups is None else np.asarray(groups, int)
        self.G = G = int(ga.max()) + 1 if groups is not None else G
        a = KIND[kind], y, ms, z, t0, t1, p, G, ga, est, M, self.W, tuple(float(h[k]) for k in ("eta", "mu_S", "lam", "mu_m", "s2_m", "s_w", "a_w", "s_s", "nu_s")), draws, burn, thin, target, rate, asis
        seed_(seed)
        self.est = est
        r = _run(*a, cb)
        self.A, self.S, self.H, self.Ag, self.Sg, self.V, Yd, self.ga, self.acc = r
        self.Y = Yd if ms.any() else None
        if scale:                                          # back to the units of the data
            for q in (self.A, self.Ag):
                q *= self.sc
                q[..., :N * p, :] /= np.tile(self.sc, p)[:, None]
                q[..., N * p, :] += self.loc - np.einsum("k,...kn->...n", np.tile(self.loc, p), q[..., :N * p, :])
            for q in (self.S, self.Sg):
                q *= np.outer(self.sc, self.sc)
            self.y = self.y * self.sc + self.loc
            if self.Y is not None:
                self.Y = self.Y * self.sc + self.loc
        if not np.isfinite(self.A).all():
            raise ModelError("The sampler did not stay finite. Rescale the variables or use fewer lags.")

    def last(self, j):
        y = self.y if self.Y is None else self.Y[j]
        return y[:, self.T - self.p:]

    def forecast(self, H, Zf=None, cond=None, lb=None, ub=None, seed=1):
        """Draws x units x steps x N; predictive means and covariances of each draw (for log scores)."""
        N = self.N
        lb = np.full(N, -np.inf) if lb is None else np.asarray(lb, float)
        ub = np.full(N, np.inf) if ub is None else np.asarray(ub, float)
        Z = np.ones((self.C, H, 1 + self.d))
        if self.d:
            Z[:, :, 1:] = Zf
        cond = np.full((self.C, H, N), np.nan) if cond is None else cond
        L = np.array([self.last(j) for j in range(len(self.A))]) if self.Y is not None else self.last(0)[None]
        return _fcast(self.A, self.S, L, Z, cond, lb, ub, self.p, seed)

    def irf(self, H, glob=False, chol=True):
        """Draws x units x response x shock x step."""
        A, S = (self.Ag, self.Sg) if glob else (self.A, self.S)
        return _irf(A.reshape(-1, self.K, self.N), S.reshape(-1, self.N, self.N), self.p, H).reshape(A.shape[:2] + (self.N, self.N, H + 1))


@njit(cache=True)
def _phi(x):
    return .5 * math.erfc(-x / math.sqrt(2))


@njit(cache=True)
def _tn(m, s, a, b):
    """Univariate truncated normal."""
    a, b = (a - m) / s, (b - m) / s
    if a > 0 and (b == np.inf or a > 4):                  # one-sided tail, Robert (1995)
        l = (a + math.sqrt(a * a + 4)) / 2
        for _ in range(10000):
            z = a - math.log(1 - np.random.random()) / l
            if z <= b and np.random.random() <= math.exp(-.5 * (z - l) ** 2):
                return m + s * z
        return m + s * a
    if b < 0 and (a == -np.inf or b < -4):
        return m - _tn(0., 1., -b, -a) * s
    for _ in range(100000):
        z = np.random.standard_normal()
        if a <= z <= b:
            return m + s * z
        if b - a < 1:
            z = a + (b - a) * np.random.random()
            k = 0. if a < 0 < b else min(a * a, b * b)
            if np.random.random() <= math.exp(.5 * (k - z * z)):
                return m + s * z
    return m + s * min(max(0., a), b)


@njit(cache=True)
def mvtn(mu, S, lb, ub):
    """Multivariate normal in a box: rejection, then a Gibbs sampler started inside the box."""
    n = len(mu)
    L = np.linalg.cholesky(S)
    x = mu + L @ nrm(n, 1)[:, 0]
    fin = False
    for j in range(n):
        fin = fin or lb[j] > -np.inf or ub[j] < np.inf
    if not fin:
        return x
    for _ in range(50):
        ok = True
        for j in range(n):
            ok = ok and lb[j] <= x[j] <= ub[j]
        if ok:
            return x
        x = mu + L @ nrm(n, 1)[:, 0]
    P = np.linalg.inv(S)
    for j in range(n):
        x[j] = min(max(mu[j], lb[j]), ub[j])
    for _ in range(40):
        for j in range(n):
            c = 0.
            for k in range(n):
                if k != j:
                    c += P[j, k] * (x[k] - mu[k])
            x[j] = _tn(mu[j] - c / P[j, j], 1 / math.sqrt(P[j, j]), lb[j], ub[j])
    return x


@njit(cache=True)
def mvc(x, mu, S, lb, ub):
    """Draw with the finite elements of x held fixed."""
    n = len(x)
    f = np.flatnonzero(~np.isnan(x))
    q = np.flatnonzero(np.isnan(x))
    o = x.copy()
    if len(q) == 0:
        return o
    if len(f) == 0:
        return mvtn(mu, S, lb, ub)
    Sff, Sqf, Sqq = np.empty((len(f), len(f))), np.empty((len(q), len(f))), np.empty((len(q), len(q)))
    d = np.empty(len(f))
    for a in range(len(f)):
        d[a] = x[f[a]] - mu[f[a]]
        for b in range(len(f)):
            Sff[a, b] = S[f[a], f[b]]
        for b in range(len(q)):
            Sqf[b, a] = S[q[b], f[a]]
    for a in range(len(q)):
        for b in range(len(q)):
            Sqq[a, b] = S[q[a], q[b]]
    B = np.linalg.solve(Sff, Sqf.T).T
    z = mvtn(mu[q] + B @ d, sym(Sqq - B @ Sqf.T), lb[q], ub[q])
    for a in range(len(q)):
        o[q[a]] = z[a]
    return o


@njit(cache=True)
def _fcast(A, S, L, Z, cond, lb, ub, p, seed):
    np.random.seed(seed)
    R, C, K, N = A.shape
    H = Z.shape[1]
    F, Mu, Cv = np.empty((R, C, H, N)), np.empty((R, C, H, N)), np.empty((R, C, H, N, N))
    x = np.empty(K)
    for r in range(R):
        for c in range(C):
            y = np.empty((p + H, N))
            y[:p] = L[r if len(L) > 1 else 0, c]
            At = A[r, c].T.copy()
            for h in range(H):
                for l in range(p):
                    for j in range(N):
                        x[l * N + j] = y[p + h - 1 - l, j]
                for j in range(Z.shape[2]):
                    x[p * N + j] = Z[c, h, j]
                m = At @ x
                Mu[r, c, h], Cv[r, c, h] = m, S[r, c]
                y[p + h] = mvc(cond[c, h], m, S[r, c], lb, ub)
            F[r, c] = y[p:]
    return F, Mu, Cv


@njit(cache=True)
def _irf(A, S, p, H):
    R, K, N = A.shape
    o = np.empty((R, N, N, H + 1))
    for r in range(R):
        X = np.zeros((H + 1, N, N))
        X[0] = np.linalg.cholesky(S[r])
        for h in range(1, H + 1):
            for l in range(min(p, h)):
                X[h] += A[r, l * N:(l + 1) * N].T.copy() @ X[h - 1 - l]
        for h in range(H + 1):
            o[r, :, :, h] = X[h]
    return o


def fevd(I):
    """Shares from responses (..., response, shock, step)."""
    v = (I ** 2).cumsum(-1)
    return v / v.sum(-2, keepdims=True)


def _lme(a, ax):
    m = np.nanmax(a, ax, keepdims=True)
    return np.squeeze(m, ax) + np.log(np.nanmean(np.exp(a - m), ax))


def _ldn(e, S):
    """Log density of normal errors: marginal of each variable, and joint. e: ... x N; S: ... x N x N."""
    v = np.einsum("...ii->...i", S)
    a = -.5 * (np.log(2 * np.pi * v) + e ** 2 / v)
    L = np.linalg.cholesky(S)
    z = np.linalg.solve(L, np.nan_to_num(e)[..., None])[..., 0]
    j = -.5 * e.shape[-1] * np.log(2 * np.pi) - np.log(np.einsum("...ii->...i", L)).sum(-1) - .5 * (z ** 2).sum(-1)
    return a, np.where(np.isfinite(e).all(-1), j, np.nan)


def poos(Y, Z, train, H, lb=None, ub=None, cb=None, every=1, **k):
    """Recursive pseudo-out-of-sample forecasts: errors and log predictive densities by origin, unit, step, variable."""
    T = min(map(len, Y))
    org = list(range(train, T - H + 1, every))
    if not org:
        raise ModelError("The first estimation sample and the horizon leave no period to evaluate. Use a shorter sample or horizon.")
    C, N = len(Y), Y[0].shape[1]
    E, D = np.full((len(org), C, H, N), np.nan), np.full((len(org), C, H, N + 1), np.nan)
    lens = [len(y) - T for y in Y]
    for i, o in enumerate(org):
        m = HP([y[:q + o] for y, q in zip(Y, lens)], Z=None if Z is None else [z[:q + o] for z, q in zip(Z, lens)], cb=(lambda x: cb((i + x) / len(org))) if cb else None, **k)
        ac = np.array([y[q + o:q + o + H] for y, q in zip(Y, lens)])
        F, Mu, Cv = m.forecast(H, None if Z is None else np.array([z[q + o:q + o + H] for z, q in zip(Z, lens)]), None, lb, ub)
        E[i] = ac - F.mean(0)
        a, j = _ldn(ac[None] - Mu, Cv)
        with np.errstate(all="ignore"):
            D[i] = _lme(np.concatenate([a, j[..., None]], -1), 0)
    return dict(origins=np.array(org) - 1, E=E, D=D)


def scores(z):
    """RMSFE, MAFE and log scores by unit (last row: all units), step and variable (last: all variables)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = np.sqrt(np.nanmean(z["E"] ** 2, 0))
        a = np.nanmean(abs(z["E"]), 0)
        q = lambda x, ax: np.sqrt(np.nanmean(x ** 2, ax, keepdims=True))
        r = np.concatenate([r, q(r, -1)], -1)
        a = np.concatenate([a, np.nanmean(a, -1, keepdims=True)], -1)
        l = np.nanmean(z["D"], 0)
        return dict(RMSFE=np.concatenate([r, q(r, 0)]), MAFE=np.concatenate([a, np.nanmean(a, 0, keepdims=True)]), LPS=np.concatenate([l, np.nanmean(l, 0, keepdims=True)]))
