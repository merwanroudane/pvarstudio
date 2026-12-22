"""Bayesian panel VARs: Gilhooly, Weale and Wieladek (2012) and Koop and Korobilis (2016).

Python version of the Stata package xtpsvarcsd by Dr Merwan Roudane.
"""
import numpy as np
from . import nbx as nb
from .nbx import jit, ca
from .core import ModelError, reg, ols, blk, eqc, irfkey, cd_test, puy, maxroot, syminv


def arvar(Y, p):
    out = np.empty(Y.shape[1])
    for j in range(Y.shape[1]):
        r = p
        y, Z, _ = reg(Y[:, [j]], r, 1)
        while r > 1 and len(y) < r + 3:
            r -= 1
            y, Z, _ = reg(Y[:, [j]], r, 1)
        s = ols(y, Z, 1)[2][0, 0] if len(y) > Z.shape[1] else np.nan
        out[j] = s if np.isfinite(s) and s > 0 else y.var(ddof=1)
    return out


def check_draws(draws, burn, thin):
    if draws < 10 or burn < 0 or thin < 1 or draws // thin < 10:
        raise ModelError("Keep at least 10 draws after thinning.")


# ------------------------------------------------- hierarchical model with factors
@jit
def _hident(S, A, typ):
    K = A.shape[0]
    if typ == 1:
        return nb.chol(S)
    R1 = np.eye(K)
    for j in range(A.shape[1] // K):
        R1 -= A[:, j * K:(j + 1) * K]
    R = np.linalg.inv(R1)
    if typ == 2:
        return R1 @ nb.chol(R @ S @ R.T)
    h = K // 2
    C0 = np.zeros((K, K))
    for x in range(h):
        C0[x] = R[x] / R[x, x]
        C0[h + x, x] = 1.0
    B = ca(C0[:h]) @ S
    C0[h:, h:] = -(np.linalg.inv(ca(B[:, h:])) @ ca(B[:, :h])).T
    Bi = np.linalg.inv(C0)
    V = C0 @ S @ C0.T
    for j in range(K):
        Bi[:, j] *= np.sqrt(V[j, j])
    return Bi


@jit
def _hd(HD, A, B, y, U, F, d, eqf, p, t0):
    """Adds one draw of the historical decomposition; HD: T x K x (3+K)."""
    T, K = y.shape
    eps = U @ np.linalg.inv(B).T
    for s in range(K + 1):
        P = np.zeros((T, K))
        if s == 0:
            for r in range(len(eqf)):
                P[:, eqf[r]] += F[:, r] * d[r]
        else:
            for t in range(T):
                P[t] = eps[t, s - 1] * B[:, s - 1]
        C = np.zeros((T, K))
        for t in range(t0, T):
            C[t] = P[t]
            for l in range(1, p + 1):
                if t - l >= 0:
                    for n in range(K):
                        for j in range(K):
                            C[t, n] += A[n, (l - 1) * K + j] * C[t - l, j]
        HD[:, :, 2 + s] += C
        HD[:, :, 1] -= C
    HD[:, :, 0] += y
    HD[:, :, 1] += y


@jit
def _hbayes(y, X, n, Li, Si, eqf, p, det, draws, burn, thin, s0, v0, ident, H, cum, hd, t0, pool, S0, d0, seed, prog):
    np.random.seed(seed)
    C, Tm, K = y.shape
    kk = K * p
    nF = len(eqf)
    nk = draws // thin
    m = K * K * (H + 1)
    B = np.zeros((C, kk * K))
    bb = np.zeros(kk * K)
    lam = 1e-10 if pool else .1
    F = np.random.standard_normal((Tm, max(nF, 1)))
    D = np.full((max(nF, 1), C), .1 if nF else 0.0)
    XX = np.empty((C, kk, kk))
    for c in range(C):
        Xc = ca(X[c, :n[c]])
        XX[c] = Xc.T @ Xc
    U = y.copy()
    Bd, Ld = np.empty((nk, kk * K)), np.empty(nk)
    Sd, Mn, Bsq = np.zeros((C, K, K)), np.zeros((C, kk * K)), np.zeros((C, kk * K))
    Dd, Fm = np.zeros((max(nF, 1), C)), np.zeros((Tm, max(nF, 1)))
    Rm, UM, rt = np.full((nk, m), np.nan), np.empty((nk, C, m)), np.empty((nk, C))
    HD = np.zeros((C, Tm, K, 3 + K)) if hd else np.zeros((1, 1, 1, 1))
    g = 0
    w = Li.sum(0)
    for it in range(1, burn + draws + 1):
        for c in range(C):
            nc = n[c]
            E = y[c, :nc].copy()
            for r in range(nF):
                E[:, eqf[r]] -= F[:, r] * D[r, c]
            wc = Li[c] / lam
            Q = nb.kron(Si[c], XX[c])
            for i in range(kk * K):
                Q[i, i] += wc[i]
            Xc = ca(X[c, :nc])
            b = nb.ndraw(Q, ca((Xc.T @ E @ Si[c]).T).ravel() + wc * bb)
            B[c] = b
            Uc = E - Xc @ b.reshape(K, kk).T
            U[c, :nc] = Uc
            Su = Uc.T @ Uc + S0[c]
            v = np.linalg.det(Su)
            for i in range(K):
                v /= Su[i, i]
            if not v > 1e-9:
                prog[1] = c + 1
                return Bd, Ld, Mn, Bsq, Sd, Dd, Fm, Rm, UM, rt, HD
            Si[c] = nb.wish(Su, n[c] - det + d0)
        for i in range(kk * K):
            bb[i] = (Li[:, i] * B[:, i]).sum() / w[i] + np.random.standard_normal() * np.sqrt(lam / w[i])
        if not pool:
            s = s0 + (Li * (B - bb) ** 2).sum()
            lam = 1 / np.random.gamma((C * kk * K + v0) / 2, 2 / s)
        for r in range(nF):
            e = eqf[r]
            pr = 1.0
            num = np.zeros(Tm)
            for c in range(C):
                U[c, :, e] += F[:, r] * D[r, c]
                pr += D[r, c] ** 2 * Si[c, e, e]
                num += D[r, c] * (U[c] @ ca(Si[c, :, e]))
            f = num / pr + np.random.standard_normal(Tm) / np.sqrt(pr)
            k = 0
            for i in range(r):
                k += eqf[i] == e
            s = (f * f).sum()
            for c in range(C):
                D[r, c] = 0.0
                if c >= k:
                    pr = s * Si[c, e, e]
                    D[r, c] = (f * (U[c] @ ca(Si[c, :, e]))).sum() / pr + np.random.standard_normal() / np.sqrt(pr)
                U[c, :, e] -= f * D[r, c]
            F[:, r] = f
            if D[r, k] < 0:
                F[:, r] = -f
                D[r] = -D[r]
        prog[0] = it
        if it > burn and (it - burn) % thin == 0 and g < nk:
            Bd[g] = bb
            Ld[g] = lam
            Mn += B
            Bsq += B ** 2
            if nF:
                Dd += D
                Fm += F
            Im = np.zeros(m)
            wi = 0
            for c in range(C):
                A = B[c].copy().reshape(K, kk)
                S = nb.sinv(Si[c])
                Sd[c] += S
                rt[g, c] = nb.maxroot(A)
                S2 = _hident(S, A, ident)
                O = nb.irf(A, S2, H, cum)
                UM[g, c] = O
                if np.isfinite(O).all():
                    Im += O
                    wi += 1
                if hd:
                    _hd(HD[c, :n[c]], A, S2, ca(y[c, :n[c]]), ca(U[c, :n[c]]), F, D[:, c], eqf, p, t0[c])
            if wi:
                Rm[g] = Im / wi
            g += 1
    return Bd, Ld, Mn / g, Bsq / g, Sd / g, Dd / g, Fm / g, Rm, UM, rt, HD / g


def hbayes(Y, ids, tt, K, p=1, det=1, factors=1, draws=5000, burn=2500, thin=5, prior=(0, -1), pooled=False,
           ident="short", H=20, cum=None, level=68, hd=False, hdstart=None, sigprior="auto", seed=1, cb=None):
    check_draws(draws, burn, thin)
    C, T, kk = len(ids), len(Y) - p, K * p
    if sigprior == "auto":
        sigprior = "weak" if np.sum(factors) else "diffuse"
    nfq = np.broadcast_to(np.asarray(factors, int), (K,))
    if ident == "mixed" and K % 2:
        raise ModelError("The mixed scheme needs an even number of variables.")
    if np.isnan(Y).any() and nfq.sum() > 0:
        raise ModelError("Common factors require a balanced panel without gaps; set the factors to 0.")
    if nfq.max() > C:
        raise ModelError("More factors than units.")
    eqf = np.repeat(np.arange(K), nfq).astype(np.int64)
    y, X = np.zeros((C, T, K)), np.zeros((C, T, kk))
    n, Li, Si, TX = np.empty(C, np.int64), np.empty((C, kk * K)), np.empty((C, K, K)), []
    for c in range(C):
        O, Z, tix = reg(blk(Y, c, K), p, 0)
        if len(O) < K + det + 1:
            raise ModelError(f"Unit {ids[c]} has too few observations.")
        if det:
            D = np.ones((len(O), 1)) if det == 1 else np.column_stack([np.ones(len(O)), tix + 1.0])
            H1 = D @ np.linalg.pinv(D)
            O, Z = O - H1 @ O, Z - H1 @ Z
        n[c] = len(O)
        y[c, :n[c]], X[c, :n[c]] = O, Z
        TX.append(tix)
        s2 = arvar(blk(Y, c, K), p)
        Li[c] = (np.tile(s2, p)[None, :] / s2[:, None]).ravel()
        Si[c] = np.diag(1 / s2)
    t0 = np.array([0 if hdstart is None else int((tt[x] <= hdstart).sum()) for x in TX], np.int64)
    cu = np.zeros(K, np.int64) if cum is None else np.asarray(cum, np.int64)
    a = (y, X, n, Li, Si, eqf, p, det, draws, burn, thin, float(prior[0]), float(prior[1]),
         {"short": 1, "long": 2, "mixed": 3}[ident], H, cu, hd, t0, pooled,
         np.array([np.linalg.inv(x) for x in Si]) * (sigprior == "weak"), K + 2 if sigprior == "weak" else 0, seed)
    info = np.zeros(2, np.int64)
    Bd, Ld, Mn, Bsq, Sd, Lo, Fm, Rm, UM, rt, HD = nb.run(_hbayes, a, draws + burn, cb, info)
    if info[1]:
        raise ModelError(f"The residual covariance matrix of unit {ids[info[1] - 1]} became singular at draw {info[0] + 1}. "
                         "With common factors, the diffuse prior does not rule this out when the "
                         "sample is short or a unit follows a factor very closely. Choose the weakly informative prior "
                         "for the residual covariance, use fewer factors, or drop that unit.")
    Rm = Rm[np.isfinite(Rm).all(1)]
    key = irfkey(K, K, H)
    s = nb.summ(Rm, level)
    nF = len(eqf)
    out = dict(b=nb.summ(Bd, level), V=np.cov(Bd.T).reshape(kk * K, kk * K), lam=nb.summ(Ld[:, None], level)[0], chain=Ld[:, None],
               diag=nb.diag(Ld)[None], b_units=Mn, sd_units=np.sqrt(np.maximum(Bsq - Mn ** 2, 0)), Sigma_units=Sd,
               roots=np.median(rt, 0), irf=np.column_stack([key, s[:, [2, 3, 4, 0, 1]]]),
               irf_units=np.nanmedian(UM, 0), nF=nF, kept=len(Ld), Tbar=n.mean())
    if nF:
        out.update(factors=Fm, ftime=tt[p:], loadings=Lo.T, factoreq=eqf)
    if hd:
        rows = [np.column_stack([np.full(n[c], ids[c]), tt[TX[c]], np.full(n[c], e), HD[c, :n[c], e]])
                for c in range(C) for e in range(K)]
        out["hd"] = np.vstack(rows)
        ss = np.array([(out["hd"][out["hd"][:, 2] == e][:, 5:] ** 2).sum(0) for e in range(K)])
        out["hdshare"] = ss / ss.sum(1, keepdims=True)
    if not np.isnan(Y).any():
        G, E = np.empty((T, C * K)), np.empty((T, C * K))
        for c in range(C):
            u = y[c] - X[c] @ Mn[c].reshape(K, kk).T
            G[:, c * K:(c + 1) * K] = u
            u = u.copy()
            for r in range(nF):
                u[:, eqf[r]] -= Fm[:, r] * Lo[r, c]
            E[:, c * K:(c + 1) * K] = u
        out["cd"] = np.array([np.r_[cd_test(G[:, eqc(e, K, C)]), cd_test(E[:, eqc(e, K, C)]),
                                    puy(G[:, eqc(e, K, C)], Y, K, p, det), puy(E[:, eqc(e, K, C)], Y, K, p, det)] for e in range(K)])
    return out


# ------------------------------------------------- Koop and Korobilis (2016), S4
@jit
def _p1(l1, l0):
    d = l0 - l1
    if d > 700:
        return 0.0
    if d < -700:
        return 1.0
    return 1 / (1 + np.exp(d))


@jit
def _beta(a, b):
    x, y = np.random.gamma(a, 1.0), np.random.gamma(b, 1.0)
    return min(max(x / (x + y), 1e-6), 1 - 1e-6)


@jit
def _bml(S, s, v):
    A = S.copy()
    n = len(s)
    for i in range(n):
        A[i, i] += 1 / v
    L = nb.chol(A)
    z = nb.lsolve(L, s)
    return -.5 * n * np.log(v) - np.log(np.diag(L)).sum() + .5 * (z * z).sum()


@jit
def _wml(G, m, w, w1):
    d = w1 - w
    A = np.eye(G.shape[0]) + d * G
    return .5 * G.shape[0] * np.log(w1) - .5 * np.linalg.slogdet(A)[1] - .5 * d * (m * np.linalg.solve(A, m)).sum()


@jit
def _s4(y, Z, G, det, p, mDI, mSI, mCSH, hyp, draws, burn, thin, H, sd, paper, shk, st, ni, seed, prog):
    np.random.seed(seed)
    T, M = y.shape
    N = M // G
    k = Z.shape[1]
    cD, cC, cS, tD, tC, tS, ph, k22, r1, r2 = hyp
    nc = G * G * p
    ix = np.empty((N, N, nc), np.int64)
    for i in range(N):
        for j in range(N):
            r = 0
            for e in range(G):
                for l in range(p):
                    for g in range(G):
                        ix[i, j, r] = (i * G + e) * k + det + l * M + j * G + g
                        r += 1
    dg = np.empty(N * nc, np.int64)
    for i in range(N):
        dg[i * nc:(i + 1) * nc] = ix[i, i]
    ZZ, ZY = Z.T @ Z, Z.T @ y
    gD = np.full((N, N), 0 if mDI == 2 else 1)
    gC = np.full((N, N), 0 if mCSH == 2 else 1)
    gS = np.full((N, N), 0 if mSI == 2 else 1)
    vD, vC, vS = np.ones((N, N)), np.ones((N, N)), np.ones((N, N))
    pi1 = pi2 = pi3 = .5
    B = np.linalg.solve(ZZ + np.eye(k) * (1e-6 if T > k + 5 else .1 * T), ZY)
    E = y - Z @ B
    Psi = np.diag(np.sqrt(T / np.diag(E.T @ E)))
    nk = draws // thin
    kM = k * M
    Am, A2 = np.zeros(kM), np.zeros(kM)
    Sm = np.zeros((M, M))
    DI, SI, CSH = np.zeros((N, N)), np.zeros((N, N)), np.zeros((N, N))
    Dbar = 0.0
    Rd = np.empty((ni, M * (G if shk > 0 else M) * (H + 1)))
    Dl = np.zeros((nk, 4))
    zero = np.zeros(M, np.int64)
    gk = 0
    for it in range(1, burn + draws + 1):
        Si = Psi @ Psi.T
        Q0 = nb.kron(Si, ZZ)
        Q = Q0.copy()
        b = ca((ZY @ Si).T).ravel()
        for i in range(N):
            for j in range(N):
                if i != j:
                    w = 1 / (vD[i, j] * (1 if gD[i, j] else cD))
                    for x in ix[i, j]:
                        Q[x, x] += w
        if mCSH > 0:
            for i in range(N - 1):
                for j in range(i + 1, N):
                    w = 1 / (vC[i, j] * (1 if gC[i, j] else cC))
                    for e in range(nc):
                        x, s_ = ix[i, i, e], ix[j, j, e]
                        Q[x, x] += w
                        Q[s_, s_] += w
                        if not paper:
                            Q[x, s_] -= w
                            Q[s_, x] -= w
        if paper and mCSH > 0:
            W = np.linalg.cholesky(Q)
            a = nb.ltsolve(W, nb.lsolve(W, b))
            for i in range(N - 2, -1, -1):
                for j in range(N - 1, i, -1):
                    if gC[i, j] == 0:
                        for e in range(nc):
                            a[ix[i, i, e]] = a[ix[j, j, e]]
            a = a + nb.ltsolve(W, np.random.standard_normal(kM))
        else:
            a = nb.ndraw(Q, b)
        # dynamic interdependencies
        c0 = n = 0
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                x = ix[i, j]
                v = vD[i, j]
                if mDI == 1 and not paper:
                    S = np.empty((nc, nc))
                    s = np.empty(nc)
                    for r in range(nc):
                        s[r] = b[x[r]] - (Q0[x[r]] * a).sum()
                        for c in range(nc):
                            S[r, c] = Q0[x[r], x[c]]
                            s[r] += S[r, c] * a[x[c]]
                    gD[i, j] = np.random.random() < _p1(np.log(pi1) + _bml(S, s, v), np.log(1 - pi1) + _bml(S, s, v * cD))
                    for r in range(nc):
                        S[r, r] += 1 / (v * (1 if gD[i, j] else cD))
                    z = nb.ndraw(S, s)
                    for r in range(nc):
                        a[x[r]] = z[r]
                    c0 += gD[i, j]
                    n += 1
                ss = 0.0
                for r in x:
                    ss += a[r] ** 2
                if mDI == 1 and paper:
                    gD[i, j] = np.random.random() < _p1(np.log(pi1) - .5 * ss / v,
                                                        np.log(1 - pi1) - .5 * nc * np.log(cD) - .5 * ss / (v * cD))
                    c0 += gD[i, j]
                    n += 1
                vD[i, j] = nb.igam(tD / 2 + nc / 2, tD / 2 + .5 * ss / (1 if gD[i, j] else cD))
        if mDI == 1:
            pi1 = _beta(1. + c0, ph + n - c0)
        # cross-section homogeneity
        if mCSH > 0:
            c0 = n = 0
            if mCSH == 1 and not paper:
                nd = N * nc
                S = np.empty((nd, nd))
                s = np.empty(nd)
                for r in range(nd):
                    s[r] = b[dg[r]] - (Q0[dg[r]] * a).sum()
                    for c in range(nd):
                        S[r, c] = Q0[dg[r], dg[c]]
                        s[r] += S[r, c] * a[dg[c]]
                for i in range(N - 1):
                    for j in range(i + 1, N):
                        w = 1 / (vC[i, j] * (1 if gC[i, j] else cC))
                        for e in range(nc):
                            S[i * nc + e, i * nc + e] += w
                            S[j * nc + e, j * nc + e] += w
                            S[i * nc + e, j * nc + e] -= w
                            S[j * nc + e, i * nc + e] -= w
                S = nb.sinv(S)
                for i in range(N - 1):
                    for j in range(i + 1, N):
                        v = vC[i, j]
                        R = S[:, i * nc:(i + 1) * nc] - S[:, j * nc:(j + 1) * nc]
                        W = R[i * nc:(i + 1) * nc] - R[j * nc:(j + 1) * nc]
                        x_ = ca(R.T) @ s
                        w = 1 / (v * (1 if gC[i, j] else cC))
                        e1 = np.random.random() < _p1(np.log(pi2) + _wml(W, x_, w, 1 / v),
                                                      np.log(1 - pi2) + _wml(W, x_, w, 1 / (v * cC)))
                        if e1 != (gC[i, j] == 1):
                            dq = 1 / (v * (1 if e1 else cC)) - w
                            S = S - dq * ca(R) @ np.linalg.inv(np.eye(nc) + dq * W) @ ca(R.T)
                            S = .5 * (S + S.T)
                            gC[i, j] = 1 if e1 else 0
                        c0 += gC[i, j]
                        n += 1
                z = S @ s + nb.chol(S) @ np.random.standard_normal(nd)
                for r in range(nd):
                    a[dg[r]] = z[r]
            for i in range(N - 1):
                for j in range(i + 1, N):
                    ss = 0.0
                    for e in range(nc):
                        ss += (a[ix[i, i, e]] - a[ix[j, j, e]]) ** 2
                    if mCSH == 1 and paper:
                        v = vC[i, j]
                        gC[i, j] = np.random.random() < _p1(np.log(pi2) - .5 * ss / v,
                                                            np.log(1 - pi2) - .5 * nc * np.log(cC) - .5 * ss / (v * cC))
                        c0 += gC[i, j]
                        n += 1
                    vC[i, j] = nb.igam(tC / 2 + nc / 2, tC / 2 + .5 * ss / (1 if gC[i, j] else cC))
            if mCSH == 1:
                pi2 = _beta(1. + c0, ph + n - c0)
        B = ca(a.copy().reshape(M, k).T)
        # inverse error covariance = Psi Psi', Psi upper triangular
        E = y - Z @ B
        S = E.T @ E
        Psi[0, 0] = np.sqrt(np.random.gamma(r1 + T / 2, 1 / (r2 + .5 * S[0, 0])))
        for jj in range(1, M):
            i = jj // G
            Q = S[:jj, :jj].copy()
            for e in range(jj):
                j = e // G
                Q[e, e] += 1 / (vS[j, i] * (1 if gS[j, i] else cS)) if j != i else 1 / k22
            W = nb.chol(Q)
            x_ = nb.lsolve(W, S[:jj, jj].copy())
            Psi[jj, jj] = np.sqrt(np.random.gamma(r1 + T / 2, 1 / (r2 + .5 * max(S[jj, jj] - (x_ * x_).sum(), 1e-12))))
            Psi[:jj, jj] = nb.ltsolve(W, np.random.standard_normal(jj) - Psi[jj, jj] * x_)
        # static interdependencies
        c0 = n = 0
        for i in range(N - 1):
            for j in range(i + 1, N):
                v = vS[i, j]
                if mSI == 1 and not paper:
                    i0 = i * G
                    W = S[i0:i0 + G, i0:i0 + G].copy()
                    m1 = m0 = 0.0
                    LX = np.empty((G, G))
                    for e in range(G):
                        jj = j * G + e
                        for r in range(G):
                            z1 = -Psi[jj, jj] * S[i0 + r, jj]
                            for c in range(jj):
                                z1 -= S[i0 + r, c] * Psi[c, jj]
                            for c in range(G):
                                z1 += W[r, c] * Psi[i0 + c, jj]
                            LX[r, e] = z1
                        m1 += _bml(W, LX[:, e].copy(), v)
                        m0 += _bml(W, LX[:, e].copy(), v * cS)
                    gS[i, j] = np.random.random() < _p1(np.log(pi3) + m1, np.log(1 - pi3) + m0)
                    for r in range(G):
                        W[r, r] += 1 / (v * (1 if gS[i, j] else cS))
                    for e in range(G):
                        Psi[i0:i0 + G, j * G + e] = nb.ndraw(W, LX[:, e].copy())
                    c0 += gS[i, j]
                    n += 1
                ss = (Psi[i * G:(i + 1) * G, j * G:(j + 1) * G] ** 2).sum()
                if mSI == 1 and paper:
                    gS[i, j] = np.random.random() < _p1(np.log(pi3) - .5 * ss / v,
                                                        np.log(1 - pi3) - .5 * G * G * np.log(cS) - .5 * ss / (v * cS))
                    c0 += gS[i, j]
                    n += 1
                vS[i, j] = nb.igam(tS / 2 + G * G / 2, tS / 2 + .5 * ss / (1 if gS[i, j] else cS))
        if mSI == 1:
            pi3 = _beta(1. + c0, ph + n - c0)
        prog[0] = it
        if it > burn and (it - burn) % thin == 0 and gk < nk:
            Am += a
            A2 += a ** 2
            O = nb.sinv(Psi @ Psi.T)
            Sm += O
            DI += gD == 0
            CSH += gC == 0
            SI += gS == 0
            dev = T * M * np.log(2 * np.pi) - 2 * T * np.log(np.diag(Psi)).sum() + ((E @ Psi) ** 2).sum()
            Dbar += dev
            Dl[gk, 0] = dev
            for i in range(N):
                for j in range(N):
                    if i != j:
                        Dl[gk, 1] += gD[i, j] == 0
                    if i < j:
                        Dl[gk, 2] += gC[i, j] == 0
                        Dl[gk, 3] += gS[i, j] == 0
            gk += 1
            if gk % st == 0 and gk // st <= ni:
                As = ca(B[det:].T).copy()
                for r in range(M):
                    for c in range(M * p):
                        As[r, c] *= sd[r] / sd[c % M]
                L = nb.chol(np.outer(sd, sd) * O)
                if shk > 0:
                    L = L[:, (shk - 1) * G:shk * G].copy()
                Rd[gk // st - 1] = nb.irf(As, L, H, zero)
    return Am / gk, A2 / gk, Sm / gk, DI / gk, CSH / gk, SI / gk, Dbar / gk, Dl, Rd


S4_HYPER = {"empirical": (1e-6, 1e-5, 1e-5, 10, 60, 10, 1, 4, .01, .01),
            "montecarlo": (1e-6, 1e-4, 1e-5, 50, 60, 25, 1, 4, .01, .01)}


def s4(Y, ids, G, p=1, det=1, di="search", si="search", csh="search", hyper=S4_HYPER["empirical"], draws=5000, burn=2500,
       thin=5, H=10, shk=0, standardize=True, sampler="exact", level=68, seed=1, cb=None):
    check_draws(draws, burn, thin)
    if np.isnan(Y).any():
        raise ModelError("s4 requires a balanced panel without gaps.")
    N, M = len(ids), Y.shape[1]
    if N < 2:
        raise ModelError("At least two units are needed.")
    W = Y - Y.mean(0)
    sd = np.ones(M)
    if standardize:
        sd = np.tile(np.sqrt(W.var(0, ddof=1).reshape(N, G).mean(0)), N)
        W = W / sd
    y, Z, _ = reg(W, p, det)
    T = len(y)
    mode = {"off": 0, "search": 1, "on": 2}
    st, ni = nb.irf_plan(draws // thin, M * (G if shk else M) * (H + 1))
    a = (ca(y), ca(Z), G, det, p, mode[di], mode[si], mode[csh], tuple(float(h) for h in hyper), draws, burn, thin, H, sd,
         sampler == "paper", shk, st, ni, seed)
    Am, A2, Sm, DI, CSH, SI, Dbar, Dl, Rd = nb.run(_s4, a, draws + burn, cb)
    k = Z.shape[1]
    B = Am.reshape(M, k).T
    E = y - Z @ B
    D0 = T * M * np.log(2 * np.pi) + T * np.linalg.slogdet(Sm)[1] + ((E @ syminv(Sm)) * E).sum()
    for P in (DI, CSH, SI):
        np.fill_diagonal(P, np.nan)
    il = np.tril_indices(N, -1)
    CSH[il], SI[il] = CSH.T[il], SI.T[il]
    sc = sd[:, None] / np.tile(sd, p)
    Rd = Rd[np.isfinite(Rd).all(1)]
    s = nb.summ(Rd, level)
    key = irfkey(G if shk else M, M, H)
    if shk:
        key[:, 0] += (shk - 1) * G
    Asd = np.sqrt(np.maximum(A2 - Am ** 2, 0)).reshape(M, k)[:, det:]
    return dict(p_di=DI, p_csh=CSH, p_si=SI, dic=2 * Dbar - D0, pd=Dbar - D0, dbar=Dbar, A=B[det:].T * sc, A_sd=Asd * sc,
                Sigma=np.outer(sd, sd) * Sm, chain=Dl, diag=np.array([nb.diag(Dl[:, j]) for j in range(4)]),
                maxroot=maxroot(B[det:].T), irf=np.column_stack([key, s[:, [2, 3, 4, 0, 1]]]), T=T, kept=len(Dl))
