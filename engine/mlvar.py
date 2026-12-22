"""Multilevel panel VAR (as the R package mlVAR, estimator lmer) and random-intercept panel VAR by maximum likelihood (as psychonetrics::panelvar)."""
import numpy as np
from scipy import optimize, stats
from .core import ModelError


# ================================================================ linear mixed model
def lmm(y, X, Z, g, diag=False):
    """Maximum likelihood of y = X b + Z u_g + e, u ~ N(0, s2 L L'). diag: uncorrelated random effects.
    g: group codes 0..G-1. Returns the values that lme4::lmer(REML = FALSE) reports."""
    n, p, q, G = len(y), X.shape[1], Z.shape[1], int(g.max()) + 1
    sc = np.sqrt((Z ** 2).mean(0))
    if not (sc > 0).all():
        raise ModelError("A regressor is always zero.")
    Z = Z / sc
    R = np.column_stack([X, y])
    o = np.argsort(g, kind="stable")
    st = np.r_[0, np.cumsum(np.bincount(g, minlength=G))[:-1]]
    W = np.add.reduceat(np.einsum("ti,tj->tij", Z[o], Z[o]), st, 0)
    U = np.add.reduceat(np.einsum("ti,tj->tij", Z[o], R[o]), st, 0)
    A = R.T @ R
    il = (np.arange(q),) * 2 if diag else np.tril_indices(q)
    dg = il[0] == il[1]

    def solve(th):
        L = np.zeros((q, q))
        L[il] = th
        WL = W @ L
        M = np.linalg.inv(np.eye(q) + L.T @ WL)
        ld = -np.linalg.slogdet(M)[1].sum()
        LU = L.T @ U
        B = A - np.einsum("gia,gij,gjb->ab", LU, M, LU)
        b = np.linalg.solve(B[:p, :p], B[:p, p])
        rss = B[p, p] - B[:p, p] @ b
        ze = U[:, :, p] - U[:, :, :p] @ b
        return L, WL, M, ld, B, b, rss, ze

    def f(th):
        L, WL, M, ld, B, b, rss, ze = solve(th)
        if not rss > 0:
            return 1e300, np.zeros(len(th))
        ZV = np.eye(q) - WL @ M @ L.T                      # Z'V^-1 = ZV Z'
        r = np.einsum("gij,gj->gi", ZV, ze)
        S = (ZV @ W).sum(0) - n / rss * r.T @ r
        return ld + n * np.log(rss / n), (2 * S @ L)[il]
    best = None
    for s0 in (1., .1, .05, .2):                           # the last two leave the boundary: zero is always a stationary point
        if s0 in (.05, .2):
            if not (dg & (np.abs(best.x) < 1e-3)).any():
                break
            t0 = np.where(dg & (np.abs(best.x) < 1e-3), s0, best.x)
        else:
            t0 = np.where(dg, s0, 0.)
        r = optimize.minimize(f, t0, jac=True, method="L-BFGS-B", bounds=[(0, None) if d else (None, None) for d in dg], options=dict(maxiter=2000, maxfun=20000, ftol=1e-14, gtol=1e-8, maxcor=20))
        if best is None or r.fun < best.fun - 1e-9:
            best = r
    L, WL, M, ld, B, b, rss, ze = solve(best.x)
    s2 = rss / n
    u = np.einsum("ij,gjk,lk,gl->gi", L, M, L, ze) / sc
    D = s2 * (L @ L.T) / np.outer(sc, sc)
    e = y - X @ b - (Z * sc * u[g]).sum(1)
    k = p + len(best.x) + 1
    ll = -.5 * (best.fun + n * (1 + np.log(2 * np.pi)))
    return dict(b=b, V=s2 * np.linalg.inv(B[:p, :p]), se=np.sqrt(s2 * np.diag(np.linalg.inv(B[:p, :p]))), D=D, sd=np.sqrt(np.diag(D)), u=u, s2=s2, e=e, ll=ll, aic=2 * k - 2 * ll, bic=np.log(n) * k - 2 * ll, singular=bool((np.linalg.eigvalsh(L @ L.T).min() < 1e-8)))


def _pos(A):
    """Shifts the diagonal of a matrix that is not positive definite, as mlVAR does."""
    A = (A + A.T) / 2
    m = np.linalg.eigvalsh(A).min()
    return A - np.eye(len(A)) * (m - .001) if m < 0 else A


def pcor(S):
    P = np.linalg.pinv(S, hermitian=True)
    d = np.sqrt(np.diag(P))
    R = -P / np.outer(d, d)
    np.fill_diagonal(R, 0)
    return R


def _cor(S):
    d = np.sqrt(np.diag(S))
    return S / np.outer(d, d)


def mlvar(Y, lags=1, temporal="correlated", contemp="correlated", scale=True, scalewithin=False, ar=False, cb=None, keep=None):
    """Y: list of T_c x K arrays on a regular time grid (NaN: missing). keep: periods to use, by unit."""
    N, K = len(Y), Y[0].shape[1]
    A = np.vstack(Y)
    m0, s0 = np.nanmean(A, 0), np.nanstd(A, 0, ddof=1)
    if scale:
        Y = [(y - m0) / s0 for y in Y]
    rows, g = [], []
    sdw = lambda x: x / np.where(np.nanstd(x, 0, ddof=1) > 0, np.nanstd(x, 0, ddof=1), 1)
    for i, y in enumerate(Y):
        X = []
        for l in range(1, lags + 1):
            z = np.full_like(y, np.nan)
            z[l:] = y[:-l]
            z = z - np.nanmean(z, 0)
            X.append(sdw(z) if scalewithin else z)
        mu = np.tile(np.nanmean(y, 0), (len(y), 1))
        r = np.column_stack([sdw(y - mu) + mu if scalewithin else y] + X + [mu])
        r = r[np.isfinite(r).all(1) & (True if keep is None else keep[i])]
        rows.append(r)
        g += [i] * len(r)
    R, g = np.vstack(rows), np.array(g)
    if len(np.unique(g)) < N:
        raise ModelError("Some unit has no usable observation after taking lags.")
    n, KP = len(R), K * lags
    if N < K + 2:
        raise ModelError("The multilevel model needs more units than variables plus two.")
    y, X, M = R[:, :K], R[:, K:K + KP], R[:, K + KP:]
    B, SE, SD, Bu = np.zeros((K, KP)), np.zeros((K, KP)), np.zeros((K, KP)), np.zeros((N, K, KP))
    mu, muse, musd, muu = np.zeros(K), np.zeros(K), np.zeros(K), np.zeros((N, K))
    G, GSE, E, s2, fit, sing, BV = np.zeros((K, K)), np.zeros((K, K)), np.zeros((n, K)), np.zeros(K), np.zeros((K, 3)), [], np.zeros((K, KP, KP))
    one = np.ones((n, 1))
    for j in range(K):
        use = np.arange(j, KP, K) if ar else np.arange(KP)
        o = [k for k in range(K) if k != j]
        f = lmm(y[:, j], np.column_stack([one, X[:, use], M[:, o]]), one if temporal == "fixed" else np.column_stack([one, X[:, use]]), g, temporal == "orthogonal")
        a = 1 + len(use)
        mu[j], muse[j], musd[j], muu[:, j] = f["b"][0], f["se"][0], f["sd"][0], f["b"][0] + f["u"][:, 0]
        B[j, use], SE[j, use] = f["b"][1:a], f["se"][1:a]
        Bu[:, j, use] = f["b"][1:a]
        BV[j][np.ix_(use, use)] = f["V"][1:a, 1:a]
        if temporal != "fixed":
            SD[j, use] = f["sd"][1:]
            Bu[:, j, use] += f["u"][:, 1:]
        G[j, o], GSE[j, o] = f["b"][a:], f["se"][a:]
        E[:, j], s2[j], fit[j] = f["e"], f["s2"], (f["ll"], f["aic"], f["bic"])
        sing.append(f["singular"])
        if cb:
            cb((j + 1) / (2 * K if contemp in ("correlated", "orthogonal") else K))
    out = dict(B=B, BV=BV, SE=SE, SD=SD, Bu=Bu, mu=mu, muse=muse, musd=musd, muu=muu, G=G, GSE=GSE, E=E, g=g, fit=fit, n=n, singular=sing, loc=m0, sc=s0, nT=np.bincount(g))
    if (musd > 1e-8).all():
        P = _pos(np.diag(1 / musd ** 2) @ (np.eye(K) - G))
        out["Sb"] = np.linalg.pinv(P, hermitian=True)
        z = np.abs(G / np.where(GSE > 0, GSE, np.nan))
        pv = 2 * stats.norm.sf(z)
        out["Sbp"] = np.stack([pv, pv.T])
    if contemp in ("fixed", "unique"):
        Tu = np.array([np.cov(E[g == i].T, ddof=1).reshape(K, K) if (g == i).sum() > 1 else np.full((K, K), np.nan) for i in range(N)])
        C = np.nanmean(Tu, 0) if contemp == "unique" else np.cov(E.T, ddof=1).reshape(K, K)
        d = np.sqrt(s2)
        out["Se"], out["Seu"] = _cor(C) * np.outer(d, d), Tu if contemp == "unique" else None
        r = pcor(out["Se"])
        t = r * np.sqrt((n - K) / np.maximum(1 - r ** 2, 1e-12))
        pv = 2 * stats.t.sf(np.abs(t), n - K)
        out["Sep"] = np.stack([pv, pv])
    else:
        H, HSE, HSD, d, Hu = np.zeros((K, K)), np.zeros((K, K)), np.zeros((K, K)), np.zeros(K), np.zeros((N, K, K))
        for j in range(K):
            o = [k for k in range(K) if k != j]
            f = lmm(E[:, j], E[:, o], E[:, o], g, contemp == "orthogonal")
            H[j, o], HSE[j, o], HSD[j, o], d[j] = f["b"], f["se"], f["sd"], f["s2"]
            Hu[np.ix_(range(N), [j], o)] = (f["b"] + f["u"])[:, None]
            if cb:
                cb(.5 + (j + 1) / (2 * K))
        out["Se"] = np.linalg.pinv(_pos(np.diag(1 / d) @ (np.eye(K) - H)), hermitian=True)
        S = []
        for i in range(N):
            V = _pos(np.linalg.pinv(_pos(np.diag(1 / d) @ (np.eye(K) - Hu[i])), hermitian=True))
            S.append(np.cov(E[g == i].T, ddof=1).reshape(K, K) if np.trace(V) > 10 * np.trace(out["Se"]) else V)
        out["Seu"], out["H"], out["HSE"], out["HSD"] = np.array(S), H, HSE, HSD
        pv = 2 * stats.norm.sf(np.abs(H / np.where(HSE > 0, HSE, np.nan)))
        out["Sep"] = np.stack([pv, pv.T])
    return out


# ================================================================ random-intercept panel VAR by maximum likelihood
def _tri(K):
    return np.tril_indices(K)


def _chol(v, K):
    L = np.zeros((K, K))
    L[_tri(K)] = v
    L[np.arange(K), np.arange(K)] = np.exp(np.clip(np.diag(L), -30, 30))
    return L


def _unchol(S):
    L = np.linalg.cholesky(S)
    L = L.copy()
    np.fill_diagonal(L, np.log(np.diag(L)))
    return L[_tri(len(S))]


def gamma0(F, S):
    K = len(S)
    return np.linalg.solve(np.eye(K * K) - np.kron(F, F), S.ravel()).reshape(K, K)


class RIVar:
    """y_it = mu + b_i + w_it,  w_it = F w_i,t-1 + e_it,  b_i ~ N(0, Sb), e_it ~ N(0, Se), with the exact likelihood of the periods observed.
    init: 'stationary' takes the first within deviation from the stationary distribution, 'free' gives it its own covariance."""

    def __init__(self, Y, init="stationary", between=True, tmean=False, scale=True, cb=None):
        K = Y[0].shape[1]
        A = np.vstack(Y)
        self.loc, self.sc = np.nanmean(A, 0), np.nanstd(A, 0, ddof=1) if scale else np.ones(K)
        self.K, self.init, self.between, N = K, init, between, len(Y)
        T = max(map(len, Y))
        ok = np.array([np.r_[np.isfinite(y).all(1), np.zeros(T - len(y), bool)] for y in Y])
        W = np.array([np.vstack([y, np.full((T - len(y), K), np.nan)]) for y in Y])
        W = (W - self.loc) / self.sc
        if (ok.sum(1) < 1).any():
            raise ModelError("Some unit has no period where every variable is observed.")
        if tmean:
            W = W - np.nanmean(np.where(ok[..., None], W, np.nan), 0)
        # first observation of each unit and transitions by length of the gap
        self.first = np.array([w[k][0] for w, k in zip(W, ok)])
        tr = {}
        for i in range(N):
            t = np.where(ok[i])[0]
            for a, b in zip(t[:-1], t[1:]):
                tr.setdefault(b - a, []).append((i, a, b))
        if not tr:
            raise ModelError("Every unit has a single usable period.")
        self.tr = {k: (np.array([q[0] for q in v]), W[[q[0] for q in v], [q[1] for q in v]], W[[q[0] for q in v], [q[2] for q in v]]) for k, v in tr.items()}
        # sums for each unit and gap
        self.S = {k: (np.bincount(i, minlength=N), self._add(i, b, N), self._add(i, a, N), np.einsum("ti,tj->ij", b, b), np.einsum("ti,tj->ij", b, a), np.einsum("ti,tj->ij", a, a)) for k, (i, a, b) in self.tr.items()}
        self.N, self.n = N, int(ok.sum())
        self.nT = ok.sum(1)
        i, a, b = self.tr[min(self.tr)]
        c = np.bincount(i, minlength=N)
        k = c[i] > 1
        M = lambda z: z - (self._add(i, z, N) / np.maximum(c, 1)[:, None])[i]
        x, y = M(a)[k], M(b)[k]
        F = np.linalg.lstsq(x, y, rcond=None)[0].T if len(x) > 3 * K else .3 * np.eye(K)
        r = np.abs(np.linalg.eigvals(F)).max()
        F = F * min(1, .9 / r) if r > .9 else F
        e = y - x @ F.T
        Se = e.T @ e / max(len(e) - N, K + 1) + 1e-4 * np.eye(K) if len(x) > 3 * K else np.eye(K)
        ym = np.array([W[j][ok[j]].mean(0) for j in range(N)])
        Sb = np.cov(ym.T).reshape(K, K) * .5 + .05 * np.eye(K)
        p = [F.ravel(), _unchol(Se)] + ([_unchol(Sb)] if between else []) + ([_unchol(gamma0(F, Se) + 1e-3 * np.eye(K))] if init == "free" else [])
        x0 = np.concatenate(p)
        self.it = 0

        def tick(_):
            self.it += 1
            if cb:
                cb(min(.9, 1 - .96 ** self.it))
        best = None
        for q in (x0, None):
            if q is None:
                if best.success and best.fun < 1e14:
                    break
                q = best.x + .01
            r = optimize.minimize(self.nll, q, method="BFGS", jac=self.grad, callback=tick, options=dict(maxiter=500, gtol=1e-6 * max(self.n, 1)))
            if best is None or r.fun < best.fun:
                best = r
        for _ in range(3):                                 # Newton steps on the numerical Hessian
            g, H = self.grad(best.x), self.hess(best.x)
            try:
                s = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            z = best.x - s
            v = self.nll(z)
            if not v <= best.fun + 1e-10:
                break
            best.x, best.fun = z, v
            if np.abs(s).max() < 1e-9:
                break
        self.x, self.ll = best.x, -best.fun
        H = self.hess(self.x)
        self.gmax = np.abs(self.grad(self.x)).max()
        l, U = np.linalg.eigh(H)
        self.pd = bool(l.min() > 1e-8 * l.max())
        self.V = (U / np.where(l > 1e-8 * l.max(), l, np.inf)) @ U.T
        self.F, self.Se, self.Sb, self.G1 = self.parts(self.x)
        mu, Vm = self.nll(self.x, True)
        self.mu, self.muse = mu * self.sc + self.loc, np.sqrt(np.diag(Vm)) * self.sc
        self.k = len(self.x) + K
        self.aic, self.bic = 2 * self.k - 2 * self.ll, np.log(self.N) * self.k - 2 * self.ll
        self.ll_data = self.ll - self.n * np.log(self.sc).sum()

    @staticmethod
    def _add(i, z, N):
        return np.stack([np.bincount(i, c, N) for c in z.T], 1)

    def parts(self, x):
        K = self.K
        h = K * (K + 1) // 2
        F, c = x[:K * K].reshape(K, K), K * K
        L = _chol(x[c:c + h], K)
        Se, c = L @ L.T, c + h
        Sb = np.zeros((K, K))
        if self.between:
            L = _chol(x[c:c + h], K)
            Sb, c = L @ L.T, c + h
        if self.init == "free":
            L = _chol(x[c:c + h], K)
            return F, Se, Sb, L @ L.T
        return F, Se, Sb, gamma0(F, Se)

    def nll(self, x, mean=False):
        """Minus the log likelihood with the means concentrated out."""
        K, N = self.K, self.N
        try:
            F, Se, Sb, G1 = self.parts(x)
            if self.init != "free" and np.abs(np.linalg.eigvals(F)).max() >= .99999:
                return 1e15
            Q = np.linalg.inv(G1)
            c = N * np.linalg.slogdet(G1)[1] + ((self.first @ Q) * self.first).sum()
            # quadratic form in a_i = mu + b_i: a'P_i a - 2 a'h_i + c
            P, h = np.repeat(Q[None], N, 0), self.first @ Q
            Fk, Sk, k0 = np.eye(K), np.zeros((K, K)), 0
            for k in sorted(self.S):
                while k0 < k:
                    Sk, Fk, k0 = F @ Sk @ F.T + Se, F @ Fk, k0 + 1
                n, sb, sa, bb, ba, aa = self.S[k]
                Q = np.linalg.inv(Sk)
                D = np.eye(K) - Fk
                c += n.sum() * np.linalg.slogdet(Sk)[1] + (Q * (bb - ba @ Fk.T - Fk @ ba.T + Fk @ aa @ Fk.T)).sum()
                P = P + n[:, None, None] * (D.T @ Q @ D)
                h = h + (sb - sa @ Fk.T) @ Q @ D
            # b_i integrated out
            I = np.eye(K)
            M = np.linalg.inv(I + P @ Sb)                  # (I + P Sb)^-1
            c -= np.linalg.slogdet(M)[1].sum()
            c -= np.einsum("ni,ij,njk,nk->", h, Sb, M, h)
            A = (M @ P).sum(0)
            d = np.einsum("njk,nk->j", M, h)
            m = np.linalg.solve(A, d)
            if mean:
                return m, np.linalg.inv(A)
            v = .5 * (c - d @ m + self.n * K * np.log(2 * np.pi))
            return v if np.isfinite(v) else 1e15
        except np.linalg.LinAlgError:
            return 1e15

    def grad(self, x):
        h = 1e-5 * np.maximum(1, np.abs(x))
        g = np.empty(len(x))
        for j in range(len(x)):
            e = np.zeros(len(x))
            e[j] = h[j]
            g[j] = (8 * (self.nll(x + e) - self.nll(x - e)) - self.nll(x + 2 * e) + self.nll(x - 2 * e)) / (12 * h[j])
        return g

    def hess(self, x):
        h = 1e-4 * np.maximum(1, np.abs(x))
        H = np.empty((len(x),) * 2)
        for j in range(len(x)):
            e = np.zeros(len(x))
            e[j] = h[j]
            H[j] = (self.grad(x + e) - self.grad(x - e)) / (2 * h[j])
        return (H + H.T) / 2

    def stat(self, f):
        """f(F, Se, Sb): estimate and delta-method covariance, on the scale used in the estimation."""
        g = lambda x: np.asarray(f(*self.parts(x)[:3])).ravel()
        b, J = g(self.x), []
        for j in range(len(self.x)):
            e = np.zeros(len(self.x))
            e[j] = 1e-5 * max(1, abs(self.x[j]))
            J.append((g(self.x + e) - g(self.x - e)) / (2 * e[j]))
        J = np.array(J)
        return b, J.T @ self.V @ J

    def draws(self, n, seed=1):
        l, U = np.linalg.eigh(self.V)
        z = self.x + np.random.default_rng(seed).normal(size=(n, len(self.x))) @ (U * np.sqrt(np.maximum(l, 0))).T
        return [p for p in (self.parts(a) for a in z) if np.abs(np.linalg.eigvals(p[0])).max() < 1]


def irf(B, S, H, kind="chol"):
    """Responses (response, shock, step) of a VAR with coefficients B (K x K lags). kind: chol, girf, or unit (one unit, no correlation)."""
    K = len(S)
    p = B.shape[1] // K
    C = np.zeros((K * p, K * p))
    C[:K] = B
    C[K:, :-K] = np.eye(K * (p - 1))
    P = np.linalg.cholesky(_pos(S)) if kind == "chol" else S / np.sqrt(np.diag(S)) if kind == "girf" else np.eye(K)
    o, F = np.empty((K, K, H + 1)), np.eye(K * p)
    for h in range(H + 1):
        o[..., h] = F[:K, :K] @ P
        F = F @ C
    return o


def pdc(F, S):
    """Partial directed correlations: response by predictor (Wild and others 2010)."""
    P = np.linalg.pinv(S, hermitian=True)
    return F / np.sqrt(np.outer(np.diag(S), np.diag(P)) + F ** 2)


def pdc_(F, Se, Sb):
    return pdc(F, Se)
