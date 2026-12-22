"""Panel VAR for many units: GMM in first differences or forward orthogonal deviations, system GMM,
fixed effects OLS and the Hahn-Kuersteiner correction, with the usual tests and responses.

Follows the published formulas and conventions of Stata's official xtvar, of pvar (Abrigo and Love 2016)
and of the R package panelvar (Sigmund and Ferstl 2021). The three programs treat instruments, weights and
the residual covariance differently; `PRESET` holds the choices that reproduce each of them.
"""
import numpy as np
from scipy import stats
from .core import ModelError

PRESET = {
    "xtvar": dict(steps="two", winit="xt", iv="period", cluster=True, vce="wc", sigma="level", strict=True, xiv="own", missing="zero"),
    "pvar": dict(steps="two", winit="identity", iv="collapse", cluster=False, vce="unadjusted", sigma="level", strict=False, xiv="level", missing="drop"),
    "panelvar": dict(steps="two", winit="xt", iv="period", cluster=True, vce="wc", sigma="transformed", strict=False, xiv="own", missing="zero"),
}


def cube(df, idv, tv, cols):
    """units x periods x variables on the full time grid; second output marks existing rows."""
    u, i = np.unique(df[idv].to_numpy(), return_inverse=True)
    t = df[tv].to_numpy()
    t = (t - t.min()).astype(int)
    A = np.full((len(u), t.max() + 1, len(cols)), np.nan)
    R = np.zeros(A.shape[:2], bool)
    A[i, t] = df[list(cols)].to_numpy(float)
    R[i, t] = True
    return A, R, u


def lagged(A, l):
    B = np.full_like(A, np.nan)
    if l == 0:
        return A.copy()
    if l < A.shape[1]:
        B[:, l:] = A[:, :-l]
    return B


def inv(S, what="weight"):
    """Inverse, or the Moore-Penrose inverse when the matrix is singular. Returns rank too."""
    S = (S + S.T) / 2
    d, U = np.linalg.eigh(S)
    ok = d > d.max() * len(d) * np.finfo(float).eps * 8
    return (U[:, ok] / d[ok]) @ U[:, ok].T, int(ok.sum())


def companion(A):
    p, K = A.shape[0], A.shape[1]
    C = np.zeros((p * K, p * K))
    C[:K] = np.hstack(list(A))
    C[K:, :-K] = np.eye((p - 1) * K)
    return C


def ma(A, H):
    """Moving average matrices Phi_0..Phi_H."""
    p, K = A.shape[0], A.shape[1]
    P = [np.eye(K)]
    for h in range(1, H + 1):
        P.append(sum(P[h - l] @ A[l - 1] for l in range(1, min(h, p) + 1)))
    return np.array(P)


class _Post:
    """Everything that needs only Theta (K x q, lags first), V (vec by regressor, then equation), Sigma."""

    @property
    def A(self):
        return self.lagmat(self.B)

    def lagmat(self, B):
        K, p = self.K, self.p
        return np.array([B[:, l * K:(l + 1) * K] for l in range(p)])

    def se(self):
        return np.sqrt(np.maximum(np.diag(self.V), 0)).reshape(-1, self.K).T

    def roots(self):
        r = np.linalg.eigvals(companion(self.A))
        return r[np.argsort(-abs(r))]

    def wald(self, idx):
        idx = np.asarray(idx)
        b, V = self.B.T.ravel()[idx], self.V[np.ix_(idx, idx)]
        if np.linalg.matrix_rank(V) < len(idx):
            return np.nan, len(idx), np.nan
        W = float(b @ np.linalg.solve(V, b))
        return W, len(idx), stats.chi2.sf(W, len(idx))

    def granger(self):
        """Rows: equation, excluded variable (-1: all others), chi2, df, p."""
        K, p, o = self.K, self.p, []
        for e in range(K):
            for c in [c for c in range(K) if c != e] + ([-1] if K > 2 else []):
                cs = [c] if c >= 0 else [j for j in range(K) if j != e]
                o.append((e, c) + self.wald([(l * K + j) * K + e for l in range(p) for j in cs]))
        return np.array(o)

    def lagexclusion(self):
        """Rows: lag, equation (-1: all), chi2, df, p."""
        K, o = self.K, []
        for l in range(self.p):
            for e in list(range(K)) + [-1]:
                es = [e] if e >= 0 else range(K)
                o.append((l + 1, e) + self.wald([(l * K + j) * K + k for j in range(K) for k in es]))
        return np.array(o)

    def _resp(self, B, S, kind, H, cum, order):
        """response x shock x step"""
        K = self.K
        P = ma(self.lagmat(B), H)
        if kind == "oirf":
            o = np.asarray(order)
            C = np.empty((K, K))
            C[np.ix_(o, o)] = np.linalg.cholesky(S[np.ix_(o, o)])
        elif kind == "girf":
            C = S / np.sqrt(np.diag(S))
        elif kind == "dm":
            C = B[:, self.p * K:self.p * K + self.m]
        else:
            C = np.eye(K)
        R = np.einsum("hij,jk->ikh", P, C)
        return R.cumsum(2) if cum else R

    def irf(self, kind="oirf", H=10, cum=False, order=None, bands="mc", reps=200, level=95, percentile=False, seed=1, cb=None):
        """kind: irf (unit), oirf (Cholesky), girf (generalized), dm (dynamic multipliers of the exogenous variables)."""
        K = self.K
        order = list(range(K)) if order is None else list(order)
        f = lambda B, S: self._resp(B, S, kind, H, cum, order)
        R, D, se = f(self.B, self.Sigma), None, None
        z = stats.norm.ppf(.5 + level / 200)
        fail = 0
        if bands == "delta":
            se = self._delta(f, R)
        elif bands in ("mc", "boot"):
            rng = np.random.default_rng(seed)
            D = []
            if bands == "mc":
                L = _root(self.V)
                ix = np.tril_indices(K)
                Lv = _root(vechcov(self.Sigma, self.n))
            for r in range(reps):
                try:
                    if bands == "mc":
                        B = self.B + (L @ rng.standard_normal(L.shape[1])).reshape(-1, K).T
                        S = np.zeros((K, K))
                        S[ix] = self.Sigma[ix] + Lv @ rng.standard_normal(Lv.shape[1])
                        S = S + S.T - np.diag(np.diag(S))
                    else:
                        m = self.refit(rng.integers(0, self.N, self.N))
                        B, S = m.B, m.Sigma
                    D.append(f(B, S))
                except (np.linalg.LinAlgError, ModelError):
                    fail += 1
                if cb:
                    cb((r + 1) / reps)
            if len(D) < max(10, reps / 2):
                raise ModelError("Too many replications failed. Use fewer lags or fewer instruments.")
            D = np.array(D)
            se = D.std(0, ddof=1)
        if se is None:
            lo = hi = np.full_like(R, np.nan)
        elif percentile and D is not None:
            lo, hi = np.percentile(D, [50 - level / 2, 50 + level / 2], axis=0)
        else:
            lo, hi = R - z * se, R + z * se
        return dict(irf=R, lo=lo, hi=hi, se=se, fail=fail, H=H, kind=kind)

    def _delta(self, f, R):
        K = self.K
        ix = np.tril_indices(K)
        v0 = np.r_[self.B.T.ravel(), self.Sigma[ix]]
        q = self.B.size
        C = np.zeros((len(v0),) * 2)
        C[:q, :q] = self.V
        C[q:, q:] = vechcov(self.Sigma, self.n)

        def g(v):
            S = np.zeros((K, K))
            S[ix] = v[q:]
            return f(v[:q].reshape(-1, K).T, S + S.T - np.diag(np.diag(S))).ravel()
        J = np.empty((R.size, len(v0)))
        for i in range(len(v0)):
            h = 1e-5 * max(1, abs(v0[i]))
            e = np.zeros(len(v0))
            e[i] = h
            J[:, i] = (g(v0 + e) - g(v0 - e)) / (2 * h)
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", J, C, J), 0)).reshape(R.shape)

    def fevd(self, H=10, order=None):
        """response x shock x step (0..H); share of the h-step forecast error variance."""
        o = self._resp(self.B, self.Sigma, "oirf", max(H - 1, 0), False, list(range(self.K)) if order is None else order)
        c = (o ** 2).cumsum(2)
        F = np.zeros(o.shape[:2] + (H + 1,))
        F[:, :, 1:] = c / c.sum(1, keepdims=True)
        return F


def _root(V):
    d, U = np.linalg.eigh((V + V.T) / 2)
    return U * np.sqrt(np.maximum(d, 0))


def vechcov(S, n):
    """Asymptotic covariance of vech(Sigma): cov(s_ij, s_kl) = (s_ik s_jl + s_il s_jk)/n, lower triangle by row."""
    i, j = np.tril_indices(len(S))
    return (S[np.ix_(i, i)] * S[np.ix_(j, j)] + S[np.ix_(i, j)] * S[np.ix_(j, i)]) / n


class GMM(_Post):
    def __init__(self, df, idv, tv, y, lags=1, exog=(), endog=(), predet=(), trans="fod", system=False, const=True, minlag=1, maxlag=None, ivlags=None, prelags=None,
                 td=False, pca=None, preset="xtvar", reps=200, seed=1, tol=1e-9, cb=None, smp=None, _cube=None, **o):
        k = PRESET[preset] | {a: b for a, b in o.items() if b is not None}
        self.o, self.preset = k, preset
        self.args = dict(lags=lags, trans=trans, system=system, const=const, minlag=minlag, maxlag=maxlag, ivlags=ivlags, prelags=prelags, td=td, pca=pca, preset=preset, tol=tol, **k)
        y, exog, endog, predet = map(list, (y, exog, endog, predet))
        self.yvars, self.exog, self.endog, self.predet = y, exog, endog, predet
        K, p = len(y), int(lags)
        self.K, self.p, self.m, self.trans, self.system, self.const = K, p, len(exog), trans, system, bool(system and const)
        C, R, ids = _cube if _cube is not None else cube(df, idv, tv, y + exog + endog + predet)
        self.cube = (C, R, ids)
        N, T = C.shape[:2]
        if T < p + 3:
            raise ModelError(f"The panel has {T} periods. With {p} lags at least {p + 3} are needed.")
        ny, nx, nw = K, len(exog), len(endog)
        Y, X, W, U = C[:, :, :K], C[:, :, K:K + nx], C[:, :, K + nx:K + nx + nw], C[:, :, K + nx + nw:]
        X0 = X
        lagm = [np.where(R[:, :, None], lagged(Y, l), np.nan) for l in range(1, p + 1)]
        if td:
            dm = lambda a: a - np.nanmean(a, 0, keepdims=True) if a.shape[2] else a
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    Y, X, W, U, lagm = dm(Y), dm(X), dm(W), dm(U), [dm(a) for a in lagm]
        G = np.concatenate(lagm + [X, W, U], 2)
        L = np.isfinite(Y).all(2) & np.isfinite(G).all(2)          # periods where the level equation can be evaluated
        F = np.concatenate([Y, G], 2)
        D = np.full_like(F, np.nan)                                # transformed data; deviations are stored one period later
        Lp = np.zeros_like(L)
        Lp[:, 1:] = L[:, :-1]
        if trans == "fd":
            D[:, 1:] = F[:, 1:] - F[:, :-1]
            ok = L & Lp
        else:
            F0 = np.where(L[:, :, None], F, 0)
            c = np.zeros((N, T + 1))
            c[:, :-1] = L[:, ::-1].cumsum(1)[:, ::-1]
            s = np.zeros((N, T + 1, F.shape[2]))
            s[:, :-1] = F0[:, ::-1].cumsum(1)[:, ::-1]
            n1 = c[:, 1:T]
            with np.errstate(all="ignore"):
                D[:, 1:] = np.sqrt(n1 / (n1 + 1))[:, :, None] * (F[:, :-1] - s[:, 1:T] / n1[:, :, None])
            ok = Lp & (c[:, :T] > 0)
            if k["strict"]:
                ok &= L
        if k["strict"]:                                            # the first allowed instrument must exist
            ok &= np.isfinite(lagged(np.concatenate([Y, W], 2), 1 + minlag)).all(2)
            if U.shape[2]:
                ok &= np.isfinite(lagged(U, minlag)).all(2)
        ok[:, :p + 1] = False
        if smp is not None:                                        # keep the rows of another model (selection of lags)
            ok &= smp
        t0 = p + 1
        rows = np.arange(t0, T)
        # instruments of the transformed equation: list of N x rows columns
        Zc = []
        src = [(np.concatenate([Y, W], 2), 2), (U, 1)]
        own = 1 if trans == "fod" else 0                           # lag of the stored period that is the variable's own period
        for S, first in src:
            if not S.shape[2]:
                continue
            if ivlags is not None:
                ls = [int(l) + own for l in ivlags]
            elif first == 1 and prelags is not None:               # own lag range of the predetermined variables
                ls = list(range(prelags[0], min(prelags[1] or T, T) + 1))
            else:
                f = first + minlag - 1
                ls = list(range(f, T if maxlag is None else f + int(maxlag) + (first == 1)))
            Q = [lagged(S, l)[:, t0:] for l in ls if l < T]
            for l, q in zip(ls, Q):
                if k["iv"] == "collapse":
                    Zc.append(q)
                else:
                    for r in range(len(rows)):
                        if rows[r] - l >= 0:
                            z = np.zeros_like(q)
                            z[:, r] = q[:, r]
                            Zc.append(z)
        if nx:
            Zc.append(D[:, t0:, K + p * K:K + p * K + nx] if k["xiv"] == "own" else lagged(X0, own)[:, t0:])
        if not Zc:
            raise ModelError("There are no instruments. Allow more lags.")
        Z = np.concatenate(Zc, 2)
        o1 = ok[:, t0:]
        if k["missing"] == "drop":
            o1 = o1 & np.isfinite(Z).all(2)
        Z = np.where(np.isfinite(Z) & o1[:, :, None], Z, 0)
        Yt = np.where(o1[:, :, None], D[:, t0:, :K], 0)
        Xt = np.where(o1[:, :, None], D[:, t0:, K:], 0)
        Hm = np.eye(len(rows)) if trans == "fod" else 2 * np.eye(len(rows)) - np.eye(len(rows), k=1) - np.eye(len(rows), k=-1)
        self.lab = [f"L{l}.{v}" for l in range(1, p + 1) for v in y] + exog + endog + predet
        o2 = None
        if system:
            lr = np.arange(p, T)
            o2 = L[:, p:]
            dl = lambda S: np.concatenate([np.full_like(S[:, :1], np.nan), S[:, 1:] - S[:, :-1]], 1)
            lev = []
            for S in (lagged(dl(np.concatenate([Y, W], 2)), 1), dl(U)):
                if S.shape[2]:
                    q = S[:, p:]
                    if k["iv"] == "collapse":
                        lev.append(q)
                    else:
                        for r in range(len(lr)):
                            if np.isfinite(q[:, r]).any():
                                z = np.zeros_like(q)
                                z[:, r] = q[:, r]
                                lev.append(z)
            if self.const:
                lev.append(np.ones((N, len(lr), 1)))
            Zl = np.concatenate(lev, 2)
            if pca:
                Z = self._pca(Z, nx, pca)
            m1, m2 = Z.shape[2], Zl.shape[2]
            top = np.concatenate([Z, np.zeros((N, len(rows), m2))], 2)
            low = np.concatenate([np.zeros((N, len(lr), m1)), Zl], 2)
            if nx:
                low[:, :, m1 - nx:m1] = X[:, p:]
            Z = np.concatenate([top, np.where(np.isfinite(low) & o2[:, :, None], low, 0)], 1)
            Yt = np.concatenate([Yt, np.where(o2[:, :, None], Y[:, p:], 0)], 1)
            Xt = np.concatenate([Xt, np.where(o2[:, :, None], G[:, p:], 0)], 1)
            if self.const:
                Xt = np.concatenate([Xt, np.concatenate([np.zeros((N, len(rows), 1)), o2[:, :, None].astype(float)], 1)], 2)
                self.lab.append("Constant")
            V1 = np.zeros((len(rows), T))                          # transformation written on the full time grid
            for r, t in enumerate(rows):
                if trans == "fd":
                    V1[r, t], V1[r, t - 1] = 1, -1
                else:
                    d = T - t
                    V1[r, t - 1], V1[r, t:] = np.sqrt(d / (d + 1)), -1 / np.sqrt(d * (d + 1))
            V = np.vstack([V1, np.eye(T)[p:]])
            V[:, :p if trans == "fd" else 0] = 0
            Hm = V @ V.T
        elif pca:
            Z = self._pca(Z, nx, pca)
        self.sample = np.zeros_like(ok)
        self.sample[:, t0:] = o1
        o1 = o1 if o2 is None else np.concatenate([o1, o2], 1)
        keep = Z.any((0, 1))
        Z = Z[:, :, keep]
        use = o1.any(1)
        self.ids = ids[use]
        self.use = use
        Z, Xt, Yt, o1 = Z[use], Xt[use], Yt[use], o1[use]
        self.N, self.L_ = int(use.sum()), L
        nt = o1[:, :len(rows)]
        self.n = int(nt.sum())
        self.Ti = nt.sum(1)
        self.tt = rows[nt.any(0)]
        self.q, self.nz = Xt.shape[2], Z.shape[2]
        q = self.q
        if self.nz < q:
            raise ModelError(f"There are {self.nz} instruments for {q} coefficients in each equation. Allow more lags as instruments.")
        if self.nz * K > 4000:
            raise ModelError(f"These choices give {self.nz} instruments and {self.nz * K:,} moment conditions, far too many for {self.N} units. Collapse the instruments or limit their lags.")
        self.rows, self.okrows, self.Xl, self.Yl, self.Gl = rows, o1, Xt, Yt, G
        ZX = np.einsum("itm,itq->imq", Z, Xt)
        ZY = np.einsum("itm,itk->imk", Z, Yt)
        a, b = ZX.sum(0), ZY.sum(0)
        if np.linalg.matrix_rank(np.einsum("itq,itr->qr", Xt, Xt)) < q:
            raise ModelError("The transformed regressors are collinear. Remove a variable, a lag, or a variable that does not change over time.")
        self.warn = []
        if k["winit"] == "identity":
            W0, rk = np.eye(self.nz), self.nz
        else:
            W0, rk = inv(np.einsum("itm,ts,isn->mn", Z, Hm, Z))
        I = np.eye(K)
        aW = a.T @ W0
        P1 = np.linalg.inv(aW @ a)
        B1 = (P1 @ aW @ b).T
        G_ = np.kron(a, I)
        E = lambda B: Yt - Xt @ B.T
        mom = lambda B: np.einsum("itm,itk->imk", Z, E(B)).reshape(len(Z), -1)

        def S_(B, cluster=k["cluster"]):
            if cluster:
                g = mom(B)
                return g.T @ g
            e = E(B)
            r = o1.ravel()
            h = np.einsum("nm,nk->nmk", Z.reshape(-1, self.nz)[r], e.reshape(-1, K)[r]).reshape(int(r.sum()), -1)
            return h.T @ h
        bread = np.kron(P1 @ aW, I)
        S1 = S_(B1)
        self.B1 = B1
        if k["steps"] == "one":
            self.B, self.V = B1, bread @ S_(B1, k["cluster"] or k["vce"] == "cluster") @ bread.T
            g = mom(B1).sum(0)
            self.sargan = float(g @ np.kron(W0, I) @ g)            # with the first-step weight, as panelvar prints it
            Wf, self.rank = inv(S1)                                # the test uses the robust weight, as xtvar does
            if k["vce"] == "unadjusted":
                s2 = np.einsum("itk,itk->", E(B1), E(B1)) / max(self.n * K - q * K, 1)
                self.V = np.kron(P1, I) * s2
        else:
            Bp, it = B1, 0
            crit = [np.inf]
            while True:
                S = S_(Bp)
                Wf, self.rank = inv(S)
                H2 = G_.T @ Wf
                V2 = np.linalg.pinv(H2 @ G_)
                B2 = (V2 @ H2 @ b.ravel()).reshape(q, K).T
                it += 1
                crit.append(np.sqrt(((B2 - Bp) ** 2).sum() / (Bp ** 2).sum()))
                if k["steps"] == "two" or (crit[-1] < 1e-5 and it > 1) or it > 200:
                    break
                Bp = B2
            self.iter = it
            self.B = B2
            V1r = bread @ S @ bread.T
            if k["vce"] == "unadjusted":
                self.V = V2
            elif k["vce"] in ("robust", "cluster"):
                self.V = V2 @ H2 @ S_(B2, k["cluster"] or k["vce"] == "cluster") @ H2.T @ V2
            else:                                                  # Windmeijer (2005)
                g1, g2 = mom(Bp), mom(B2).sum(0)
                w = Wf @ g2
                Bm = V2 @ H2
                wm = w.reshape(self.nz, K)
                c1 = g1 @ w                                        # g_i'a
                t1 = np.einsum("imq,i->mq", ZX, c1)                # sum_i G_i (g_i'a)
                M = np.kron(t1, I)
                Ga = np.einsum("imq,mk->iqk", ZX, wm).reshape(len(Z), -1)
                M = M + g1.T @ Ga
                Dw = Bm @ M
                self.V = V2 + Dw @ V2 + V2 @ Dw.T + Dw @ V1r @ Dw.T
        g = mom(B1 if k["steps"] == "one" else self.B).sum(0)
        self.df = (self.nz - q) * K
        full = self.rank == self.nz * K
        self.J = float(g @ Wf @ g) if self.df > 0 else np.nan
        if not full:
            self.warn.append(f"The weight matrix is singular: there are {self.nz * K} moment conditions and only {self.N} units. The Hansen test and the selection criteria are not reported, and the two-step results are fragile. Collapse the instruments or limit their lags.")
        self.full = full
        self.pJ = stats.chi2.sf(self.J, self.df) if self.df > 0 and full else np.nan
        if k["vce"] in ("boot", "jack") and not o.get("_inner"):
            self.V = self._resample(k["vce"], reps, seed, cb)
        # level residuals, unit effects and the residual covariance
        BL = self.B[:, :G.shape[2]]
        nu = (Y - G @ BL.T)[use]
        if self.const:
            nu = nu - self.B[:, -1]
        smp = np.zeros(L.shape, bool)
        base = ok.copy()
        base[:, t0:] &= True
        smp[use] = False
        full_ok = np.zeros(L.shape, bool)
        full_ok[np.ix_(np.flatnonzero(use), rows)] = o1[:, :len(rows)]
        if trans == "fod" and not k["strict"]:                     # the deviation belongs to the previous period
            smp[:, :-1] = full_ok[:, 1:]
        else:
            smp = full_ok
        smp = smp[use] & np.isfinite(nu).all(2)
        cnt = np.maximum(smp.sum(1), 1)[:, None]
        self.u = np.where(smp[:, :, None], nu, 0).sum(1) / cnt
        self.resid = np.where(smp[:, :, None], nu - self.u[:, None], np.nan)
        if k["sigma"] == "transformed":
            r = E(self.B)[o1]
            self.Sigma = r.T @ r / (len(r) - q)
        else:
            r = self.resid[smp]
            self.Sigma = r.T @ r / (len(r) - 1)
        Lu = L[use]
        self.fe = np.where(Lu[:, :, None], nu, 0).sum(1) / np.maximum(Lu.sum(1), 1)[:, None]
        self.Y, self.G = Y[use], G[use]

    def _pca(self, Z, nx, cut):
        """Principal components of the lag instruments (Mehrhoff 2009): scaled components with variance above `cut`."""
        A = Z[:, :, :Z.shape[2] - nx] if nx else Z
        M = A.reshape(-1, A.shape[2])
        M = M[(M != 0).any(1)]
        keep = (M != 0).any(0)
        M = M[:, keep]
        s = M.std(0, ddof=1)
        C = np.corrcoef(M.T)
        d, U = np.linalg.eigh(C)
        d, U = d[::-1], U[:, ::-1]
        n = max(int((d > cut).sum()), 1)
        self.pca = n
        P = A[:, :, keep] @ U[:, :n]
        return np.concatenate([P, Z[:, :, Z.shape[2] - nx:]], 2) if nx else P

    def refit(self, pick):
        """Same model on the units `pick` (positions among the units used)."""
        C, R, ids = self.cube
        j = np.flatnonzero(self.use)[pick]
        a = dict(self.args)
        if a["vce"] in ("boot", "jack"):
            a["vce"] = "robust"
        return GMM(None, None, None, self.yvars, exog=self.exog, endog=self.endog, predet=self.predet, _cube=(C[j], R[j], np.arange(len(j))), **a)

    def _resample(self, how, reps, seed, cb):
        rng = np.random.default_rng(seed)
        o, n = [], self.N if how == "jack" else reps
        for r in range(n):
            pick = np.delete(np.arange(self.N), r) if how == "jack" else rng.integers(0, self.N, self.N)
            try:
                o.append(self.refit(pick).B.T.ravel())
            except (np.linalg.LinAlgError, ModelError):
                pass
            if cb:
                cb((r + 1) / n)
        if len(o) < n / 2:
            raise ModelError("Too many replications failed. Use fewer lags or fewer instruments.")
        o = np.array(o)
        c = np.cov(o.T)
        return np.atleast_2d(c) * ((len(o) - 1) ** 2 / len(o) if how == "jack" else 1)

    def mmsc(self, hq="stata"):
        """MMSC-BIC, MMSC-AIC, MMSC-HQIC (Andrews and Lu 2001)."""
        if not self.full or self.df <= 0:
            return np.full(3, np.nan)
        n = self.n
        return self.J - self.df * np.array([np.log(n), 2, 2 * np.log(np.log(n))])

    def cd(self):
        """Overall coefficient of determination, 1 - det(Sigma)/det(Var(y)), as in pvarsoc."""
        y = self.Y[np.isfinite(self.resid).all(2)]
        return 1 - np.linalg.det(self.Sigma) / np.linalg.det(np.atleast_2d(np.cov(y.T)))

    def forecast(self, unit, H=8, level=95):
        """Dynamic forecast of one unit from its last complete period; other regressors stay at their last value."""
        K, p = self.K, self.p
        y = self.Y[unit]
        good = np.flatnonzero(np.isfinite(y).all(1))
        T0 = good[-1]
        if T0 < p - 1 or not np.isfinite(y[T0 - p + 1:T0 + 1]).all():
            raise ModelError("The last periods of this unit are incomplete.")
        h = [y[T0 - l] for l in range(p)]
        x = self.G[unit][T0, p * K:]
        c = self.fe[unit] + self.B[:, p * K:p * K + len(x)] @ np.nan_to_num(x) + (self.B[:, -1] if self.const else 0)
        out = []
        for _ in range(H):
            f = c + sum(self.A[l] @ h[l] for l in range(p))
            out.append(f)
            h = [f] + h[:-1]
        P = ma(self.A, H - 1)
        v = np.cumsum(np.einsum("hij,jk,hik->hi", P, self.Sigma, P), 0)
        return dict(f=np.array(out), se=np.sqrt(v), origin=int(T0), hist=y, z=stats.norm.ppf(.5 + level / 200))


class FE(_Post):
    """Fixed effects OLS with p lags; method 'hk' adds the Hahn and Kuersteiner (2002) correction for one lag."""

    def __init__(self, df, idv, tv, y, lags=1, exog=(), method="ols", vce="ols", td=False, center="sample", reps=200, seed=1, cb=None, _cube=None):
        y, exog = list(y), list(exog)
        K, p, nx = len(y), 1 if method == "hk" else int(lags), len(exog)
        self.yvars, self.exog, self.endog, self.predet, self.K, self.p, self.m, self.method = y, exog, [], [], K, p, nx, method
        self.args = dict(lags=p, exog=exog, method=method, vce=vce, td=td, center=center)
        C, R, ids = _cube if _cube is not None else cube(df, idv, tv, y + exog)
        self.cube = (C, R, ids)
        if td:
            C = C - np.nanmean(C, 0, keepdims=True)
        Y, X = C[:, :, :K], C[:, :, K:]
        G = np.concatenate([lagged(Y, l) for l in range(1, p + 1)] + [X], 2)
        lead = np.concatenate([X[:, 1:], np.full_like(X[:, :1], np.nan)], 1) if method == "hk" and nx else X[:, :, :0]
        Dv = np.concatenate([Y, lead], 2)
        L = np.isfinite(Dv).all(2) & np.isfinite(G).all(2)
        if center == "own" and nx:                                 # sample rule of panelvar with exogenous variables
            for l in range(1, p + 1):
                e = np.isfinite(X).all(2)
                L[:, -l:] = False
                L[:, :-l] &= e[:, l:]
        T = L.sum(1)
        use = T > 1
        L &= use[:, None]
        self.use, self.ids, self.N, self.n, self.Ti = use, ids[use], int(use.sum()), int(L.sum()), T[use]
        self.tt = np.flatnonzero(L.any(0))
        i, t = np.nonzero(L)
        g, d = G[i, t], Dv[i, t]
        cnt = T[:, None].astype(float)

        def within(a):
            if center == "own":                                                # every column is centred on its own available periods, as in panelvar
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return (a - np.nanmean(a, 1, keepdims=True))[i, t]
            s = np.zeros((len(use), a.shape[2]))
            np.add.at(s, i, a[i, t])
            return a[i, t] - (s / np.maximum(cnt, 1))[i]
        x, z = within(G), within(Dv)
        q = x.shape[1]
        self.q = q
        xx = x.T @ x
        if np.linalg.matrix_rank(xx) < q:
            raise ModelError("The regressors are collinear after the unit means are removed.")
        ix = np.linalg.inv(xx)
        th = (ix @ x.T @ z).T
        l, k = K, nx if method == "hk" else 0
        if method == "hk":
            if k:                                                  # the exogenous variables do not react to lagged y
                rst = [r * q + c for r in range(l, l + k) for c in range(l)]
                XXi = np.kron(np.eye(l + k), ix)
                v = th.ravel()
                v = v - XXi[:, rst] @ np.linalg.solve(XXi[np.ix_(rst, rst)], v[rst])
                th = v.reshape(l + k, q)
            self.ols = th[:K].copy()
            Gm = (x / T[i][:, None]).T @ x / self.N
            M4 = (x / T[i][:, None]).T @ z / self.N
            Om = Gm - th @ Gm @ th.T
            th = np.linalg.solve(Gm, M4 + np.linalg.solve(np.eye(l + k) - th, Om) / T[use].mean()).T
        e = z - x @ th.T
        S = e.T @ e / (len(e) - (q if method != "hk" else th.shape[0]))
        self.lab = [f"L{a}.{v}" for a in range(1, p + 1) for v in y] + exog
        self.B, self.Sigma = th[:K], S[:K, :K]
        self.V = np.kron(ix, self.Sigma)
        if vce == "cluster":
            s = np.zeros((len(use), q, K))
            np.add.at(s, i, x[:, :, None] * e[:, None, :K])
            s = s.reshape(len(use), -1)
            b = np.kron(ix, np.eye(K))
            self.V = b @ (s.T @ s) @ b * self.N / (self.N - 1) * (len(e) - 1) / (len(e) - q)
        self.vce, self.J, self.pJ, self.df, self.warn, self.const, self.full = vce, np.nan, np.nan, 0, [], False, True
        if vce == "boot":
            rng = np.random.default_rng(seed)
            o = []
            for r in range(reps):
                o.append(self.refit(rng.integers(0, self.N, self.N)).B.T.ravel())
                if cb:
                    cb((r + 1) / reps)
            self.V = np.cov(np.array(o).T)
        nu = Y - G @ self.B.T
        m = np.where(L[:, :, None], nu, 0).sum(1) / np.maximum(cnt, 1)
        self.u = self.fe = m[use]
        self.resid = np.where(L[:, :, None], nu - m[:, None], np.nan)[use]
        self.Y, self.G = Y[use], G[use]

    def refit(self, pick):
        C, R, ids = self.cube
        j = np.flatnonzero(self.use)[pick]
        a = self.args | {"vce": "ols"}
        return FE(None, None, None, self.yvars, _cube=(C[j], R[j], np.arange(len(j))), **a)

    forecast = GMM.forecast
