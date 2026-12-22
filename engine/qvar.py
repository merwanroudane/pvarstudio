"""Panel quantile VAR: estimation, quantile responses, forecasts, tests.

Python version of the Stata package xtpqvar 1.3.0 by Dr Merwan Roudane
(merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from . import nbx as nb, qreg as qr
from .nbx import ca
from .core import ModelError, NORM, CHI2, wide
from scipy import stats

FEFAM = ("fe", "twfe", "ife")
IDENT = {"coexceed": 1, "cm": 2, "cmlr": 3, "ols": 4, "recursive": 5}
CMGRID = tuple(round(.05 * i, 2) for i in range(1, 20))
PCT = (.05, .10, .25, .50, .75, .90, .95)


TIE = 1e-8   # residuals of the fitted points are zero up to rounding: they count as e <= 0. The tests also use 0


def neg(e):
    return e <= TIE * (1 + np.abs(e).max(0)) if TIE else e < 0


def _inv(A):
    A = (A + A.T) / 2
    try:
        L = np.linalg.cholesky(A)
        Li = np.linalg.inv(L)
        R = Li.T @ Li
        if np.isfinite(R).all() and np.diag(L).min() > 1e-9 * np.diag(L).max():
            return R
    except np.linalg.LinAlgError:
        pass
    return np.linalg.pinv(A, hermitian=True)


def hsdelta(e, tau):
    """Hall-Sheather bandwidth times the median absolute deviation."""
    kap = np.median(np.abs(e - np.median(e)))
    zt = NORM.ppf(tau)
    h = len(e) ** (-1 / 3) * NORM.ppf(.975) ** (2 / 3) * (1.5 * NORM.pdf(zt) ** 2 / (2 * zt ** 2 + 1)) ** (1 / 3)
    d = kap * (NORM.ppf(min(tau + h, 1 - 1e-4)) - NORM.ppf(max(tau - h, 1e-4)))
    return d if d > 0 else 1e-6


def f0(e, tau, dens):
    T = len(e)
    if dens == "kernel":
        s = e.std(ddof=1)
        iq = (np.quantile(e, .75) - np.quantile(e, .25)) / 1.349
        if 0 < iq < s:
            s = iq
        hb = .9 * s * T ** -.2
        hb = hb if hb > 0 else 1e-6
        return NORM.pdf(e / hb).mean() / hb
    d = hsdelta(e, tau)
    return (np.abs(e) <= d).sum() / (2 * d * T)


def jointcov(Zs, Es, taus):
    """Joint sandwich over equations and quantiles (White, Kim and Manganelli 2015)."""
    T = len(Zs[0])
    Psi, Q = [], []
    for Z, e, t in zip(Zs, Es, taus):
        Psi.append(Z * (t - neg(e))[:, None])
        d = hsdelta(e, t)
        Q.append(_inv(Z.T @ (Z * (np.abs(e) <= d)[:, None]) / (2 * d * T)))
    Psi, Qi = np.hstack(Psi), bdiag(Q)
    return Qi @ (Psi.T @ Psi / T) @ Qi / T


def bdiag(L):
    out = np.zeros((sum(a.shape[0] for a in L), sum(a.shape[1] for a in L)))
    r = c = 0
    for a in L:
        out[r:r + a.shape[0], c:c + a.shape[1]] = a
        r, c = r + a.shape[0], c + a.shape[1]
    return out


def ibasis(x, nk):
    """Monotone basis: cumulated cubic B-splines on [0, 1]."""
    x = min(max(x, 0.), 1 - 1e-12)
    t = np.r_[np.zeros(4), np.arange(1, nk + 1) / (nk + 1), np.ones(4)]
    B = ((t[:-1] <= x) & (x < t[1:])).astype(float)
    for m in range(2, 5):
        n = len(t) - m
        Bn = np.zeros(n)
        for i in range(n):
            a = (x - t[i]) / (t[i + m - 1] - t[i]) * B[i] if t[i + m - 1] > t[i] else 0
            c = (t[i + m] - x) / (t[i + m] - t[i + 1]) * B[i + 1] if t[i + m] > t[i + 1] else 0
            Bn[i] = a + c
        B = Bn
    out = np.cumsum(B[::-1])[::-1]
    out[0] = 1
    return out


class QVAR:
    """One estimated panel quantile VAR; every later step uses its sample."""

    def __init__(self, df, idv, tv, yvars, lags=1, quantiles=(.1, .5, .9), estimator="mg", exog=(), form="reduced", method="qr",
                 vce="", biascorr="", reps=200, crlags=None, mintime=0, factors=None, rmax=8, draws=5000, burn=2500, thin=1,
                 ownlag=0., prior=(.2, .5, 1e5, 1.), loose=False, knots=2, sqgrid=30, delta=1, seed=1, cb=None, fit=True):
        self.est, self.method, self.vce, self.bc = estimator, method, vce, biascorr
        self.rec = form == "recursive"
        self.taus = np.sort(np.array(quantiles, float))
        self.K, self.p, self.m = len(yvars), lags, len(exog)
        self.yvars, self.exog = list(yvars), list(exog)
        self.mset = dict(draws=draws, burn=burn, thin=thin, own=ownlag, prior=prior, loose=loose, knots=knots, L=sqgrid)
        self.reps, self.seed = reps, seed
        self.rng = np.random.default_rng(seed)
        self.pooled = estimator in FEFAM
        self._check()
        self._sample(df, idv, tv, crlags, mintime, delta)
        self.fac, self._memo = None, {}
        if estimator == "ife":
            if len(set(self.Ti)) > 1:
                raise ModelError("Interactive effects need a balanced panel (equal T for every unit).")
            self.fac = [factors if factors is not None else self._icfac(k, min(rmax, min(self.N, self.Ti[0]) - 1)) for k in range(self.K)]
        if fit:
            self._estimate(cb)

    # ------------------------------------------------------------ set-up
    def _check(self):
        e, m = self.est, self.method
        if self.K < 2:
            raise ModelError("Choose at least two variables.")
        if m != "qr" and self.pooled:
            raise ModelError("The Bayesian and SQVAR fits work unit by unit: use the mean-group, median-group or CCE estimator.")
        if self.vce and e != "fe":
            raise ModelError("The common-shock and bootstrap covariances are for the one-way fixed-effects estimator.")
        if self.vce == "boot" and self.bc:
            raise ModelError("The random-weighted bootstrap is not combined with the split-panel jackknife.")
        if self.bc and not self.pooled:
            raise ModelError("The split-panel jackknife is for the fixed-effects estimators.")
        if m == "bayes" and not 0 <= self.mset["burn"] < self.mset["draws"]:
            raise ModelError("The burn-in must be smaller than the number of draws.")

    def _sample(self, df, idv, tv, crlags, mintime, delta):
        K, p, m = self.K, self.p, self.m
        d = df[[idv, tv] + list(dict.fromkeys(self.yvars + self.exog))].copy()
        d = d[d[idv].notna() & d[tv].notna()]
        if d.duplicated([idv, tv]).any():
            raise ModelError("Repeated time values within a unit.")
        ids = np.sort(d[idv].unique())
        t = d[tv].to_numpy(float)
        T = int(round((t.max() - t.min()) / delta)) + 1
        i, j = np.searchsorted(ids, d[idv].to_numpy()), np.round((t - t.min()) / delta).astype(int)

        def W(v):
            A = np.full((T, len(ids)), np.nan)
            A[j, i] = d[v].to_numpy(float)
            return A

        def lag(A, l):
            B = np.full_like(A, np.nan)
            B[l:] = A[:len(A) - l] if l else A
            return B
        Y = [W(v) for v in self.yvars]
        X = [W(v) for v in self.exog]
        L = [lag(a, l) for l in range(1, p + 1) for a in Y]
        ok = np.isfinite(np.array(Y + L + X)).all(0)
        self.ncsa, self.crlags = 0, None
        C = []
        if self.est == "cce":
            anyu, tin = ok.any(0), np.isfinite(np.array(Y)).all(0)
            if not anyu.any():
                raise ModelError("No complete observation for the chosen variables.")
            self.crlags = int(np.floor(ok.sum(0)[anyu].mean() ** (1 / 3))) if crlags is None else crlags
            u = tin & anyu
            for a in Y + X:
                b = np.where(u, a, np.nan)
                n = np.isfinite(b).sum(1)
                mu = np.where(n > 0, np.nansum(b, 1) / np.maximum(n, 1), np.nan)
                cs = np.where(u, mu[:, None], np.nan)
                C += [lag(cs, l) for l in range(self.crlags + 1)]
            self.ncsa = len(C)
            ok &= np.isfinite(np.array(C)).all(0)
        kmax = 1 + K * p + m + self.ncsa + self.rec * (K - 1)
        self.mintime = mintime or max(10, 3 * kmax)
        use = ok.sum(0) >= self.mintime
        self.dropped = int(ok.sum(0)[~use].sum())
        ok &= use
        if not ok.any():
            raise ModelError(f"No unit has the {self.mintime} usable periods that this specification needs. Reduce the lags or the variables.")
        s = lambda A: A.T[ok.T]
        col = lambda Q: np.column_stack([s(a) for a in Q]) if Q else np.empty((ok.sum(), 0))
        self.Y, self.L, self.W = col(Y), col(L), col(X + C)
        self.mw = m + self.ncsa
        self.uid = np.repeat(np.arange(use.sum()), ok.sum(0)[use])
        self.ids = ids[use]
        tm = np.nonzero(ok.T)[1]
        self.t = t.min() + delta * tm
        self.tid = np.unique(tm, return_inverse=True)[1]
        self.Ti = ok.sum(0)[use]
        self.N, self.n = len(self.ids), len(self.Y)
        e = np.cumsum(self.Ti)
        self.sl = [slice(a, b) for a, b in zip(np.r_[0, e[:-1]], e)]
        self.delta = delta

    def X(self, k, rec=None, cons=True, sl=slice(None)):
        rec = self.rec if rec is None else rec
        P = [np.ones((len(self.Y[sl]), 1))] if cons else []
        P += [self.L[sl], self.W[sl]]
        if rec and k:
            P.append(self.Y[sl][:, :k])
        return ca(np.hstack(P))

    def names(self, k, cons=True, rec=None):
        rec = self.rec if rec is None else rec
        out = ["_cons"] if cons else []
        out += [f"L{l}.{v}" for l in range(1, self.p + 1) for v in self.yvars] + self.exog
        return out + ([f"{v} (same period)" for v in self.yvars[:k]] if rec else [])

    # -------------------------------------------------------- unit-level fits
    def _bprior(self, sl, k, rec):
        K, p = self.K, self.p
        p0, p1, p2, p3 = self.mset["prior"]
        Y, L = self.Y[sl], self.L[sl]
        s = []
        for j in range(K):
            Xj = ca(np.column_stack([np.ones(len(Y)), L[:, j::K]]))
            e = (Y[:, j] - Xj @ qr.rq(Xj, ca(Y[:, j]), .5)).std(ddof=1)
            s.append(e if e > 0 else 1.)
        pm, pv = [0.], [(p0 * p2) ** 2]
        for l in range(1, p + 1):
            for j in range(K):
                own = l == 1 and j == k
                pv.append((p0 * (1 if own else p1) / l ** p3 * s[k] / s[j]) ** 2)
                pm.append(self.mset["own"] if own else 0.)
        pv += [(p0 * p2) ** 2] * self.mw
        if rec:
            pv += [(p0 * p1 * s[k] / s[j]) ** 2 for j in range(k)]
        return np.r_[pm, np.zeros(len(pv) - len(pm))], np.array(pv)

    def _sqfit(self, X, y, ql):
        T, k = X.shape
        Nc, nk, L = k - 1, self.mset["knots"], self.mset["L"]
        lb = X[:, 1:].min(0)
        dl = X[:, 1:].max(0) - lb
        if dl.min() <= 0:
            raise ModelError("SQVAR: a regressor is constant within a unit; drop it.")
        C = (X[:, 1:] - lb) / (Nc * dl)
        C = np.column_stack([1 - C.sum(1), C])
        tl = np.arange(1, L + 1) / (L + 1)
        Bl = np.array([ibasis(t, nk) for t in tl])
        H = Bl.shape[1]
        P = k * H
        Z = np.vstack([np.kron(C, Bl[l]) for l in range(L)])
        yy, tv = np.tile(y, L), np.repeat(tl, T)
        gam = qr.rqc(ca(Z), yy, tv, np.array([j * H + h for j in range(k) for h in range(1, H)]))
        Gm = gam.reshape(k, H)
        B, A = np.empty((len(ql), k)), np.zeros((len(ql) * k, P))
        for g, t in enumerate(ql):
            bq = ibasis(t, nk)
            be = Gm @ bq
            al = (be[1:] - be[0]) / (Nc * dl)
            B[g] = np.r_[be[0] - lb @ al, al]
            for j in range(1, k):
                A[g * k + j, j * H:(j + 1) * H] = bq / (Nc * dl[j - 1])
                A[g * k + j, :H] = -bq / (Nc * dl[j - 1])
            A[g * k, :H] = bq
            A[g * k] -= lb @ A[g * k + 1:(g + 1) * k]
        ee = yy - Z @ gam
        Psi, J, tol = np.zeros((T, P)), np.zeros((P, P)), 1e-8 * (1 + np.abs(ee).max())
        for l in range(L):
            Zl, el = Z[l * T:(l + 1) * T], ee[l * T:(l + 1) * T]
            Psi += Zl * (tl[l] - (el <= tol))[:, None]
            d = hsdelta(el, tl[l])
            J += Zl.T @ (Zl * (np.abs(el) <= d)[:, None]) / (2 * d)
        return B, (Psi / L, J / (L * T), A)

    def _unit(self, sl, ql, rec, want_e=True):
        """All equations at the quantiles ql: list of (B, E, X, extra)."""
        out = []
        for k in range(self.K):
            X, y = self.X(k, rec, True, sl), ca(self.Y[sl][:, k])
            ex = None
            if self.method == "sqvar":
                B, ex = self._sqfit(X, y, ql)
            elif self.method == "bayes":
                pm, pv = self._bprior(sl, k, rec)
                s = self.mset
                ex = [qr.gibbs(X, y, t, pm, pv, s["draws"], s["burn"], s["thin"], s["loose"]) for t in ql]
                B, ex = np.array([D.mean(0) for D in ex]), np.hstack(ex)
            else:
                B = np.array([qr.rq(X, y, t) for t in ql])
            out.append((B, y[:, None] - X @ B.T, X, ex))
        return out

    def _ucov(self, fit, ql):
        if self.method == "bayes":
            return np.atleast_2d(np.cov(np.hstack([f[3] for f in fit]).T))
        if self.method == "sqvar":
            Psi = np.hstack([f[3][0] for f in fit])
            Ji, A = _inv(bdiag([f[3][1] for f in fit])), bdiag([f[3][2] for f in fit])
            return A @ Ji @ (Psi.T @ Psi / len(Psi)) @ Ji.T @ A.T / len(Psi)
        return jointcov([f[2] for f in fit for _ in ql], [f[1][:, g] for f in fit for g in range(len(ql))], list(ql) * self.K)

    def _keep(self):
        keep, pos = [], 0
        lo = 1 + self.K * self.p + self.m
        for k in range(self.K):
            nk = 1 + self.K * self.p + self.mw + (k if self.rec else 0)
            for _ in self.taus:
                keep += [pos + c for c in range(nk) if c < lo or c >= lo + self.ncsa]
                pos += nk
        return np.array(keep)

    # ------------------------------------------------------------ pooled fits
    def _dum(self, uid=None, tid=None):
        uid = self.uid if uid is None else uid
        D = (uid[:, None] == np.unique(uid)).astype(float)
        if tid is not None:
            D = np.hstack([D, (tid[:, None] == np.unique(tid)[1:]).astype(float)])
        return D

    def _dfit(self, X, y, uid, tid, tau, two):
        Z = ca(np.hstack([X, self._dum(uid, tid if two else None)]))
        b = qr.rq(Z, ca(y), tau)
        k, N = X.shape[1], len(np.unique(uid))
        return b[:k], b[k:k + N], np.r_[0, b[k + N:]].mean(), y - Z @ b

    def _ipc(self, Z, y, N, r):
        """Iterated principal components; the mean step is the same at every quantile, so it is kept."""
        key = (hash(Z.tobytes()), hash(y.tobytes()), N, r)
        if key not in self._memo:
            self._memo[key] = self._ipc0(Z, y, N, r)
        return self._memo[key]

    def _ipc0(self, Z, y, N, r):
        T = len(y) // N
        P = np.linalg.pinv(Z)
        th = P @ y
        if r <= 0:
            return th, np.empty((T, 0)), np.empty((N, 0)), y - Z @ th

        def pc(th):
            W = (y - Z @ th).reshape(N, T).T
            V = np.linalg.eigh(W @ W.T)[1][:, ::-1][:, :r]
            F = np.sqrt(T) * V
            return F, W.T @ F / T
        th = qr.ipc_loop(ca(Z), ca(y), ca(P), th, N, r)
        F, L = pc(th)
        return th, F, L, y - Z @ th - (F @ L.T).T.ravel()

    def _icfac(self, k, rmax):
        Z, y, N = self.X(k), self.Y[:, k], self.N
        T = len(y) // N
        ic = [np.log((self._ipc(Z, y, N, r)[3] ** 2).sum() / (N * T)) + r * (N + T) / (N * T) * np.log(min(N, T)) for r in range(rmax + 1)]
        return int(np.argmin(ic))

    def _ifefit(self, X, y, uid, tau, r, stash=False):
        N = len(np.unique(uid))
        n, T = len(y), len(y) // N
        Z = np.column_stack([np.ones(n), X])
        kz = Z.shape[1]
        th, F, L, em = self._ipc(Z, y, N, r)
        D = self._dum(uid)
        G = [D * np.tile(F[:, q], N)[:, None] for q in range(r)]
        ZG = ca(np.hstack([Z] + G))
        b = qr.rq(ZG, ca(y), tau)
        e = y - ZG @ b
        g = b[kz:].reshape(r, N).T
        alpha = b[0] + (g @ F.mean(0) if r else np.zeros(N))
        out = (b[1:kz], alpha, e)
        return out + (self._ifevar(Z, e, em, F, L, g, tau, N),) if stash else out

    def _ifevar(self, Z, mu, em, F, L, g, tau, N):
        n, kz = Z.shape
        T, r = n // N, F.shape[1]
        d = hsdelta(mu, tau)
        K = (np.abs(mu) <= d) / (2 * d)
        neg = mu <= 1e-8 * (1 + np.abs(mu).max())
        if r == 0:
            return (tau - neg)[:, None] * Z, _inv(Z.T @ (Z * K[:, None]) / n)
        Z3, K2, e2 = Z.reshape(N, T, kz), K.reshape(N, T), em[:, None]
        Wh = np.empty_like(Z3)
        for i in range(N):
            FK = F * K2[i][:, None]
            Wh[i] = Z3[i] - F @ _inv(F.T @ FK / T) @ (Z3[i].T @ FK / T).T
        Gm = _inv(L.T @ L / N)
        Ag = np.empty_like(Z3)
        for t in range(T):
            Ag[:, t] = L @ Gm @ ((Wh[:, t] * K2[:, [t]]).T @ g / N).T
        Agf, Whf = Ag.reshape(n, kz), Wh.reshape(n, kz)
        Phi = Agf.T @ Z / n
        MZ = np.einsum("ts,isk->itk", np.eye(T) - F @ _inv(F.T @ F) @ F.T, Z3)
        Zt = (MZ - np.einsum("ij,jtk->itk", L @ Gm @ L.T, MZ) / N).reshape(n, kz)
        V = (Zt * e2) @ _inv(Zt.T @ Zt / n) @ Phi.T + (tau - neg)[:, None] * Whf - Agf * e2
        return V, _inv(Whf.T @ (Whf * K[:, None]) / n)

    def _pfit(self, k, X, tau):
        """Slopes, unit intercepts, mean time effect, residuals, covariance piece."""
        y, two = self.Y[:, k], self.est == "twfe"
        if self.est == "ife":
            r = self.fac[k]
            b, a, e, st = self._ifefit(X, y, self.uid, tau, r, True)
            if self.bc:
                T, N = self.Ti[0], self.N
                f = lambda s: self._ifefit(X[s], y[s], self.uid[s], tau, r)[0]
                b = (3 * b - (f(self.tid < (T + 1) // 2) + f(self.tid >= T // 2)) / 2
                     - (f(self.uid < (N + 1) // 2) + f(self.uid >= N // 2)) / 2)
            return b, a, 0., e, st
        b, a, dl, e = self._dfit(X, y, self.uid, self.tid, tau, two)
        if self.bc and two:
            f = lambda s: self._dfit(X[s], y[s], self.uid[s], self.tid[s], tau, True)[0]
            T1 = (self.tid.max() + 1) // 2
            g = np.isin(self.uid, self.rng.permutation(self.N)[:self.N // 2])
            b = 3 * b - (f(self.tid < T1) + f(self.tid >= T1)) / 2 - (f(g) + f(~g)) / 2
        elif self.bc:
            h = np.concatenate([np.arange(T) < T // 2 for T in self.Ti])
            f1, f2 = (self._dfit(X[s], y[s], self.uid[s], None, tau, False) for s in (h, ~h))
            b, a = 2 * b - (f1[0] + f2[0]) / 2, 2 * a - (f1[1] + f2[1]) / 2
        return b, a, dl, e, None

    def _xtilde(self, X, e, tau):
        w = (np.abs(e) <= hsdelta(e, tau)).astype(float)
        if self.est == "twfe":
            return qr.twoway(ca(X), w, self.uid, self.tid, self.N, self.tid.max() + 1)
        out = X.copy()
        for s in self.sl:
            wi = w[s]
            out[s] -= wi @ X[s] / wi.sum() if wi.sum() > 0 else X[s].mean(0)
        return out

    def _cscov(self, Xs, Es, taus):
        """Common-shock robust covariance (Chiang, Galvao and Wei 2026)."""
        Psi, Gi = [], []
        for X, e, t in zip(Xs, Es, taus):
            h = max(.05, 1.06 * e.std(ddof=1) * self.N ** -.2)
            Kw = NORM.pdf(e / h) / h
            Xt = X.copy()
            for s in self.sl:
                f = Kw[s].sum()
                if f > 1e-12:
                    Xt[s] -= Kw[s] @ X[s] / f
            Psi.append(Xt * (t - (e <= 1e-8 * (1 + np.abs(e).max())))[:, None])
            G = X.T @ (Xt * Kw[:, None]) / len(e)
            Gi.append((G + G.T) / 2)
        Psi, Gi = np.hstack(Psi), bdiag([_inv(g) for g in Gi])
        n = np.bincount(self.tid)
        M = np.array([np.bincount(self.tid, c) for c in Psi.T]).T / n[:, None]
        M = M - M.mean(0)
        return Gi @ (M.T @ M / len(n)) @ Gi.T / len(n)

    def _gpx(self, reps, cb):
        """Random-weighted bootstrap (Galvao, Parker and Xiao 2024)."""
        Z = [ca(np.hstack([self.X(k, cons=False), self._dum()])) for k in range(self.K)]
        nk = [z.shape[1] - self.N for z in Z]

        def slopes(w):
            return np.concatenate([qr.rq(Z[k] * w[:, None], self.Y[:, k] * w, t)[:nk[k]] for k in range(self.K) for t in self.taus])
        b = slopes(np.ones(self.n))
        om = self.rng.exponential(size=(reps, self.N))
        D = []
        with ThreadPoolExecutor(4) as ex:
            for d in ex.map(lambda o: slopes(o[self.uid]), om):
                D.append(d)
                cb and cb(len(D) / reps)
        D = np.array(D) - b
        return D.T @ D / reps

    # -------------------------------------------------------------- estimation
    def _seed(self, plus=0):
        nb.seed_nb(self.seed + plus)

    def _estimate(self, cb=None):
        self._seed()
        self.alpha = None
        if not self.pooled:
            keep, B = self._keep(), []
            for i, s in enumerate(self.sl):
                f = self._unit(s, self.taus, self.rec)
                B.append(np.concatenate([x[0].ravel() for x in f])[keep])
                cb and cb((i + 1) / self.N)
            self.b_unit = B = np.array(B)
            if self.N == 1:
                self.b, V = B[0], self._ucov(f, self.taus)[np.ix_(keep, keep)]
            elif self.est == "mdg":
                self.b = np.median(B, 0)
                V = np.cov(np.array([np.median(B[self.rng.integers(0, self.N, self.N)], 0) for _ in range(self.reps)]).T)
            else:
                self.b, V = B.mean(0), np.cov(B.T) / self.N
        else:
            b, Zs, Xr, Es, tb, st, A = [], [], [], [], [], [], []
            tot = self.K * len(self.taus)
            for k in range(self.K):
                X = self.X(k, cons=False)
                for t in self.taus:
                    s, a, dl, e, p = self._pfit(k, X, t)
                    b.append(s)
                    A.append(a)
                    Es.append(e)
                    tb.append(t)
                    Xr.append(X)
                    st.append(p)
                    if self.est != "ife" and not self.vce:
                        Zs.append(self._xtilde(X, e, t))
                    cb and cb(len(b) / tot)
            self.b, self.b_unit, self.alpha = np.concatenate(b), None, np.array(A).T
            if self.vce == "boot":
                V = self._gpx(self.reps, cb)
            elif self.est == "ife":
                V = self._ifecov(st, True)
            elif self.vce == "cs":
                V = self._cscov(Xr, Es, tb)
            else:
                V = jointcov(Zs, Es, tb)
        self.V = (V + V.T) / 2
        # labels of the coefficients
        self.lab = [(k, g, r) for k in range(self.K) for g in range(len(self.taus)) for r in self.names(k, not self.pooled)]
        return self

    def _ifecov(self, st, drop):
        n = self.n
        V = np.hstack([s[0] for s in st])
        D = bdiag([s[1] for s in st])
        V = D @ (V.T @ V / n) @ D.T / n
        c, z = 0, []
        for s in st:
            z.append(c)
            c += len(s[1])
        if drop:
            keep = np.setdiff1d(np.arange(c), z)
            return V[np.ix_(keep, keep)]
        V[z], V[:, z] = 0, 0
        return V

    def _index(self, k, g, names):
        return [i for i, (a, b, r) in enumerate(self.lab) if a == k and b == g and r in names]

    # ------------------------------------------------------------ quantile IRF
    def _qlist(self, th, grid, idn):
        ql = list(grid) if idn in (2, 3) else []
        grows = np.arange(len(ql))
        gk = []
        for t in th:
            f = [g for g, x in enumerate(ql) if abs(x - t) < 1e-9]
            if not f:
                ql.append(t)
                f = [len(ql) - 1]
            gk.append(f[-1])
        return np.array(ql, float), np.array(gk), grows

    def _off(self, rec):
        return np.cumsum([0] + [1 + self.K * self.p + self.mw + (k if rec else 0) for k in range(self.K)])

    def _store(self, fit, off):
        C = np.zeros((len(fit[0][0]), off[-1]))
        for k, f in enumerate(fit):
            C[:, off[k]:off[k + 1]] = f[0]
        return C

    def _drawcst(self, d, off, G):
        C, pos = np.zeros((G, off[-1])), 0
        for k in range(self.K):
            n = (off[k + 1] - off[k]) * G
            C[:, off[k]:off[k + 1]] = d[pos:pos + n].reshape(G, -1)
            pos += n
        return C

    @staticmethod
    def _drawidx(n, cap=1000):
        return np.arange(n) if n <= cap else np.unique(np.floor(np.arange(cap) * (n - 1) / (cap - 1) + .5).astype(int))

    def _coexceed(self, E, th, dens):
        P = np.column_stack([(t - neg(E[:, k])) / f0(E[:, k], t, dens) for k, t in enumerate(th)])
        return qr._chol0(P.T @ P / len(P))

    def _pooled_store(self, ql, rec, gk, cb=None):
        off = self._off(rec)
        C, AU = np.zeros((len(ql), off[-1])), np.empty((self.K, len(ql), self.N))
        E, Xr, Zs, Es, tb, st = np.empty((self.n, self.K)), [], [], [], [], []
        z = np.zeros((self.n, 1))
        for k in range(self.K):
            X = self.X(k, rec, False)
            for g, t in enumerate(ql):
                s, a, dl, e, p = self._pfit(k, X, t)
                C[g, off[k]:off[k + 1]] = np.r_[a.mean() + dl, s]
                AU[k, g] = a
                Es.append(e)
                tb.append(t)
                st.append(p)
                Xr.append(np.hstack([z, X]))
                if self.est != "ife":
                    Zs.append(np.hstack([z, self._xtilde(X, e, t)]))
                if gk is not None and gk[k] == g:
                    E[:, k] = e
                cb and cb((k * len(ql) + g + 1) / (self.K * len(ql)))

        def cov():
            if self.est == "ife":
                return self._ifecov(st, False)
            return self._cscov(Xr, Es, tb) if self.vce == "cs" else jointcov(Zs, Es, tb)
        return C, off, E, AU, cov

    def irf(self, impulse=0, theta=.5, H=16, ident="coexceed", shocksize="sd", grid=CMGRID, aggregate=None, level=95, reps=500,
            unitbands=False, bands=True, density="powell", step=.001, lp=False, cb=None):
        self._seed(1)
        K, p, j, N = self.K, self.p, impulse, self.N
        th = np.broadcast_to(np.asarray(theta, float), (K,))
        idn, rec = IDENT[ident], ident in ("cm", "cmlr", "recursive")
        agg = aggregate or ("median" if self.est == "mdg" else "mean")
        if lp and (self.pooled or unitbands):
            raise ModelError("Local projections are computed unit by unit, for the mean-group, median-group and CCE estimators, without unit bands.")
        bands = bands and not (lp and N == 1)
        ssm, ssv = (1, np.nan) if shocksize == "sd" else (0, np.nan) if shocksize == "unit" else (2, float(shocksize))
        z = NORM.ppf(1 - (1 - level / 100) / 2)
        one = N == 1 or self.pooled
        dounit = unitbands or (one and bands)
        ql, gk, grows = self._qlist(th, grid, idn)
        shape = (K, H + 1)

        def path(C, off, wbar, P, sdj, h=H):
            return qr.qirf(C, off, gk, grows, K, p, self.mw, wbar, idn, P, j, h, ssm, ssv, sdj)

        def delta(C, off, wbar, P, sdj, V):
            return qr.qirf_delta(C, off, gk, grows, K, p, self.mw, wbar, idn, P, j, H, ssm, ssv, sdj, ca(V), step)
        try:
            if self.pooled:
                C, off, E, _, cov = self._pooled_store(ql, rec, gk, cb)
                P = np.zeros((K, K))
                if idn == 1:
                    P = self._coexceed(E, th, density)
                if idn == 4:
                    dm = lambda A: np.vstack([A[s] - A[s].mean(0) for s in self.sl])
                    X, Yd = dm(np.hstack([self.L, self.W])), dm(self.Y)
                    if self.est == "twfe":
                        X = np.hstack([X, (self.tid[:, None] == np.arange(1, self.tid.max() + 1)).astype(float)])
                    U = Yd - X @ np.linalg.lstsq(X, Yd, rcond=None)[0]
                    P = np.linalg.cholesky(U.T @ U / (len(U) - X.shape[1] - N))
                w, s = self.W.mean(0), self.Y[:, j].std(ddof=1)
                R = path(C, off, w, P, s)
                se = delta(C, off, w, P, s, cov()) if dounit else np.full(shape, np.nan)
                UR, US = R.reshape(1, -1), se.reshape(1, -1)
                G, lo, hi, dlo, dhi = R, R - z * se, R + z * se, R, R
            else:
                off = self._off(rec)
                UR, US, RD = np.empty((N, K * (H + 1))), np.full((N, K * (H + 1)), np.nan), None
                for i, sl in enumerate(self.sl):
                    f = self._unit(sl, ql, rec)
                    C, w, Y = self._store(f, off), self.W[sl].mean(0), self.Y[sl]
                    P = np.zeros((K, K))
                    if idn == 1:
                        P = self._coexceed(np.column_stack([f[k][1][:, gk[k]] for k in range(K)]), th, density)
                    if idn == 4:
                        X = np.hstack([np.ones((len(Y), 1)), self.L[sl], self.W[sl]])
                        U = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
                        P = np.linalg.cholesky(U.T @ U / (len(U) - X.shape[1]))
                    s = Y[:, j].std(ddof=1)
                    if lp:
                        R = self._lp(sl, path(C, off, w, P, s, 0)[:, 0], th, H)
                    else:
                        R = path(C, off, w, P, s)
                        if dounit and self.method == "bayes":
                            D = np.hstack([x[3] for x in f])
                            RD = np.array([path(self._drawcst(D[r], off, len(ql)), off, w, P, s).ravel() for r in self._drawidx(len(D))])
                            US[i] = RD.std(0, ddof=1)
                        elif dounit:
                            US[i] = delta(C, off, w, P, s, self._ucov(f, ql)).ravel()
                    UR[i] = R.ravel()
                    cb and cb((i + 1) / N)
                g = UR.mean(0) if agg == "mean" else np.median(UR, 0)
                sw = UR.std(0, ddof=1) if N > 1 else np.zeros(UR.shape[1])
                if N == 1:
                    lo, hi = g - z * US[0], g + z * US[0]
                    if RD is not None:
                        lo, hi = (np.quantile(RD, a, axis=0) for a in ((1 - level / 100) / 2, 1 - (1 - level / 100) / 2))
                elif agg == "mean":
                    lo, hi = g - z * sw / np.sqrt(N), g + z * sw / np.sqrt(N)
                else:
                    Bb = np.array([np.median(UR[self.rng.integers(0, N, N)], 0) for _ in range(reps)])
                    lo, hi = (np.quantile(Bb, a, axis=0) for a in ((1 - level / 100) / 2, 1 - (1 - level / 100) / 2))
                G, lo, hi, dlo, dhi = (np.reshape(x, shape) for x in (g, lo, hi, g - sw, g + sw))
        except np.linalg.LinAlgError:
            raise ModelError("The impact matrix is not positive definite for this specification; try another identification.")
        if not np.isfinite(UR).all():
            raise ModelError("The responses could not be computed for every unit; try another identification or fewer lags.")
        if not bands:
            lo = hi = np.full(shape, np.nan)
        return dict(irf=G, lo=lo, hi=hi, dlo=dlo, dhi=dhi, units=UR.reshape(-1, K, H + 1), units_se=US.reshape(-1, K, H + 1), H=H,
                    theta=th, ident=ident, impulse=j, level=level, bands=bands, aggregate=agg, lp=lp, one=one)

    def _lp(self, sl, s, th, H):
        """Local projections of one unit (Montes-Rojas 2019; Jorda 2005)."""
        K, Y, t = self.K, self.Y[sl], self.t[sl]
        X0 = np.hstack([np.ones((len(Y), 1)), Y, self.L[sl][:, :K * (self.p - 1)], self.W[sl]])
        R = np.zeros((K, H + 1))
        R[:, 0] = s
        for h in range(1, H + 1):
            r = np.where(np.abs(t[h:] - t[:-h] - h * self.delta) < 1e-6 * self.delta)[0]
            if len(r) < X0.shape[1] + 5:
                raise ModelError(f"Local projection at horizon {h}: too few periods. Choose a shorter horizon.")
            X = ca(X0[r])
            for k in range(K):
                R[k, h] = qr.rq(X, Y[r + h, k], th[k])[1:K + 1] @ s
        return R

    def fevd(self, theta=.5, H=12, ident="coexceed", grid=CMGRID, density="powell", cb=None):
        """Pseudo variance decomposition; units x response x step x shock."""
        if ident == "recursive":
            raise ModelError("The variance decomposition needs orthogonal unit-variance shocks: the recursive option does not give them.")
        K = self.K
        U = [self.irf(j, theta, H, ident, "unit", grid, bands=False, density=density, cb=cb and (lambda x, j=j: cb((j + x) / K)))["units"]
             for j in range(K)]
        C = np.cumsum(np.stack(U, -1) ** 2, 2)
        return C / C.sum(-1, keepdims=True)

    # --------------------------------------------------------------- forecasts
    def forecast(self, unit=0, H=8, theta=.5, scenario=None, origin=None, density=False, reps=1000, fgrid=None, level=95, bands=True,
                 step=.001, cb=None):
        if self.est in ("cce", "twfe", "ife"):
            raise ModelError("Forecasts are not available for the CCE, two-way and interactive-effects estimators: their future common effects are unknown.")
        self._seed(2)
        K, p, rec, N = self.K, self.p, self.rec, self.N
        S = np.tile(np.broadcast_to(np.asarray(theta, float), (K,)), (H, 1))
        ns = 0
        if scenario is not None and len(scenario):
            sc = np.asarray(scenario, float)[:H]
            ns = len(sc)
            S[:ns] = sc
        if not ((S > 0) & (S < 1)).all():
            raise ModelError("Quantiles must lie strictly between 0 and 1.")
        ql = np.unique(S)
        GK = np.searchsorted(ql, S)
        fg = np.arange(1, 40) / 40 if fgrid is None else np.asarray(fgrid, float)
        z = NORM.ppf(1 - (1 - level / 100) / 2)
        out = dict(path=S, nscen=ns, H=H, level=level, bands=bands, unit=unit)
        FA = np.empty((N, K, H + 1))
        if self.pooled:
            C0, off, _, AU, cov = self._pooled_store(ql, rec, None, cb)
        for i, sl in enumerate(self.sl):
            Y, L, t = self.Y[sl], self.L[sl], self.t[sl]
            r0 = len(Y) - 1
            if i == unit and origin is not None:
                r = np.where(np.abs(t - origin) < 1e-6)[0]
                if not len(r):
                    raise ModelError("That origin is not in the estimation sample of the unit.")
                r0 = r[0]
            hist = np.vstack([Y[r0]] + [L[r0, l * K:(l + 1) * K] for l in range(p - 1)])
            w = self.W[sl][r0]
            if self.pooled:
                C = C0.copy()
                C[:, off[:-1]] = AU[:, :, i].T
            else:
                f = self._unit(sl, ql, rec)
                off = self._off(rec)
                C = self._store(f, off)
            R = FA[i] = qr.fcpath(C, off, GK, hist, K, p, self.mw, rec, w)
            if i == unit:
                lo = hi = np.full_like(R, np.nan)
                if bands and self.method == "bayes" and not self.pooled:
                    D = np.hstack([x[3] for x in f])
                    Q = np.array([qr.fcpath(self._drawcst(D[r], off, len(ql)), off, GK, hist, K, p, self.mw, rec, w)
                                  for r in self._drawidx(len(D))])
                    lo, hi = np.quantile(Q, (1 - level / 100) / 2, axis=0), np.quantile(Q, 1 - (1 - level / 100) / 2, axis=0)
                elif bands:
                    V = cov() if self.pooled else self._ucov(f, ql)
                    se = qr.fcdelta(C, off, GK, hist, K, p, self.mw, rec, w, ca(V), step)
                    lo, hi = R - z * se, R + z * se
                out.update(fc=R, lo=lo, hi=hi, origin=t[r0], hist_t=t[:r0 + 1], hist=Y[:r0 + 1])
                if density:
                    if self.pooled:
                        Cg, _, _, Ag, _ = self._pooled_store(fg, rec, None)
                        Cg[:, off[:-1]] = Ag[:, :, i].T
                    else:
                        Cg = self._store(self._unit(sl, fg, rec), off)
                    Q = qr.fcsim(Cg, off, H, hist, K, p, self.mw, rec, w, reps, self.seed)
                    out["pct"] = np.quantile(Q, PCT, axis=0).transpose(1, 2, 0)
            if not self.pooled and cb:
                cb((i + 1) / N)
        out["units"] = FA
        return out

    # ------------------------------------------------------------------- tests
    def residuals(self):
        E = np.empty((self.n, self.K, len(self.taus)))
        self._seed()
        if self.pooled:
            for k in range(self.K):
                X = self.X(k, cons=False)
                bc, self.bc = self.bc, ""
                for g, t in enumerate(self.taus):
                    E[:, k, g] = self._pfit(k, X, t)[3]
                self.bc = bc
        else:
            for s in self.sl:
                for k, f in enumerate(self._unit(s, self.taus, self.rec)):
                    E[s, k] = f[1]
        return E

    def test_cd(self, scores=False):
        """Pesaran (2015) CD on residuals or quantile scores; rows: equation, quantile."""
        E = self.residuals()
        if scores:
            E = self.taus - np.stack([neg(E[:, k]) for k in range(self.K)], 1)
        A = np.full((self.tid.max() + 1, self.N), np.nan)
        R = np.full((self.K * len(self.taus), 4), np.nan)
        for c in range(len(R)):
            B = A.copy()
            B[self.tid, self.uid] = E[:, c // len(self.taus), c % len(self.taus)]
            s = rs = n = 0
            for i in range(self.N - 1):
                for j in range(i + 1, self.N):
                    ok = ~np.isnan(B[:, i] + B[:, j])
                    T = ok.sum()
                    if T >= 3:
                        a, b = B[ok, i], B[ok, j]
                        if np.ptp(a) <= 1e-12 * np.abs(a).max() or np.ptp(b) <= 1e-12 * np.abs(b).max():
                            continue                     # a constant series has no correlation
                        a, b = a - a.mean(), b - b.mean()
                        d = np.sqrt((a @ a) * (b @ b))
                        if d > 0:
                            r = a @ b / d
                            s, rs, n = s + np.sqrt(T) * r, rs + r, n + 1
            if n:
                cd = s / np.sqrt(n)
                R[c] = cd, 2 * NORM.sf(abs(cd)), rs / n, n
        return R

    def test_homogeneity(self):
        """Swamy-type slope homogeneity: S, df, p, Delta, p(Delta)."""
        if self.pooled:
            raise ModelError("The homogeneity test needs unit-by-unit estimates: use the mean-group, median-group or CCE estimator.")
        if self.N < 2:
            raise ModelError("At least two units are needed.")
        R, lo = [], 1 + self.K * self.p + self.m
        for k in range(self.K):
            for t in self.taus:
                B, Vi = [], []
                for s in self.sl:
                    X, y = self.X(k, sl=s), ca(self.Y[s][:, k])
                    b = qr.rq(X, y, t)
                    ix = [c for c in range(1, X.shape[1]) if c < lo or c >= lo + self.ncsa]
                    V = jointcov([X], [y - X @ b], [t])[np.ix_(ix, ix)]
                    B.append(b[ix])
                    d = np.sqrt(np.diag(V))
                    full = (d > 0).all() and np.linalg.matrix_rank(V / np.outer(d, d), hermitian=True) == len(ix)
                    Vi.append(_inv(V) if full else V * np.nan)
                if np.isnan(Vi).any():      # the statistic would depend on the generalized inverse
                    R.append([np.nan] * 5)
                    continue
                bw = _inv(sum(Vi)) @ sum(v @ b for v, b in zip(Vi, B))
                S = sum((b - bw) @ v @ (b - bw) for v, b in zip(Vi, B))
                df = len(bw) * (self.N - 1)
                D = (S - df) / np.sqrt(2 * df)
                R.append([S, df, CHI2.sf(S, df), D, 2 * NORM.sf(abs(D))])
        return np.array(R)

    def _wald(self, d, V):
        r = np.linalg.matrix_rank(V, hermitian=True)
        if r < len(d):      # fewer units than restrictions: the statistic would depend on the generalized inverse
            return [np.nan, r, np.nan, len(d)]
        W = d @ np.linalg.solve(V, d)
        return [W, r, CHI2.sf(W, r), len(d)]

    def test_equality(self, g1=0, g2=-1):
        """Equal slopes at two quantiles; one row per equation and a joint row."""
        if self.vce == "boot":
            raise ModelError("The bootstrap covariance is established for one quantile at a time; this test compares two.")
        g2 = g2 % len(self.taus)
        if g1 == g2:
            raise ModelError("Choose two different quantiles.")
        R, a1, a2 = [], [], []
        f = lambda i1, i2: self._wald(self.b[i1] - self.b[i2], self.V[np.ix_(i1, i1)] + self.V[np.ix_(i2, i2)]
                                      - self.V[np.ix_(i1, i2)] - self.V[np.ix_(i2, i1)])
        for k in range(self.K):
            nm = set(self.names(k, False))
            i1, i2 = self._index(k, g1, nm), self._index(k, g2, nm)
            a1, a2 = a1 + i1, a2 + i2
            R.append(f(i1, i2))
        return np.array(R + [f(a1, a2)])

    def test_granger(self):
        """Quantile Granger non-causality: cause, effect, quantile index (-1 = all), W, df, p, restrictions."""
        R = []
        for c in range(self.K):
            nm = {f"L{l}.{self.yvars[c]}" for l in range(1, self.p + 1)}
            for e in range(self.K):
                if c == e:
                    continue
                al = []
                for g in range(len(self.taus)):
                    ix = self._index(e, g, nm)
                    al += ix
                    R.append([c, e, g] + self._wald(self.b[ix], self.V[np.ix_(ix, ix)]))
                R.append([c, e, -1] + (self._wald(self.b[al], self.V[np.ix_(al, al)]) if self.vce != "boot" else [np.nan] * 4))
        return np.array(R)

    def heterog(self, irf, Z, response=1, H=3, robust=True):
        """Second stage: cumulated unit responses on unit characteristics (N x q)."""
        if self.N < 3 or len(irf["units"]) != self.N:
            raise ModelError("The heterogeneity analysis needs the responses of at least three units.")
        cum = irf["units"][:, response, :H + 1].sum(1)
        Z = np.asarray(Z, float)
        ok = np.isfinite(Z).all(1)
        X, y = np.column_stack([Z[ok], np.ones(ok.sum())]), cum[ok]
        n, k = X.shape
        if n <= k:
            raise ModelError("More characteristics than units allow.")
        if np.linalg.matrix_rank(X) < k:
            raise ModelError("The characteristics are collinear or do not vary across units.")
        XXi = np.linalg.inv(X.T @ X)
        b = XXi @ X.T @ y
        u = y - X @ b
        V = XXi @ (X.T @ (X * u[:, None] ** 2)) @ XXi * n / (n - k) if robust else XXi * (u @ u) / (n - k)
        se = np.sqrt(np.diag(V))
        t = b / se
        tc = stats.t.ppf(.975, n - k)
        return dict(b=b, V=V, se=se, t=t, p=2 * stats.t.sf(np.abs(t), n - k), lo=b - tc * se, hi=b + tc * se,
                    r2=1 - u @ u / ((y - y.mean()) ** 2).sum(), n=n, df=n - k, cum=cum, H=H, response=response)


def lagselect(df, idv, tv, yvars, maxlag=4, quantiles=(.1, .5, .9), exog=(), estimator="mg", delta=1):
    """BIC of Ando, Hoshino and Tsay (2026), averaged over units."""
    K, R = len(yvars), []
    q = QVAR(df, idv, tv, yvars, maxlag, quantiles, "fe" if estimator == "fe" else "mg", exog, mintime=1, delta=delta, fit=False)
    L = q.L
    for p in range(1, maxlag + 1):
        q.L, q.p, tot = L[:, :K * p], p, 0
        for sl in ([slice(None)] if estimator == "fe" else q.sl):
            for k in range(K):
                X = q.X(k, cons=estimator != "fe", sl=sl)
                y, T, loss = ca(q.Y[sl][:, k]), len(X), 0
                for t in q.taus:
                    u = q._dfit(X, y, q.uid, None, t, False)[3] if estimator == "fe" else y - X @ qr.rq(X, y, t)
                    loss += (u * (t - (u < 0))).sum()
                tot += (np.log(loss / (len(q.taus) * T)) + X.shape[1] * np.log(T) / (2 * T)) / (1 if estimator == "fe" else q.N)
        R.append(tot)
    return np.array(R)
