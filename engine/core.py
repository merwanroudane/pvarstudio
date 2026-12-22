"""Panel VARs under cross-sectional dependence, frequentist engine.

Python version of the Stata package xtpsvarcsd by Dr Merwan Roudane
(merwanroudane920@gmail.com, https://github.com/merwanroudane).
Wide data: T x (K*N) array, one block of K columns per unit, NaN where unobserved.
"""
import numpy as np
from scipy import stats

NORM, CHI2 = stats.norm, stats.chi2


class ModelError(ValueError):
    """A message meant for the researcher."""


# ---------------------------------------------------------------- utilities
def wide(df, idv, tv, cols, delta=1):
    d = df[[idv, tv] + list(cols)].dropna()
    if d.empty:
        raise ModelError("No complete observation for the chosen variables.")
    if d.duplicated([idv, tv]).any():
        raise ModelError("Repeated time values within a unit.")
    ids = np.sort(d[idv].unique())
    t = d[tv].to_numpy(float)
    tmin = t.min()
    T = int(round((t.max() - tmin) / delta)) + 1
    K = len(cols)
    Y = np.full((T, K * len(ids)), np.nan)
    i = np.searchsorted(ids, d[idv].to_numpy())
    j = np.round((t - tmin) / delta).astype(int)
    V = d[list(cols)].to_numpy(float)
    for k in range(K):
        Y[j, i * K + k] = V[:, k]
    return Y, ids, tmin + delta * np.arange(T), K


def blk(Y, i, K):
    return Y[:, i * K:(i + 1) * K]


def eqc(j, K, N):
    return j + K * np.arange(N)


def syminv(A):
    A = (A + A.T) / 2
    try:
        R = np.linalg.inv(A)
        if np.all(np.isfinite(R)) and np.linalg.cond(A) < 1e15:
            return (R + R.T) / 2
    except np.linalg.LinAlgError:
        pass
    return np.linalg.pinv(A, hermitian=True)


def chol(S):
    A = (S + S.T) / 2
    for j in range(9):
        try:
            return np.linalg.cholesky(A + (0 if j == 0 else np.trace(A) / len(A) * 10.0 ** (j - 13)) * np.eye(len(A)))
        except np.linalg.LinAlgError:
            continue
    return np.full_like(A, np.nan)


def reg(Y, p, det):
    T, K = Y.shape
    if T <= p:
        return np.empty((0, K)), np.empty((0, det + K * p)), np.empty(0, int)
    y = Y[p:]
    tix = np.arange(p, T)
    Z = []
    if det >= 1:
        Z.append(np.ones((T - p, 1)))
    if det >= 2:
        Z.append((tix + 1.0)[:, None])
    Z += [Y[p - j:T - j] for j in range(1, p + 1)]
    Z = np.hstack(Z) if Z else np.empty((T - p, 0))
    ok = ~(np.isnan(y).any(1) | np.isnan(Z).any(1))
    return y[ok], Z[ok], tix[ok]


def ols(y, Z, dof):
    ZZi = syminv(Z.T @ Z)
    F = (ZZi @ (Z.T @ y)).T
    U = y - Z @ F.T
    return F, U, U.T @ U / (len(y) - Z.shape[1] if dof else len(y)), ZZi


def comp(A):
    K = A.shape[0]
    p = A.shape[1] // K
    return A if p == 1 else np.vstack([A, np.eye(K * (p - 1), K * p)])


def maxroot(A):
    if not np.isfinite(A).all():
        return np.nan
    return np.abs(np.linalg.eigvals(comp(A))).max()


def vma(A, H):
    K = A.shape[0]
    p = A.shape[1] // K
    X = np.zeros((H + 1, K, K))
    X[0] = np.eye(K)
    for h in range(1, H + 1):
        for j in range(1, min(p, h) + 1):
            X[h] += X[h - j] @ A[:, (j - 1) * K:j * K]
    return X


def irfrow(A, B, H, cum=None):
    """Structural responses, flattened: shock, response, step (step fastest)."""
    R = (vma(A, H) @ B).transpose(2, 1, 0)
    if cum is not None and np.any(cum):
        c = np.asarray(cum, bool)
        R = R.copy()
        R[:, c] = np.cumsum(R[:, c], axis=2)
    return R.reshape(-1)


def irfkey(S, K, H):
    m, j, h = np.meshgrid(np.arange(S), np.arange(K), np.arange(H + 1), indexing="ij")
    return np.column_stack([m.ravel(), j.ravel(), h.ravel()])


def q(X, p):
    return np.nanquantile(X, p, axis=0)


def sd(X):
    return X.std(axis=0, ddof=1)


def cd_test(E):
    """Pesaran CD: statistic, p-value, mean correlation, mean absolute correlation."""
    N = E.shape[1]
    s = s0 = sa = n = 0
    full = not np.isnan(E).any()
    if N < 2:
        return np.full(4, np.nan)
    if full:
        with np.errstate(all="ignore"):
            c = np.corrcoef(E.T)[np.triu_indices(N, 1)]
        v = np.sqrt(len(E) / len(c)) * c.sum()
        return np.array([v, 2 * NORM.sf(abs(v)), c.mean(), np.abs(c).mean()])
    for i in range(N - 1):
        for j in range(i + 1, N):
            P = E[:, [i, j]]
            P = P[~np.isnan(P).any(1)]
            if len(P) >= 4:
                with np.errstate(all="ignore"):
                    c = np.corrcoef(P.T)[0, 1]
                if np.isfinite(c):
                    s += np.sqrt(len(P)) * c
                    s0 += c
                    sa += abs(c)
                    n += 1
    if n == 0:
        return np.full(4, np.nan)
    s /= np.sqrt(n)
    return np.array([s, 2 * NORM.sf(abs(s)), s0 / n, sa / n])


# ------------------------------------------------- long-run covariances, factors
def kw(k, x):
    a = abs(x)
    if k == "parzen":
        return 1 - 6 * a ** 2 + 6 * a ** 3 if a <= .5 else (2 * (1 - a) ** 3 if a <= 1 else 0.)
    if k == "bartlett":
        return max(1 - a, 0.)
    if a < 1e-10:
        return 1.
    z = 6 * np.pi * a / 5
    return 3 / z ** 2 * (np.sin(z) / z - np.cos(z))


def lrv(a, b, bw, kern):
    T = len(a)
    Om = a.T @ b / T
    De = Om.copy()
    jm = T - 1 if kern == "qs" else min(T - 1, int(np.ceil(bw)))
    for j in range(1, jm + 1):
        w = kw(kern, j / bw)
        if w != 0:
            G1 = a[j:].T @ b[:T - j] / T
            Om = Om + w * (G1 + a[:T - j].T @ b[j:] / T)
            De = De + w * G1
    return Om, De


def pca(X, k):
    T = len(X)
    if T <= X.shape[1]:
        ev, V = np.linalg.eigh(X @ X.T)
        ev, V = ev[::-1], V[:, ::-1]
        f = np.sqrt(T) * V[:, :k]
    else:
        ev, V = np.linalg.eigh(X.T @ X)
        ev, V = ev[::-1], V[:, ::-1]
        f = X @ V[:, :k]
        if k:
            f = np.sqrt(T) * f / np.sqrt((f ** 2).sum(0))
    # sign convention: loadings positive on average
    lam = f.T @ X / T
    sg = np.where(lam.sum(1) < 0, -1., 1.)
    return f * sg, lam * sg[:, None], ev


IC_NAMES = ["PCp1", "PCp2", "PCp3", "ICp1", "ICp2", "ICp3"]


def bai_ng(X, kmax):
    T, M = X.shape
    ev = np.maximum(pca(X, 0)[2], 0)
    C2, g = min(M, T), (M + T) / (M * T)
    pen = np.array([g * np.log(M * T / (M + T)), g * np.log(C2), np.log(C2) / C2])
    a = ev.sum()
    s2 = (a - ev[:kmax].sum()) / (M * T)
    R = np.empty((kmax + 1, 6))
    for k in range(kmax + 1):
        V = (a - ev[:k].sum()) / (M * T)
        R[k, :3] = V + k * s2 * pen
        R[k, 3:] = np.log(V) + k * pen
    return R, R.argmin(0)


# ------------------------------------------------------------- lag selection
CRIT = ["AIC", "BIC", "HQ", "GTOS"]


def lag_select(Y, pmax, det, crit):
    K = Y.shape[1]
    ld = np.full(pmax + 1, np.nan)
    T = 0
    for p in range(pmax, 0, -1):
        y, Z, _ = reg(Y[pmax - p:], p, det)
        if len(y) > Z.shape[1] + K:
            ld[p] = np.log(np.linalg.det(ols(y, Z, 0)[2]))
            T = len(y)
    if T == 0:
        return 1
    if crit == "GTOS":
        for p in range(pmax, 1, -1):
            if np.isfinite(ld[p]) and np.isfinite(ld[p - 1]):
                if CHI2.sf((T - det - K * p) * (ld[p - 1] - ld[p]), K * K) < .10:
                    return p
        return 1
    c = {"AIC": 2, "BIC": np.log(T), "HQ": 2 * np.log(np.log(T))}[crit]
    v = [ld[p] + K * (K * p + det) / T * c for p in range(1, pmax + 1)]
    return 1 if np.isnan(v).all() else int(np.nanargmin(v)) + 1


def lagsel(Y, ids, K, pmax=4, det=1):
    N = len(ids)
    U = np.array([[(~np.isnan(blk(Y, i, K)).any(1)).sum()] +
                  [lag_select(blk(Y, i, K), pmax, det, c) for c in CRIT] for i in range(N)])
    counts = np.array([[(U[:, c + 1] == p).sum() for c in range(4)] for p in range(1, pmax + 1)])
    return dict(units=U, counts=counts, mean=U[:, 1:].mean(0))


# ----------------------------------------------------------------- CSD report
def puy(E, Y, m, p, det):
    """Pesaran, Ullah and Yamagata (2008) bias-adjusted LM, exact traces."""
    if np.isnan(E).any():
        return np.full(2, np.nan)
    T, N = E.shape
    k = det + m * p
    v = T - k
    if v <= 8 or N < 2:
        return np.full(2, np.nan)
    Q = []
    for i in range(N):
        Z = reg(blk(Y, i, m), p, det)[1]
        Q.append(Z @ np.linalg.cholesky(syminv(Z.T @ Z)) if k else np.zeros((T, 1)))
    C = E.T @ E
    d = np.sqrt(np.diag(C))
    C = C / np.outer(d, d)
    a2 = 3 * (((v - 8) * (v + 2) + 24) / ((v + 2) * (v - 2) * (v - 4))) ** 2
    a1 = a2 - 1 / v ** 2
    s, r = 0., T - 2 * k
    for i in range(N - 1):
        for j in range(i + 1, N):
            G = Q[i].T @ Q[j]
            t1 = (G ** 2).sum()
            t2 = ((G.T @ G) ** 2).sum()
            mu = (r + t1) / v
            s += (v * C[i, j] ** 2 - mu) / np.sqrt((r + t1) ** 2 * a1 + 2 * (r + t2) * a2)
    s *= np.sqrt(2 / (N * (N - 1)))
    return np.array([s, 2 * NORM.sf(abs(s))])


def csd(Y, ids, K, p=1, det=1, kmax=5):
    N = len(ids)
    U = np.full_like(Y, np.nan)
    for i in range(N):
        y, Z, tix = reg(blk(Y, i, K), p, det)
        if len(y) > Z.shape[1] + 1:
            U[np.ix_(tix, np.arange(i * K, (i + 1) * K))] = ols(y, Z, 0)[1] if Z.shape[1] else y
    Uc = U[p:]
    R = np.array([np.r_[cd_test(Y[:, eqc(j, K, N)]), cd_test(Uc[:, eqc(j, K, N)]),
                        puy(Uc[:, eqc(j, K, N)], Y, K, p, det)] for j in range(K)])
    out = dict(cd=R, resid=Uc)
    if not np.isnan(Uc).any():
        out["ic"], out["khat"] = bai_ng(Uc, min(kmax, len(Uc) - 1, Uc.shape[1] - 1))
    return out


# ---------------------------------------------------------------- Huang (2008)
FM = {"ols": 1, "fm": 2, "ufm": 3, "aug": 4}


def _fmunit(Y, p, det, kern, bw, meth, f):
    T, m = Y.shape
    n = T - p - 1
    y0, y1 = Y[p + 1:], Y[p:-1]
    d1 = y1 - Y[p - 1:-2]
    z = [Y[p + 1 - h:T - h] - Y[p - h:T - h - 1] for h in range(1, p)]
    if f is not None and f.shape[1]:
        z.append(f)
    z = np.hstack(z) if z else np.empty((n, 0))
    if det:
        D = np.ones((n, 1)) if det == 1 else np.column_stack([np.ones(n), np.arange(1., n + 1)])
        M = lambda x: x - D @ np.linalg.lstsq(D, x, rcond=None)[0]
        y0, y1, d1 = M(y0), M(y1), M(d1)
        if z.shape[1]:
            z = M(z)
    W = np.hstack([z, y1])
    Wi = syminv(W.T @ W)
    WY = W.T @ y0
    F = (Wi @ WY).T
    e = y0 - W @ F.T
    nit = 0
    if meth > 1:
        Od, Dd = lrv(d1, d1, bw, kern)
        Oi = syminv(Od)
        num = d1.T @ y1 - n * Dd
        while True:
            Fo = F
            Ox, _ = lrv(e, d1, bw, kern)
            Mm = WY.copy()
            Mm[z.shape[1]:] -= (Ox @ Oi @ num).T
            F = (Wi @ Mm).T
            e = y0 - W @ F.T
            nit += 1
            if meth != 3 or nit >= 30 or (nit > 1 and np.abs(F - Fo).max() < .001):
                break
    return F, e, Wi, nit


def vecm2var(Js, A, p):
    m = len(A)
    R = np.zeros((m, m * p))
    R[:, :m] = A
    for h in range(p - 1):
        R[:, h * m:(h + 1) * m] += Js[:, h * m:(h + 1) * m]
        R[:, (h + 1) * m:(h + 2) * m] -= Js[:, h * m:(h + 1) * m]
    return R


def fmvar(Y, ids, tt, K, p=1, det=1, method="fm", factors="ICp2", kmax=5, kern="parzen",
          bw=5., H=10, level=95):
    if np.isnan(Y).any():
        raise ModelError("fmvar requires a balanced panel without gaps.")
    N, m, meth = len(ids), K, FM[method]
    nc, nt = m * p, len(Y) - p - 1
    if nt < nc + det + m + 3:
        raise ModelError("Not enough time periods for this number of lags.")
    C, SE = np.empty((N, m * nc)), np.empty((N, m * nc))
    X, its, Sx = np.empty((nt, m * N)), np.zeros(N), np.empty((N, m, m))
    for i in range(N):
        F, x, Wi, _ = _fmunit(blk(Y, i, m), p, det, kern, bw, 1, None)
        X[:, i * m:(i + 1) * m] = x
        S = x.T @ x / (nt - nc - det)
        C[i], Sx[i], SE[i] = F.ravel(), S, np.sqrt(np.kron(np.diag(S), np.diag(Wi)))
    IC, khat = bai_ng(X, min(kmax, nt - 1, m * N - 1))
    k = int(khat[IC_NAMES.index(factors)]) if isinstance(factors, str) else int(factors)
    f, lam, ev = pca(X, k)
    if meth > 1:
        for i in range(N):
            F, x, Wi, its[i] = _fmunit(blk(Y, i, m), p, det, kern, bw, 2 if meth == 4 else meth, f if meth == 4 else None)
            if meth == 4 and k > 0:
                S = x.T @ x / (nt - nc - det - k)
                c0 = (p - 1) * m
                e = x + f @ F[:, c0:c0 + k].T
                keep = np.r_[np.arange(c0), np.arange(c0 + k, c0 + k + m)]
                SE[i] = np.sqrt(np.outer(np.diag(S), np.diag(Wi)))[:, keep].ravel()
                F = F[:, keep]
                X[:, i * m:(i + 1) * m] = e
                Sx[i] = e.T @ e / (nt - nc - det)
            else:
                X[:, i * m:(i + 1) * m] = x
                Sx[i] = x.T @ x / (nt - nc - det)
                SE[i] = np.sqrt(np.kron(np.diag(Sx[i]), np.diag(Wi)))
            C[i] = F.ravel()
        f, lam, ev = pca(X, k)
    b = C.mean(0)
    V = (C - b).T @ (C - b) / (N * (N - 1))
    E = X - f @ lam
    cd = np.array([np.r_[cd_test(X[:, eqc(j, m, N)]), cd_test(E[:, eqc(j, m, N)])] for j in range(m)])
    Au, rt, Ir = np.empty((N, m, nc)), np.empty(N), np.empty((N, m * m * (H + 1)))
    for i in range(N):
        R = C[i].reshape(m, -1)
        Au[i] = vecm2var(R[:, :(p - 1) * m], R[:, (p - 1) * m:], p)
        rt[i] = maxroot(Au[i])
        Ir[i] = irfrow(Au[i], chol(Sx[i]), H)
    z = NORM.ppf(1 - (100 - level) / 200)
    th, se = Ir.mean(0), sd(Ir) / np.sqrt(N)
    return dict(b=b, V=V, b_units=C, se_units=SE, A_units=Au, Sigma_units=Sx, ic=IC, khat=khat, cd=cd,
                irf=np.column_stack([irfkey(m, m, H), th, th - z * se, th + z * se, se, q(Ir, .5), q(Ir, .25), q(Ir, .75)]),
                irf_units=Ir, roots=rt, iterations=its, k=k, factors=f, loadings=lam.T, ftime=tt[p + 1:],
                evshare=ev[:10] / ev.sum(), Teff=nt)


# -------------------------------------------------------------- Pedroni (2013)
def ident(S, A, typ):
    if typ == "short":
        return chol(S)
    K = len(A)
    R1 = np.eye(K) - sum(A[:, j * K:(j + 1) * K] for j in range(A.shape[1] // K))
    F1 = np.linalg.inv(R1)
    return R1 @ chol(F1 @ S @ F1.T)


def fevd_unit(r, lam, K, S, H):
    Q = np.cumsum(r.reshape(S, K, H + 1) ** 2, axis=2)
    sh = Q / Q.sum(0)
    out = [sh]
    if lam is not None:
        out += [sh * lam[:, None, None] ** 2, sh * (1 - lam[:, None, None] ** 2)]
    return np.stack([o.reshape(-1) for o in out], 1)


def svar(Y, ids, tt, K, p=0, pmax=4, crit="GTOS", typ="long", H=20, cum=None, qlo=.25, qhi=.75,
         mint=0, X=None, At=None):
    N, T = len(ids), len(Y)
    mint = mint or max(10, 3 * K + 4)
    Z = Y.copy()
    for i in range(N):
        Yi = blk(Z, i, K)
        Yi[np.isnan(Yi).any(1)] = np.nan
        with np.errstate(all="ignore"):
            Yi -= np.nansum(Yi, 0) / (~np.isnan(Yi[:, 0])).sum()
    zb = np.full((T, K), np.nan)
    for j in range(K):
        a = Z[:, eqc(j, K, N)]
        n = (~np.isnan(a)).sum(1)
        with np.errstate(all="ignore"):
            zb[:, j] = np.where(n > 0, np.nansum(a, 1) / n, np.nan)

    def fit(D):
        pi = p if p > 0 else lag_select(D, pmax, 0, crit)
        y, W, tix = reg(D, pi, 0)
        if len(y) <= W.shape[1] + K:
            return None
        F, U, S, _ = ols(y, W, 1)
        try:
            B = ident(S, F, typ)
            e = U @ np.linalg.inv(B).T
        except np.linalg.LinAlgError:
            return None
        return (pi, F, B, e, tix) if np.isfinite(B).all() else None

    c = fit(zb)
    if c is None:
        raise ModelError("The common VAR cannot be estimated; reduce the number of lags.")
    pb, F, B, e, tix = c
    eb = np.full((T, K), np.nan)
    eb[tix] = e
    Rbar = irfrow(F, B, H, cum)
    m = K * K * (H + 1)
    R, L, pl = np.full((N, m), np.nan), np.full((N, K), np.nan), np.full(N, np.nan)
    for i in range(N):
        Yi = blk(Z, i, K)
        if (~np.isnan(Yi).any(1)).sum() < mint:
            continue
        c = fit(Yi)
        if c is None:
            continue
        pl[i], F, B, e, tix = c
        for j in range(K):
            P = np.column_stack([e[:, j], eb[tix, j]])
            P = P[~np.isnan(P).any(1)]
            if len(P) > 3:
                L[i, j] = np.corrcoef(P.T)[0, 1]
        R[i] = irfrow(F, B, H, cum)
    ok = np.isfinite(R).all(1) & np.isfinite(L).all(1)
    n = int(ok.sum())
    if n < 2:
        raise ModelError("Fewer than two units could be estimated; reduce the number of lags.")
    w = lambda l: np.repeat(l, K * (H + 1), axis=-1)
    Rc, Ri = R * w(L), R * w(np.sqrt(np.maximum(1 - L ** 2, 0)))
    FE = sum(fevd_unit(R[i], L[i], K, K, H) for i in np.where(ok)[0]) / n
    key = irfkey(K, K, H)
    tab = lambda D: np.column_stack([key, q(D[ok], .5), q(D[ok], qlo), q(D[ok], qhi), D[ok].mean(0), sd(D[ok]) / np.sqrt(n)])
    Lk = L[ok]
    out = dict(irf=tab(R), irf_common=tab(Rc), irf_idio=tab(Ri), irf_bar=np.column_stack([key, Rbar]),
               fevd=np.column_stack([key, FE]), lam=L, lags=pl, pbar=pb, n=n, commonshocks=eb, irf_units=R,
               lamsum=np.column_stack([Lk.mean(0), q(Lk, .5), q(Lk, .25), q(Lk, .75), Lk.min(0), Lk.max(0), (Lk ** 2).mean(0)]))
    if X is not None:
        o2 = ok & np.isfinite(X).all(1)
        G = np.column_stack([np.ones(o2.sum()), X[o2]])
        if len(G) <= G.shape[1]:
            raise ModelError("Too few units for the covariate regression.")
        Bq = np.linalg.lstsq(G, np.hstack([R[o2], L[o2]]), rcond=None)[0]
        rows = []
        for a, at in enumerate(At):
            d = np.r_[1, at] @ Bq
            l = np.clip(d[m:], -1, 1)
            r = d[:m]
            rows.append(np.column_stack([np.full(m, a), key, r, r * w(l), r * w(np.sqrt(1 - l ** 2))]))
        out["fitted"] = np.vstack(rows)
    return out


def profiles(X):
    """Quartile profiles of the covariates, the others at their mean."""
    out = []
    for j in range(X.shape[1]):
        for p in (.25, .75):
            a = np.nanmean(X, 0)
            a[j] = np.nanquantile(X[:, j], p)
            out.append(a)
    return np.array(out)


# ------------------------------------ Empting, Ozturk, Maxand and Wagner (2026)
def _lq(M):
    Q, r = np.linalg.qr(M.T)
    s = np.sign(np.diag(r))
    s[s == 0] = 1
    return (Q * s).T


def _q1(eps, pr, K1, rot, B0):
    K = eps.shape[1]
    U, s, Vt = np.linalg.svd(eps.T @ pr / len(eps))
    M1 = Vt[:K1, :K1].T * s[:K1]
    if rot == "nq":
        a, _, b = np.linalg.svd(M1)
        W = (a @ b).T
    elif rot == "jl":
        W = _lq(M1).T
    elif rot == "lt":
        W = _lq(U[:K1, :K1]).T
    else:
        B = B0 @ U
        M1 = B[:K1, :K1] - B[:K1, K1:] @ np.linalg.solve(B[K1:, K1:], B[K1:, :K1]) if K1 < K else B
        W = _lq(M1).T
    return U[:, :K1] @ W, s[:K1]


def _roots3(A):
    N, K, Kp = A.shape
    if Kp > K:
        A = np.concatenate([A, np.broadcast_to(np.eye(Kp - K, Kp), (N, Kp - K, Kp))], 1)
    return np.abs(np.linalg.eigvals(A)).max(1)


def _pmg(Y3, PR, p, det, dof, K1, rot, pool, H, cum, Psi=None, dl=None):
    """Y3: N x (p+T) x K, PR: N x T x L or None."""
    N, TT, K = Y3.shape
    T = TT - p
    nz = det + K * p
    Z = np.empty((N, T, nz))
    if det >= 1:
        Z[:, :, 0] = 1
    if det >= 2:
        Z[:, :, 1] = np.arange(p + 1, TT + 1)
    for j in range(1, p + 1):
        Z[:, :, det + (j - 1) * K:det + j * K] = Y3[:, p - j:TT - j]
    y = Y3[:, p:]
    Zt = Z.transpose(0, 2, 1)
    F = np.linalg.solve(Zt @ Z, Zt @ y).transpose(0, 2, 1)
    U = y - Z @ F.transpose(0, 2, 1)
    S = U.transpose(0, 2, 1) @ U / (T - nz if dof else T)
    B0 = np.linalg.cholesky(S)
    d = None
    if PR is None:
        Bm = B0[:, :, :K1]
    else:
        E = U @ np.linalg.inv(B0).transpose(0, 2, 1)
        if pool:
            Q1, d = _q1(E.reshape(-1, K), PR.reshape(N * T, -1), K1, rot, B0.mean(0))
            Bm = B0 @ Q1
        else:
            Bm = np.empty((N, K, K1))
            for i in range(N):
                Q1, d = _q1(E[i], PR[i], K1, rot, B0[i])
                Bm[i] = B0[i] @ Q1
    if Psi is not None:
        if len(dl) == 1:
            F = F - Psi
        else:
            r0 = _roots3(F[:, :, det:])
            todo = r0 < 1
            for x in dl:
                if not todo.any():
                    break
                G = F - x * Psi
                good = todo.copy()
                good[todo] = _roots3(G[todo][:, :, det:]) < 1
                F = np.where(good[:, None, None], G, F)
                todo &= ~good
    A = F[:, :, det:]
    X = np.zeros((H + 1, N, K, K))
    X[0] = np.eye(K)
    for h in range(1, H + 1):
        for j in range(1, min(p, h) + 1):
            X[h] += X[h - j] @ A[:, :, (j - 1) * K:j * K]
    R = (X @ Bm).transpose(1, 3, 2, 0)
    if cum is not None and np.any(cum):
        c = np.asarray(cum, bool)
        R = R.copy()
        R[:, :, c] = np.cumsum(R[:, :, c], 3)
    return F, U, R.reshape(N, -1), Bm, d


def _pbb(rng, Y3, PR, p, det, dof, K1, rot, pool, H, cum, F, U, Psi, dl, bt, bi, reps, prog=None):
    N, TT, K = Y3.shape
    T = TT - p
    Um = np.stack([U[:, s:T - bt + s + 1].mean(1) for s in range(bt)], 1) if bt > 0 else None
    m = K * K1 * (H + 1)
    BS, FS, g = np.full((reps, m), np.nan), np.zeros_like(F), 0
    A = F[:, :, det:].transpose(0, 2, 1)
    Dt = np.zeros((N, T, K))
    if det >= 1:
        Dt += F[:, None, :, 0]
    if det >= 2:
        Dt += np.arange(p + 1, TT + 1)[None, :, None] * F[:, None, :, 1]
    for r in range(reps):
        if bt > 0:
            st = np.floor(rng.random(int(np.ceil(T / bt))) * (T - bt + 1)).astype(int)
            ts = (st[:, None] + np.arange(bt)).ravel()[:T]
            s = np.tile(np.arange(bt), len(st))[:T]
        else:
            ts = np.arange(T)
        if bi > 0:
            st = np.floor(rng.random(int(np.ceil(N / bi))) * N).astype(int)
            iu = (st[:, None] + np.arange(bi)).ravel()[:N] % N
        else:
            iu = np.arange(N)
        Us = U[iu][:, ts] - (Um[iu][:, s] if bt > 0 else U[iu].mean(1, keepdims=True))
        Ps = None if PR is None else PR[iu][:, ts]
        Ys = Y3.copy()
        D = Dt + Us
        x = np.concatenate([Y3[:, p - j] for j in range(1, p + 1)], 1)[:, None, :]
        for t in range(T):
            D[:, t] += (x @ A)[:, 0]
            x = np.concatenate([D[:, t:t + 1], x[:, :, :K * (p - 1)]], 2)
        Ys[:, p:] = D
        try:
            Fs, _, R, _, _ = _pmg(Ys, Ps, p, det, dof, K1, rot, pool, H, cum, Psi, dl)
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(R).all():
            BS[r] = R.mean(0)
            FS += Fs
            g += 1
        if prog is not None:
            prog[0] += 1
    return BS, FS / max(g, 1)


def proxy(Y, ids, K, PR=None, p=1, det=1, dof=1, shocks=None, rot="nq", pool=True, H=20, cum=None,
          reps=500, tblock=None, iblock=None, bias="none", breps=None, hall=False, level=95, seed=1, prog=None):
    if np.isnan(Y).any():
        raise ModelError("proxy requires a balanced panel without gaps.")
    N, T = len(ids), len(Y) - p
    if T <= det + K * p + K:
        raise ModelError("Not enough time periods for this number of lags.")
    Y3 = Y.reshape(len(Y), N, K).transpose(1, 0, 2)
    P3 = None
    if PR is not None:
        L = PR.shape[1] // N
        P3 = PR[p:].reshape(T, N, L).transpose(1, 0, 2)
        if np.isnan(P3).any():
            raise ModelError("The proxy variables have missing values in the estimation sample.")
    K1 = shocks or (min(L, K) if PR is not None else K)
    if K1 > K or (PR is not None and K1 > L):
        raise ModelError("More shocks than proxies or variables.")
    bt = max(1, int(np.floor(T / 10 + .5))) if tblock is None else tblock
    bi = (max(1, int(np.floor(N / 10 + .5))) if N >= 10 else 1) if iblock is None else iblock
    if bt > T or bi > N:
        raise ModelError("Bootstrap blocks are longer than the sample.")
    rng = np.random.default_rng(seed)
    a = (p, det, dof, K1, rot, pool)
    F, U, R, Bm, d = _pmg(Y3, P3, *a, H, cum)
    F2, Psi, dl = F, None, None
    if bias != "none" and reps > 0:
        if bias == "kilian":
            dl = np.ones(101)
            for i in range(1, 101):
                dl[i] = dl[i - 1] * (100 - i) / 100
            dl = dl[:100]
        else:
            dl = np.ones(1)
        _, FS = _pbb(rng, Y3, P3, *a, 0, cum, F, U, None, None, bt, bi, breps or max(50, reps), prog)
        Psi = FS - F
        F2, U, R, Bm, d = _pmg(Y3, P3, *a, H, cum, Psi, dl)
    th, al, z = R.mean(0), (100 - level) / 200, NORM.ppf(1 - (100 - level) / 200)
    m = len(th)
    lo = hi = bse = np.full(m, np.nan)
    BS = None
    if reps > 0:
        BS, _ = _pbb(rng, Y3, P3, *a, H, cum, F2, U, Psi, dl, bt, bi, reps, prog)
        BS = BS[np.isfinite(BS).all(1)]
        lo, hi, bse = q(BS, al), q(BS, 1 - al), sd(BS)
        if hall:
            lo, hi = 2 * th - hi, 2 * th - lo
    s = sd(R) / np.sqrt(N)
    if reps == 0:
        lo, hi = th - z * s, th + z * s
    cols = [irfkey(K1, K, H), th, lo, hi, bse, th - z * s, th + z * s, q(R, al), q(R, 1 - al)]
    F2f = F2.reshape(N, -1)
    out = dict(irf=np.column_stack(cols), irf_units=R, b=F2f.mean(0), b_units=F2f, V=np.cov(F2f.T) / N, K1=K1,
               B=Bm.mean(0), B_se=sd(Bm) / np.sqrt(N), strength=d, roots=_roots3(F2[:, :, det:]), tblock=bt, iblock=bi,
               cd=np.array([cd_test(U[:, :, j].T) for j in range(K)]), T=T, reps=0 if BS is None else len(BS))
    if K1 == K:
        out["fevd"] = np.column_stack([irfkey(K, K, H), sum(fevd_unit(r, None, K, K, H) for r in R) / N])
    return out


# ------------------------------------------------- Nazlioglu and Karul (2024)
def causality(Y, ids, K, meth="panic", det=1, factors="ICp2", kmax=5, p=0, pmax=4, crit="BIC", d=1, mle=False):
    N, m = len(ids), K
    if meth != "none" and np.isnan(Y).any():
        raise ModelError("Factor removal requires a balanced panel without gaps.")
    dv = np.broadcast_to(np.asarray(d), (N,)).astype(int)
    out = dict(k=0)
    E = Y
    if meth != "none":
        z = np.diff(Y, axis=0)
        if det == 2:
            z = z - z.mean(0)
        if meth == "panic":
            out["ic"], out["khat"] = bai_ng(z, min(kmax, len(Y) - 2, z.shape[1] - 1))
            k = int(out["khat"][IC_NAMES.index(factors)]) if isinstance(factors, str) else int(factors)
            f, l, _ = pca(z, k)
        else:
            k = m
            f = np.column_stack([z[:, eqc(j, m, N)].mean(1) for j in range(m)])
            l = syminv(f.T @ f) @ (f.T @ z)
        out["k"] = k
        E = np.cumsum(z - f @ l, axis=0)
    pl = np.array([p if p > 0 else lag_select(blk(E, i, m), pmax, det, crit) for i in range(N)])
    fits = []
    for i in range(N):
        y, Z, _ = reg(blk(E, i, m), pl[i] + dv[i], det)
        fits.append(None if len(y) <= Z.shape[1] + 1 else ols(y, Z, 0 if mle else 1))
    R, Un = [], []
    for e in range(m):
        for c in range(m):
            if c == e:
                continue
            w = np.full((N, 2), np.nan)
            for i in range(N):
                if fits[i] is None:
                    continue
                F, _, S, ZZi = fits[i]
                ix = det + np.arange(pl[i]) * m + c
                b = F[e, ix]
                W = b @ syminv(S[e, e] * ZZi[np.ix_(ix, ix)]) @ b
                w[i] = W, CHI2.sf(W, pl[i])
            pv = np.maximum(w[~np.isnan(w[:, 1]), 1], 1e-300)
            n = len(pv)
            if n == 0:
                R.append([c, e] + [np.nan] * 4 + [0, np.nan])
            else:
                P = -2 * np.log(pv).sum()
                Pm = (P - 2 * n) / np.sqrt(4 * n)
                R.append([c, e, P, CHI2.sf(P, 2 * n), Pm, NORM.sf(Pm), n, (pv < .05).mean()])
            Un.append(w)
    dY = np.diff(Y, axis=0)
    out.update(table=np.array(R), units=np.column_stack([pl, dv] + Un),
               cd=np.array([cd_test(dY[:, eqc(e, m, N)]) for e in range(m)]))
    return out


# ------------------------------------------------------------- Rebucci (2010)
def _iv(Yi, p):
    d = np.diff(Yi, axis=0)
    T = len(Yi)
    e = d[p:]
    D = np.hstack([d[p - j:T - 1 - j] for j in range(1, p + 1)])
    W = np.hstack([Yi[p - 1:T - 2]] + [d[p - j:T - 1 - j] for j in range(2, p + 1)])
    ok = ~(np.isnan(e).any(1) | np.isnan(D).any(1) | np.isnan(W).any(1))
    return e[ok], D[ok], W[ok]


def pool(Y, ids, K, p=1, robust=False, H=10, cum=None, level=95):
    N, T, kk = len(ids), len(Y), K * p
    C, Su, dat = np.full((N, K * kk), np.nan), np.full((N, K, K), np.nan), [None] * N
    XX, XY, WX, WY, WW = (np.zeros((kk, kk)), np.zeros((kk, K)), np.zeros((kk, kk)), np.zeros((kk, K)), np.zeros((kk, kk)))
    n = ng = niv = 0
    ivd = []
    for i in range(N):
        y, Z, tix = reg(blk(Y, i, K), p, 0)
        if len(y) <= kk + 1:
            continue
        y, Z = y - y.mean(0), Z - Z.mean(0)
        dat[i] = (y, Z, tix)
        XX += Z.T @ Z
        XY += Z.T @ y
        n += len(y)
        ng += 1
        if len(y) > kk + 1 + K:
            F, U, S, _ = ols(y, Z, 0)
            C[i], Su[i] = F.ravel(), S * len(y) / (len(y) - kk - 1)
        if T - 1 - p > 0:
            e, D, W = _iv(blk(Y, i, K), p)
            if len(e):
                WX += W.T @ D
                WY += W.T @ e
                WW += W.T @ W
                niv += len(e)
                ivd.append((e, D))
    ok = np.isfinite(C).all(1)
    if ok.sum() < 2:
        raise ModelError("Fewer than two units have enough observations.")
    ZZi = syminv(XX)
    F = ZZi @ XY
    S, M = np.zeros((K, K)), np.zeros((K * kk, K * kk))
    for dd in dat:
        if dd is None:
            continue
        U = dd[0] - dd[1] @ F
        S += U.T @ U
        G = (dd[1].T @ U).T.ravel()
        M += np.outer(G, G)
    S /= n - ng - kk
    bread = np.kron(np.eye(K), ZZi)
    Vfe = ng / (ng - 1) * bread @ M @ bread if robust else np.kron(S, ZZi)
    bfe = F.T.ravel()
    Ck = C[ok]
    bmg = Ck.mean(0)
    Vmg = (Ck - bmg).T @ (Ck - bmg) / (len(Ck) * (len(Ck) - 1))
    biv, Viv = np.full(K * kk, np.nan), np.full((K * kk, K * kk), np.nan)
    if niv > kk and np.linalg.matrix_rank(WX) == kk:
        P = np.linalg.inv(WX)
        Fi = P @ WY
        biv = Fi.T.ravel()
        DD = sum((e - D @ Fi).T @ (e - D @ Fi) for e, D in ivd)
        Q = P @ WW @ P.T
        Viv = np.kron(DD / (niv - kk), (Q + Q.T) / 2)
    # Hausman comparison of MG and FE on the positive part of the variance difference
    Vd = Vmg - Vfe
    ev, Vec = np.linalg.eigh((Vd + Vd.T) / 2)
    pos = ev > 1e-10 * max(np.abs(ev).max(), 1e-300)
    dfh = int(pos.sum())
    dq = Vec[:, pos].T @ (bmg - bfe)
    h = float((dq ** 2 / ev[pos]).sum()) if dfh else np.nan
    rt, R = np.full(N, np.nan), np.full((N, K * K * (H + 1)), np.nan)
    U = np.full_like(Y, np.nan)
    Ws, Wb, Wl = 0, 0, {}
    for i in np.where(ok)[0]:
        A = C[i].reshape(K, -1)
        rt[i] = maxroot(A)
        R[i] = irfrow(A, chol(Su[i]), H, cum)
        y, Z, tix = dat[i]
        Wl[i] = np.kron(syminv(Su[i]), Z.T @ Z)
        Ws = Ws + Wl[i]
        Wb = Wb + Wl[i] @ C[i]
        U[np.ix_(tix, np.arange(i * K, (i + 1) * K))] = y - Z @ A.T
    bw = syminv(Ws) @ Wb
    hs = sum((C[i] - bw) @ Wl[i] @ (C[i] - bw) for i in Wl)
    dfs = len(bfe) * (int(ok.sum()) - 1)
    Rf = irfrow(bfe.reshape(K, -1), chol(S), H, cum)
    D = R[ok]
    th, se = D.mean(0), sd(D) / np.sqrt(len(D))
    z = NORM.ppf(1 - (100 - level) / 200)
    dl = (hs - dfs) / np.sqrt(2 * dfs)
    return dict(irf=np.column_stack([irfkey(K, K, H), th, th - z * se, th + z * se, se, q(D, .5), Rf]), irf_units=R,
                b_fe=bfe, V_fe=Vfe, b_mg=bmg, V_mg=Vmg, b_iv=biv, V_iv=Viv, b_units=C, roots=rt,
                hausman=h, hausman_df=dfh, hausman_p=CHI2.sf(h, dfh) if dfh else np.nan, hausman_pd=dfh == len(bfe),
                swamy=hs, swamy_df=dfs, swamy_p=CHI2.sf(hs, dfs), delta=dl, delta_p=2 * NORM.sf(abs(dl)),
                root_mg=maxroot(bmg.reshape(K, -1)), root_fe=maxroot(bfe.reshape(K, -1)), nobs=n, n=int(ok.sum()),
                cd=np.array([cd_test(U[p:, eqc(j, K, N)]) for j in range(K)]))
