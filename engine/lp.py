"""Panel local projections: fixed effects, split-panel jackknife, pooled, random effects, first differences, IV and GMM.

Matches the Stata commands xtlp (Mei, Sheng and Shi) and locproj, and the panel functions of the R package lpirfs.
Data are units x periods arrays with NaN for missing cells, so leads and lags respect gaps in time.
"""
import numpy as np
from scipy import stats
from .core import ModelError

TRANSF = {"level": "Level: y(t+h)", "cdiff": "Cumulative change: y(t+h) − y(t−1)", "diff": "Change: y(t+h) − y(t+h−1)", "csum": "Cumulative sum: y(t) + … + y(t+h)"}


def lag(a, l):
    """l-th lag (negative: lead) along the periods."""
    o = np.full(a.shape, np.nan)
    if l == 0:
        return a.astype(float).copy()
    if abs(l) >= a.shape[1]:
        return o
    if l > 0:
        o[:, l:] = a[:, :-l]
    else:
        o[:, :l] = a[:, -l:]
    return o


def transf(y, h, how):
    if how == "level":
        return lag(y, -h)
    if how == "diff":
        return lag(y, -h) - lag(y, 1 - h)
    if how == "cdiff":
        return lag(y, -h) - lag(y, 1)
    return sum(lag(y, -k) for k in range(h + 1))


def hp(x, lam):
    """Cycle of the Hodrick and Prescott filter, unit by unit; needs a run of observations without gaps."""
    o = np.full(x.shape, np.nan)
    for i, r in enumerate(x):
        k = np.where(np.isfinite(r))[0]
        if len(k) < 4:
            continue
        if k[-1] - k[0] + 1 != len(k):
            raise ModelError("The HP filter needs a state variable without gaps inside a unit.")
        D = np.diff(np.eye(len(k)), 2, axis=0)
        o[i, k] = r[k] - np.linalg.solve(np.eye(len(k)) + lam * D.T @ D, r[k])
    return o


def state(z, gamma, hpf=None, lagged=True, standardize=False):
    """Probability of the second state, as in lpirfs: exp(-g z) / (1 + exp(-g z)), so low values of z give the second state."""
    if hpf:
        z = hp(z, hpf)
    if hpf or standardize:
        z = (z - np.nanmean(z)) / np.nanstd(z, ddof=1)
    f = 1 / (1 + np.exp(np.clip(gamma * z, -700, 700)))
    return lag(f, 1) if lagged else f


def _codes(a):
    return np.unique(a, return_inverse=True)[1]


def _means(Z, g, n):
    return np.stack([np.bincount(g, c, n) for c in Z.T], 1) / np.bincount(g, minlength=n)[:, None]


def demean(Z, i, t, eff):
    """Removes unit and time means; two-way by the exact projection on the smaller set of dummies."""
    if eff == "none":
        return Z - Z.mean(0)
    if eff == "time":
        i, eff = t, "id"
    i = _codes(i)
    n = i.max() + 1
    Z = Z - _means(Z, i, n)[i]
    if eff == "id":
        return Z
    t = _codes(t)
    D = np.eye(t.max() + 1)[t]
    D = D - _means(D, i, n)[i]
    b = np.linalg.lstsq(D.T @ D, D.T @ Z, rcond=1e-11)[0]
    return Z - D @ b


def _nested(c, k):
    """Is c constant inside each level of k?"""
    k = _codes(k)
    c = _codes(c)
    n = k.max() + 1
    lo, hi = np.full(n, c.max() + 1), np.full(n, -1)
    np.minimum.at(lo, k, c)
    np.maximum.at(hi, k, c)
    return bool((lo == hi).all())


def _absorbed(i, t, cl, eff):
    """Degrees of freedom used by the effects and the constant, given the clusters (rule of reghdfe)."""
    n, T = len(np.unique(i)), len(np.unique(t))
    if eff == "none":
        return 0, 1
    if eff == "time":
        ne = any(_nested(c, t) for c in cl)
        return (0, 1) if ne else (T, 0)
    a = any(_nested(c, i) for c in cl)
    if eff == "id":
        return (0, 1) if a else (n, 0)
    b = any(_nested(c, t) for c in cl)
    ri, rt = n if a else (1 if b else 0), T if b else 1
    return (n - ri) + (T - rt), int(a or b)


def _sum(S, c):
    c = _codes(c)
    return np.stack([np.bincount(c, x) for x in S.T], 1)


def meat(S, vce, i, t, cl, L=None):
    """Covariance of the sum of the scores S. Returns the matrix and the number of clusters or periods."""
    if vce == "robust":
        return S.T @ S, len(S)
    if vce == "dk":
        tt = np.arange(t.min(), t.max() + 1)
        H = np.zeros((len(tt), S.shape[1]))
        np.add.at(H, t - t.min(), S)
        H = H[np.isin(tt, t)]
        T = len(H)
        L = min(int(4 * (T / 100) ** (2 / 9)) if L is None else L, T - 1)
        O = H.T @ H
        for j in range(1, L + 1):
            G = H[j:].T @ H[:-j]
            O = O + (1 - j / (L + 1)) * (G + G.T)
        return O, T
    A = _sum(S, cl[0])
    if len(cl) == 1:
        return A.T @ A, len(A)
    B = _sum(S, cl[1])
    c = _codes(cl[0]) * (_codes(cl[1]).max() + 1) + _codes(cl[1])
    C = _sum(S, c)
    return A.T @ A + B.T @ B - C.T @ C, min(len(A), len(B))


def _psd(V, s):
    """Repair of Cameron, Gelbach and Miller for a covariance that is not positive semidefinite."""
    W = V * np.outer(s, s)
    l, U = np.linalg.eigh((W + W.T) / 2)
    return (U * np.maximum(l, 0)) @ U.T / np.outer(s, s) if l.min() < 0 else V


def _inv(A, msg="The regressors are collinear at horizon %d. Drop a regressor or shorten the horizon."):
    d = np.sqrt(np.diag(A))
    if not (d > 0).all():
        raise np.linalg.LinAlgError
    B = A / np.outer(d, d)
    if np.linalg.cond(B) > 1e13:
        raise np.linalg.LinAlgError
    return np.linalg.inv(B) / np.outer(d, d)


def fit(y, X, i, t, eff="id", method="fe", Z=None, nz=0, vce="cluster", cl=None, L=None, small=True, scc=False):
    """One regression. X: regressors, the first nz of them instrumented by Z when Z is given.
    Returns b, V, and the pieces needed for joint inference: scores times the bread and the small-sample factor."""
    n, K = X.shape
    cl = [i] if cl is None else cl
    ii, tt = _codes(i), _codes(t)
    N, T = ii.max() + 1, tt.max() + 1
    out = {}
    if method == "re":
        A = demean(np.column_stack([y, X]), i, t, "id")
        X1 = np.column_stack([X, np.ones(n)])
        k = (A[:, 1:] ** 2).sum(0) > 1e-10 * (X - X.mean(0)).__pow__(2).sum(0)
        bw = np.linalg.lstsq(A[:, 1:][:, k], A[:, 0], rcond=None)[0]
        se2 = ((A[:, 0] - A[:, 1:][:, k] @ bw) ** 2).sum() / (n - N - k.sum())
        Mb, Ti = _means(np.column_stack([y, X1]), ii, N), np.bincount(ii)
        if N <= K + 1:
            raise ModelError("Random effects need more units than regressors.")
        bb = np.linalg.lstsq(Mb[:, 1:], Mb[:, 0], rcond=None)[0]
        su2 = max(0., ((Mb[:, 0] - Mb[:, 1:] @ bb) ** 2).sum() / (N - K - 1) - se2 * (1 / Ti).mean())
        th = 1 - np.sqrt(se2 / (Ti * su2 + se2))
        W = np.column_stack([y, X1]) - th[ii][:, None] * Mb[ii]
        yd, Xd, eff, out["theta"], out["su"], out["se"] = W[:, 0], W[:, 1:], "raw", th, np.sqrt(su2), np.sqrt(se2)
    elif method == "between":
        Mb = _means(np.column_stack([y, X]), ii, N)
        yd, Xd, eff = Mb[:, 0] - Mb[:, 0].mean(), Mb[:, 1:] - Mb[:, 1:].mean(0), "none"
        i = t = np.arange(N)
        cl, n = [i], N
        vce = "robust" if vce != "unadjusted" else vce
    else:
        A = demean(np.column_stack([y, X] + ([Z] if Z is not None else [])), i, t, eff)
        yd, Xd, Zd = A[:, 0], A[:, 1:K + 1], A[:, K + 1:]
    q = Xd.shape[1]
    D = Xd
    if Z is not None:
        W = np.column_stack([Zd, Xd[:, nz:]])
        P = _inv(W.T @ W)
        F = P @ (W.T @ Xd[:, :nz])
        Xh = np.column_stack([W @ F, Xd[:, nz:]])
        B = _inv(Xh.T @ Xh)
        b = B @ (Xh.T @ yd)
        D = Xh
    else:
        B = _inv(Xd.T @ Xd)
        b = B @ (Xd.T @ yd)
    if method == "spj":
        r = np.empty(n)
        o = np.lexsort((t, i))
        c = np.bincount(ii)
        r[o] = np.concatenate([np.arange(m) for m in c])
        a = r < ((c + 1) // 2)[ii]
        Xs = np.empty_like(Xd)
        bs = []
        for s in (a, ~a):
            A = demean(np.column_stack([y, X])[s], i[s], t[s], eff)
            Xs[s] = A[:, 1:]
            bs.append(_inv(A[:, 1:].T @ A[:, 1:]) @ (A[:, 1:].T @ A[:, 0]))
        b, D = 2 * b - .5 * (bs[0] + bs[1]), 2 * Xd - Xs
    e = yd - Xd @ b
    ab = {"id": N, "twoway": N + T - 1, "time": T, "none": 1, "raw": 0}[eff]
    dfc = n - ab - q
    if dfc <= 0:
        raise ModelError("Too few observations for the number of regressors and effects.")
    if vce == "unadjusted":
        V, adj, df = B @ (D.T @ D) @ B * (e @ e) / n, n / dfc if small else 1., dfc
        S = D * e[:, None]
    else:
        S = D * e[:, None]
        M, G = meat(S, vce, i, t, cl, L)
        V = B @ M @ B
        if vce == "robust":
            adj, df = n / dfc, dfc
        elif vce == "dk":
            a = 0 if eff == "raw" else {"none": 1, "time": 1, "id": N, "twoway": N - 1}[eff]
            adj, df = (n - 1) / (n - q - (1 if scc else a)) * G / (G - 1), G - 1
        else:
            if G < 2:
                raise ModelError("The clusters must have at least two values.")
            a, c1 = _absorbed(i, t, cl, eff) if eff != "raw" else (0, 0)
            adj, df = (n - 1) / (n - c1 - q - a) * G / (G - 1), G - 1
        if adj <= 0:
            raise ModelError("Too few observations for the small-sample adjustment.")
        if not small:
            adj = 1.
        if vce == "cluster" and len(cl) == 2:
            sx = np.maximum(Xd.std(0, ddof=1), 1e-3)
            V = _psd(V, sx / max(yd.std(ddof=1), 1e-300))
    V = V * adj
    out |= dict(b=b, V=V, df=df, n=n, N=N, T=T, r2=1 - e @ e / max(yd @ yd, 1e-300) if eff != "raw" else np.corrcoef(yd, Xd @ b)[0, 1] ** 2, psi=S @ B * np.sqrt(adj), e=e)
    if Z is not None:
        # first stage: joint test of the excluded instruments for each instrumented regressor, with the same covariance
        m, l, Fs, pr = Zd.shape[1], W.shape[1], [], []
        for j in range(nz):
            u = Xd[:, j] - W @ F[:, j]
            if vce == "unadjusted":
                Vf = P * (u @ u) / (n - ab - l)
            else:
                M, G = meat(W * u[:, None], vce, i, t, cl, L)
                Vf = P @ M @ P * (((n - 1) / max(n - l - (_absorbed(i, t, cl, eff)[0] + _absorbed(i, t, cl, eff)[1] if vce == "cluster" else ab), 1) * G / (G - 1) if vce != "robust" else n / (n - ab - l)) if small else 1.)
            f = F[:m, j]
            Fs.append(f @ np.linalg.solve(Vf[:m, :m], f) / m)
            r = Xd[:, j] - Xd[:, nz:] @ np.linalg.lstsq(Xd[:, nz:], Xd[:, j], rcond=None)[0] if q > nz else Xd[:, j]
            pr.append(1 - u @ u / (r @ r))
        out["F"], out["pr2"] = np.array(Fs), np.array(pr)
        if m > nz:                                         # Hansen J (Sargan with unadjusted errors) from the efficient second step
            g = W.T @ e
            if vce == "unadjusted":
                J = g @ P @ g / (e @ e / n)
            else:
                Q = np.linalg.pinv(meat(W * e[:, None], vce, i, t, cl, L)[0])
                XW = Xd.T @ W
                b2 = np.linalg.solve(XW @ Q @ XW.T, XW @ Q @ (W.T @ yd))
                g = W.T @ (yd - Xd @ b2)
                J = g @ Q @ g
            out["J"] = J, m - nz, stats.chi2.sf(J, m - nz)
    return out


def gmm(y, X, w, i, t, nw, trans="fod", lags=(2, 99), collapse=True, steps=2, eff="id"):
    """Arellano and Bond estimator. The first nw regressors are instrumented by lags of w (units x periods levels, one array
    per variable); the others instrument themselves. y, X: units x periods (x K) arrays."""
    N, T, K = X.shape
    ok = np.isfinite(y) & np.isfinite(X).all(2)
    if eff == "twoway":
        X = np.dstack([X, np.repeat(np.eye(T)[None], N, 0)[:, :, 1:]])
    A = np.dstack([y[..., None], X])
    A[~ok] = np.nan
    if trans == "fd":
        D = np.full(A.shape, np.nan)
        D[:, 1:] = A[:, 1:] - A[:, :-1]
    else:                                                  # forward orthogonal deviations, dated one period later
        F = np.nan_to_num(A)
        c = np.cumsum(ok[:, ::-1], 1)[:, ::-1]
        s = np.cumsum(F[:, ::-1], 1)[:, ::-1]
        D = np.full(A.shape, np.nan)
        n = c[:, 1:, None].astype(float)
        with np.errstate(all="ignore"):
            r = np.sqrt(n / (n + 1)) * (A[:, :-1] - s[:, 1:] / n)
        D[:, 1:] = np.where((n > 0) & ok[:, :-1, None], r, np.nan)
    k = np.isfinite(D).all(2)
    X_, y_ = D[..., 1:], D[..., 0]
    Zs = []
    lo, hi = lags
    for v in w:
        for l in range(lo, min(hi, T - 1) + 1):
            c = np.nan_to_num(lag(v, l))
            if collapse:
                Zs.append(c)
            else:
                Zs += [np.where(np.arange(T) == s, c, 0.) for s in range(T) if np.abs(c[:, s][k[:, s]]).sum() > 0]
    Zs += [np.nan_to_num(X_[..., j]) for j in range(nw, X_.shape[2])]
    Z = np.stack(Zs, 2) * k[..., None]
    Z = Z[..., np.abs(Z).sum((0, 1)) > 0]
    X_, y_ = np.nan_to_num(X_) * k[..., None], np.nan_to_num(y_) * k
    use = np.abs(X_).sum((0, 1)) > 0
    X_ = X_[..., use]
    q = X_.shape[2]
    if Z.shape[2] < q:
        raise ModelError("Fewer instruments than regressors. Allow more lags as instruments.")
    ZX, Zy = np.einsum("itk,itj->kj", Z, X_), np.einsum("itk,it->k", Z, y_)
    if trans == "fd":
        H = 2 * np.eye(T) - np.eye(T, k=1) - np.eye(T, k=-1)
        W1 = np.einsum("itk,ts,isj->kj", Z, H, Z)
    else:
        W1 = np.einsum("itk,itj->kj", Z, Z)

    def est(W):
        Q = np.linalg.pinv(W, rcond=1e-12, hermitian=True)
        M = np.linalg.inv(ZX.T @ Q @ ZX)
        return M @ (ZX.T @ Q @ Zy), M, Q
    b, M, Q = est(W1)
    e = y_ - X_ @ b
    g = np.einsum("itk,it->ik", Z, e)
    S = g.T @ g
    V1 = V = M @ ZX.T @ Q @ S @ Q @ ZX @ M
    if steps == 2:
        b1 = b
        b, M, Q = est(S)
        e = y_ - X_ @ b
        g2 = np.einsum("itk,it->ik", Z, e)
        r = Zy - ZX @ b
        D_ = np.empty((q, q))                              # Windmeijer correction
        for j in range(q):
            gx = np.einsum("itk,it->ik", Z, X_[..., j])
            dS = -(gx.T @ g + g.T @ gx)
            D_[:, j] = -M @ ZX.T @ Q @ dS @ Q @ r
        V = M + D_ @ M + M @ D_.T + D_ @ V1 @ D_.T
        S = g.T @ g
    r = Zy - ZX @ b
    Qh = np.linalg.pinv(S, rcond=1e-12, hermitian=True)
    dfj = np.linalg.matrix_rank(S, hermitian=True) - q
    psi = np.zeros((N, q))
    psi[:] = np.einsum("itk,it->ik", Z, y_ - X_ @ b) @ Q @ ZX @ M
    J = r @ Qh @ r
    return dict(b=b, V=V, df=np.inf, n=int(k.sum()), N=int(k.any(1).sum()), T=int(k.any(0).sum()), r2=np.nan, nz=Z.shape[2], J=(J, dfj, stats.chi2.sf(J, dfj) if dfj > 0 else np.nan), psi=psi, e=e[k])


def lp(Y, S, X, H, hs=0, how="level", shtransf=False, ylags=1, slags=1, est="fe", eff="id", Z=None, F=None, vce="cluster", cl=("id",), L=None, small=True, scc=False,
       st=None, inter=None, at=None, sign=False, statectl=True, stmain=True, singles=False, common=False, size=1., trans="fod", glags=(2, 99), collapse=True, steps=2, cb=None):
    """Impulse responses from local projections.

    Y: units x periods. S: list of shocks. X: list of other regressors, already lagged. F: list of controls that move with the horizon.
    Z: instruments (list) for the shocks. st: probability of state 2. inter, at: interaction variable and the values where the response is evaluated.
    sign: separate responses to positive and negative shocks. Curves are linear combinations of the coefficients."""
    N, T = Y.shape
    k = len(S)
    F, X = F or [], list(X)
    base = {"level": Y, "csum": Y}.get(how, Y - lag(Y, 1))
    fdS = lambda s: s - lag(s, 1) if shtransf and how in ("diff", "cdiff") else s
    ctl = [lag(base, l) for l in range(1, ylags + 1)] + [lag(fdS(s), l) for s in S for l in range(1, slags + 1)] + X
    extra = (st is not None) + (inter is not None) + bool(sign)
    if extra > 1:
        raise ModelError("Choose one kind of nonlinearity.")
    if extra and (Z is not None or est == "gmm"):
        raise ModelError("States, interactions and asymmetric responses are available without instruments.")
    idx, tix = np.repeat(np.arange(N), T).reshape(N, T), np.tile(np.arange(T), (N, 1))
    hz = list(range(hs, H + 1))
    R, C = [], None

    def design(h):
        s = [transf(a, h, how) for a in S] if shtransf else list(S)
        c = ctl + [lag(a, -h) for a in F]
        if st is not None:
            g = 1 - st
            A = [a * g for a in s] + [a * st for a in s]
            A += [a * g for a in c] + [a * st for a in c] if statectl else c
            A += [st] if stmain else []
            nC = 2 * k
        elif sign:
            A = [np.maximum(a, 0) for a in s] + [np.minimum(a, 0) for a in s] + c
            A = [np.where(np.isfinite(b), a, np.nan) for a, b in zip(A, s + s)] + A[2 * k:]
            nC = 2 * k
        elif inter is not None:
            A = s + [a * inter for a in s] + [inter] + c
            nC = 2 * k
        else:
            A, nC = s + c, k
        return A, nC
    ok = np.ones((N, T), bool)
    if common:
        for h in hz:
            ok &= np.isfinite(transf(Y, h, how)) & np.isfinite(np.array(design(h)[0] + list(Z or []))).all(0)
    psi, stop = [], None

    def step(h):
        A, nC = design(h)
        y = transf(Y, h, how)
        m = ok & np.isfinite(y) & np.isfinite(np.array(A + list(Z or []))).all(0)
        if est == "gmm":
            B = np.stack(A, 2)
            # lagged dependent variables come first; with levels as instruments, dated before the regression period
            o = np.r_[np.arange(k, k + ylags), np.arange(k), np.arange(k + ylags, B.shape[2])]
            if not ylags:
                raise ModelError("GMM instruments the lags of the dependent variable. Include at least one lag.")
            r = gmm(np.where(m, y, np.nan), B[..., o], [base], idx, tix, ylags, trans, glags, collapse, steps, eff)
            if len(r["b"]) < B.shape[2]:
                raise ModelError("A regressor does not vary over time, so GMM cannot estimate its effect.")
            p = np.argsort(o)
            r["b"], r["V"], r["psi"] = r["b"][p], r["V"][np.ix_(p, p)], r["psi"][:, p]
        else:
            if est == "fd":
                D = lambda a: a - lag(a, 1)
                y, A, Zh = D(np.where(m, y, np.nan)), [D(np.where(m, a, np.nan)) for a in A], None if Z is None else [D(np.where(m, a, np.nan)) for a in Z]
                m = np.isfinite(y) & np.isfinite(np.array(A + (Zh or []))).all(0)
            else:
                Zh = Z
            e_ = {"fd": "time" if eff == "twoway" else "none", "pooled": eff if eff in ("time", "none") else "none"}.get(est, eff)
            if not singles and est in ("fe", "spj") and e_ != "none":
                while True:                                # groups with one observation
                    c = m.copy()
                    if e_ != "time":
                        c[m.sum(1) == 1] = False
                    if e_ != "id":
                        c[:, c.sum(0) == 1] = False
                    if (c == m).all():
                        break
                    m = c
            i, t = idx[m], tix[m]
            if m.sum() < len(A) + 3:
                raise ModelError(f"Too few observations at horizon {h}. Use a shorter horizon, fewer lags or fewer controls.")
            cc = [dict(id=i, time=t).get(c) if isinstance(c, str) else c[m] for c in cl]
            try:
                r = fit(y[m], np.column_stack([a[m] for a in A]), i, t, e_, est if est in ("spj", "re", "between") else "fe", None if Z is None else np.column_stack([a[m] for a in Zh]), k if Z is not None else 0, vce, cc, L, small, scc)
            except np.linalg.LinAlgError:
                raise ModelError(f"The regressors are collinear at horizon {h}, or a regressor does not vary within the units. Drop a regressor or shorten the horizon.") from None
        nb = len(r["b"])
        if inter is not None:
            C = np.zeros((len(at) * k, nb))
            for a, v in enumerate(at):
                for j in range(k):
                    C[a * k + j, j], C[a * k + j, k + j] = 1, v
        else:
            C = np.eye(nC, nb)
        C = C * size
        if sign:
            C[k:] *= -1                                    # response to a fall in the shock variable
        r["c"], r["Vc"] = C @ r["b"], C @ r["V"] @ C.T
        P = np.zeros((N, T if est != "gmm" else 1, len(C)))
        if est == "gmm":
            P[:, 0] = r["psi"] @ C.T
        elif est == "between":
            P[np.unique(i), 0] = r["psi"] @ C.T
        else:
            P[m] = r["psi"] @ C.T
        r["names"] = len(A)
        return r, P
    for q, h in enumerate(hz):
        try:
            r, P = step(h)
        except ModelError as e:
            if not R:
                raise
            stop = f"The responses stop at horizon {hz[q - 1]}. " + str(e)
            hz = hz[:q]
            break
        psi.append(P)
        R.append(r)
        if cb:
            cb((q + 1) / len(hz))
    nc = len(R[0]["c"])
    b, se, df = np.array([r["c"] for r in R]), np.array([np.sqrt(np.where(np.diag(r["Vc"]) > 0, np.diag(r["Vc"]), np.nan)) for r in R]), np.array([r["df"] for r in R])
    out = dict(h=np.array(hz), b=b, se=se, df=df, n=np.array([r["n"] for r in R]), N=np.array([r["N"] for r in R]), T=np.array([r["T"] for r in R]), r2=np.array([r["r2"] for r in R]), V=[r["Vc"] for r in R], fits=R, stop=stop, k=k, states=nc // k)
    if Z is not None:
        out["F"], out["pr2"] = np.array([r["F"] for r in R]), np.array([r["pr2"] for r in R])
    if "J" in R[0]:
        out["J"] = np.array([r["J"] for r in R])
    # joint covariance over horizons, from the stacked influence of each observation
    P = np.stack(psi, 2)                                   # units x periods x horizons x curves
    n1, T1 = P.shape[:2]
    P = P.reshape(n1 * T1, -1)
    if est == "gmm" or est == "between":
        J = P.T @ P
    else:
        u = np.abs(P).sum(1) > 0
        i, t = idx.ravel()[u], tix.ravel()[u]
        cc = [dict(id=i, time=t).get(c) if isinstance(c, str) else np.nan_to_num(c.ravel()[u], nan=-1e300) for c in cl]
        J = meat(P[u], "robust" if vce == "unadjusted" else vce, i, t, cc, L)[0]
    out["VH"] = J
    return out


def supt(V, level=95, draws=20000, seed=1):
    """Critical value of a simultaneous band for all horizons (sup-t, Montiel Olea and Plagborg-Møller 2019)."""
    d = np.sqrt(np.maximum(np.diag(V), 0))
    k = d > 0
    R = V[np.ix_(k, k)] / np.outer(d[k], d[k])
    l, U = np.linalg.eigh((R + R.T) / 2)
    z = np.random.default_rng(seed).normal(size=(draws, k.sum())) @ (U * np.sqrt(np.maximum(l, 0))).T
    s = np.sqrt(np.maximum((U ** 2 * np.maximum(l, 0)).sum(1), 1e-12))
    return np.percentile(np.abs(z / s).max(1), level)


def wald(b, V):
    Q = np.linalg.pinv((V + V.T) / 2, rcond=1e-10, hermitian=True)
    r = np.linalg.matrix_rank(V, tol=1e-10 * np.trace(V), hermitian=True)
    w = b @ Q @ b
    return w, r, stats.chi2.sf(w, r) if r else np.nan
