"""Panel cointegration rank tests, mean-group and pooled VAR and VECM, identification, bootstrap.

Same methods and conventions as the R package pvars (Empting 2025) and the Stata package xtpvarcoint:
Johansen, Saikkonen-Luetkepohl, Breitung, CAIN and PANIC rank tests, Cholesky, long-run, SVECM, proxy and
independent-component identification. y is variables x periods; every unit is one array without gaps.
"""
import itertools
import json
import os
import numpy as np
from scipy import stats, optimize
from scipy.optimize import linear_sum_assignment
from numba import njit, prange
from .core import ModelError

_T = json.load(open(os.path.join(os.path.dirname(__file__), "tables", "coint.json")))
MOM = {k: np.array(v["v"] if isinstance(v, dict) else v, float) for k, v in _T["moments"].items()}
RS = {k: np.array(v["v"], float) for k, v in _T["rs"].items()}
CASES = {"Case1": "No constant, no trend", "Case2": "Constant only inside the relations", "Case3": "Unrestricted constant", "Case4": "Trend inside the relations, constant outside",
         "Case5": "Unrestricted constant and trend"}
T2 = np.transpose


class D_:
    """Deterministic terms: names and rows."""

    def __init__(self, T, type="none", brk=(), shift=(), impulse=(), blip=(), season=0, center=False, extra=None, enames=()):
        n, r, t = [], [], np.arange(1, T + 1)
        if type in ("const", "both"):
            n.append("Constant"), r.append(np.ones(T))
        if type in ("trend", "both"):
            n.append("Trend"), r.append(t.astype(float))
        if extra is not None:
            n += list(enames)
            r += list(extra)
        for b in brk:
            n.append(f"Trend break {b}"), r.append(np.where(t >= b, t - b + 1., 0))
        for b in shift:
            n.append(f"Shift {b}"), r.append((t >= b) * 1.)
        for b in impulse:
            n.append(f"Impulse {b}"), r.append((t == b) * 1.)
        for b in blip:
            n.append(f"Blip {b}"), r.append((t == b) * 1. - (t == b + 1))
        if season > 1:
            for s in range(1, season):
                n.append(f"Season {s + 1}"), r.append(((t - 1) % season == s) * 1. - (1 / season if center else 0))
        self.names, self.v = n, np.array(r, float).reshape(len(n), T)


def ols(Z):
    """(ZZ')^-1 Z through QR, so that trending levels do not lose digits."""
    q, r = np.linalg.qr(Z.T)
    d = abs(np.diag(r))
    if d.min() <= 1e-11 * np.sqrt((Z ** 2).sum(1)).max():
        raise ModelError("The regressors of some unit are collinear. Remove a lag, a variable or a dummy.")
    return np.linalg.solve(r, q.T)


def lagstack(y, p, D=None, x=None, q=0):
    """Regressor rows: deterministic, lags of y, x with lags 0..q."""
    m = max(p, q)
    T = y.shape[1]
    r = [D[:, D.shape[1] - (T - m):]] if D is not None else []
    r += [y[:, m - j:T - j] for j in range(1, p + 1)]
    if x is not None:
        r += [x[:, m - j:T - j] for j in range(q + 1)]
    return np.vstack(r) if r else np.zeros((0, T - m))


class Def:
    """Data of a rank-restricted model: dY = alpha beta' Z1 + Gamma Z2 + u."""

    def __init__(self, y, p, case=None, t1=None, t2=None, D1=None, D2=None, x=None, q=0):
        K, T = y.shape
        t1, t2 = t1 or {}, t2 or {}
        m = max(p, q) if x is not None else p
        if case is not None:
            a = {"Case1": ("none", "none"), "Case2": ("const", "none"), "Case3": ("none", "const"), "Case4": ("trend", "const"), "Case5": ("none", "both")}[case]
            sh = sorted(set(t1.get("brk", ())) | set(t2.get("shift", ())))
            im = sorted({t + j for t in list(t1.get("brk", ())) + list(t1.get("shift", ())) for j in range(m)} | set(t2.get("impulse", ())))
            self.nl = [f"Impulse {i}" for i in im if i not in t2.get("impulse", ())]
            D1 = D_(T, a[0], t1.get("brk", ()), t1.get("shift", ()), t1.get("impulse", ()))
            D2 = D_(T, a[1], (), sh, im, t2.get("blip", ()), t2.get("season", 0), True)
        else:
            self.nl = []
            D1, D2 = D1 or D_(T), D2 or D_(T)
        self.D1, self.D2, self.y, self.x, self.p, self.q, self.K, self.L = D1, D2, y, x, p, q, K, 0 if x is None else len(x)
        d = np.diff(y)
        self.T = T - m
        s = slice(m - 1, T - 1)
        self.Z0 = d[:, s]
        self.Z1 = np.vstack([y] + ([x] if x is not None else []) + [D1.v])[:, s]
        self.Z2 = lagstack(d, p - 1, D2.v[:, 1:], None if x is None else np.diff(x), max(q - 1, 0)) if x is not None else lagstack(d, p - 1, D2.v[:, 1:])
        if self.T < len(self.Z1) + len(self.Z2) + 2:
            raise ModelError("Some unit has too few periods for these lags and deterministic terms.")
        self._rrr()

    def _rrr(self):
        n = self.T
        Z0, Z1, Z2 = self.Z0, self.Z1, self.Z2
        if len(Z2):
            M = ols(Z2)
            self.P0, self.P1 = Z0 @ M.T, Z1 @ M.T
            self.R0, self.R1 = Z0 - self.P0 @ Z2, Z1 - self.P1 @ Z2
        else:
            self.P0, self.P1 = np.zeros((len(Z0), 0)), np.zeros((len(Z1), 0))
            self.R0, self.R1 = Z0, Z1
        self.S00, self.S01, self.S11 = self.R0 @ self.R0.T / n, self.R0 @ self.R1.T / n, self.R1 @ self.R1.T / n
        try:
            C = np.linalg.inv(np.linalg.cholesky(self.S11))
            e, U = np.linalg.eigh(C @ self.S01.T @ np.linalg.solve(self.S00, self.S01) @ C.T)
        except np.linalg.LinAlgError:
            raise ModelError("The variables of some unit are collinear, so the rank test cannot be computed. Remove a variable, a lag or a dummy.")
        self.lam, self.V = np.minimum(e[::-1], 1 - 1e-14), C.T @ U[:, ::-1]

    def vecm(self, beta):
        r = beta.shape[1]
        al = self.S01 @ beta @ np.linalg.inv(beta.T @ self.S11 @ beta) if r else np.zeros((self.K, 0))
        PI = al @ beta.T
        G = self.P0 - PI @ self.P1
        Om = self.S00 - PI @ self.S01.T
        n = self.T
        return dict(alpha=al, beta=beta, PI=PI, GAMMA=G, OMEGA=Om, SIGMA=Om * n / (n - len(self.Z1) - len(self.Z2)), resid=self.Z0 - PI @ self.Z1 - G @ self.Z2)

    def natural(self, r):
        return self.V[:, :r] @ np.linalg.inv(self.V[:r, :r]) if r else self.V[:, :0]


def vec2var(PI, G, p, K):
    """Level coefficients: columns [terms of Z2, restricted terms, lags]."""
    nd = G.shape[1] - K * (p - 1)
    S = [G[:, nd + K * j:nd + K * (j + 1)] for j in range(p - 1)] + [np.zeros((K, K))]
    A = [PI[:, :K] + np.eye(K) + S[0]] + [S[j] - S[j - 1] for j in range(1, p)]
    return np.hstack([G[:, :nd], PI[:, K:]] + A)


def slopes(A, p):
    K = len(A)
    return A[:, A.shape[1] - K * p:].reshape(K, p, K).transpose(1, 0, 2)


def comp(A, p):
    K = len(A)
    C = np.zeros((K * p, K * p))
    C[:K] = A[:, A.shape[1] - K * p:]
    C[K:, :-K] = np.eye(K * (p - 1))
    return C


def theta(A, B, p, H):
    """Responses: variable x shock x step."""
    K = len(A)
    C, X, o = comp(A, p), np.eye(K * p), []
    for _ in range(H + 1):
        o.append(X[:K, :K] @ B)
        X = X @ C
    return np.array(o).transpose(1, 2, 0)


def oc(M):
    n, r = M.shape
    return np.linalg.qr(M, mode="complete")[0][:, r:] if r else np.eye(n)


# ===================================================================== rank tests
def moments(K, type, T=None, brk=(), shift=(), L=0):
    """Mean and variance of the trace and maximum eigenvalue statistics for r = 0..K-1."""
    r = np.arange(K)
    d = (K + L - r).astype(float)
    sl = type.startswith("SL") or type == "TSL_trend"
    sub = sorted(set(brk) | (set() if sl else set(shift)))
    q = len(sub) + 1
    if q == 1:
        X = np.column_stack([d ** 2, d, np.sqrt(d), np.ones(K), d == 1, d == 2])
        m = X @ RS[type]
        if L:
            c = {"Case1": -1.27, "Case2": -1.066, "Case4": -1.35}.get(type, np.nan)
            m = m * np.column_stack([(K - r) / d] * 2 + [np.full(K, np.nan)] * 2) - np.column_stack([np.zeros(K), L * (K - r) * c] + [np.full(K, np.nan)] * 2)
        return m
    nan = np.full((K, 4), np.nan)
    if q > 3 or type not in RS:
        return nan
    v = np.sort(np.r_[np.zeros(4 - q), np.array(sub) - 1 + sl, T])
    l1, l2 = np.sort(np.diff(v))[:2] / T
    I = lambda k: d == k
    o = np.ones(K)
    if type == "TSL_trend":
        X = [o, d, l1 * o, l2 * o, d ** 2, d * l1, d * l2, l1 ** 2 * o, l1 * l2 * o, l2 ** 2 * o, d ** 3, d ** 2 * l1, d ** 2 * l2, d * l1 ** 2, d * l1 * l2, d * l2 ** 2, l1 ** 3 * o, l1 ** 2 * l2 * o, l1 * l2 ** 2 * o, l2 ** 3 * o,
             1 / d, l1 / d, l2 / d, l1 ** 2 / d, l1 * l2 / d, l2 ** 2 / d, l1 ** 3 / d, l1 ** 2 * l2 / d, l1 * l2 ** 2 / d, l2 ** 3 / d, 1 / d ** 2, l1 / d ** 2, l2 / d ** 2, l1 ** 2 / d ** 2, l2 ** 2 / d ** 2, l1 ** 3 / d ** 2,
             l1 ** 2 * l2 / d ** 2, l1 * l2 ** 2 / d ** 2, l2 ** 3 / d ** 2]
        nan[:, :2] = np.exp(np.column_stack(X) @ RS[type])
    elif type.startswith("JMN"):
        X = [o, d, l1 * o, l2 * o, d ** 2, d * l1, d * l2, l1 ** 2 * o, l1 * l2 * o, l2 ** 2 * o, d ** 3, d * l1 ** 2, l1 ** 3 * o, l1 * l2 ** 2 * o, l1 ** 2 * l2 * o, l2 ** 3 * o, 1 / d, l1 / d, l2 / d, l1 ** 2 / d, l1 * l2 / d,
             l2 ** 2 / d, l1 ** 3 / d, l1 * l2 ** 2 / d, l2 ** 3 / d, 1 / d ** 2, l2 / d ** 2, l1 ** 2 / d ** 2, l2 ** 2 / d ** 2, l1 ** 3 / d ** 2, l2 ** 3 / d ** 3]
        s = (3 - q) * d
        nan[:, :2] = np.exp(np.column_stack(X) @ RS[type]) - np.column_stack([s, 2 * s])
    else:
        X = [o, d, d ** 2, d ** 3, 1 / d, 1 / d ** 2, 1 / d ** 3, l1 * o, l1 ** 2 * o, l1 ** 3 * o, l2 * o, l2 ** 2 * o, l2 ** 3 * o, l1 * l2 * o, l1 ** 2 * l2 * o, l1 * l2 ** 2 * o, d * l1, d * l1 ** 2, d * l2, d * l2 ** 2, d * l1 * l2, d ** 2 * l2,
             l1 / d, l2 / d, l1 ** 2 / d, l1 * l2 / d, l2 ** 2 / d, l1 ** 3 / d, l1 * l2 ** 2 / d, l2 ** 3 / d, l1 / d ** 2, l2 / d ** 2, l1 ** 2 / d ** 2, l1 * l2 / d ** 2, l2 ** 2 / d ** 2, l1 ** 3 / d ** 2, l1 ** 2 * l2 / d ** 2,
             l1 * l2 ** 2 / d ** 2, l2 ** 3 / d ** 2, I(2), I(4), I(1) * d, I(3) * d, I(2) * d ** 3, I(1) * l1, I(1) * l1 ** 2, I(1) * l1 ** 3, I(2) * l1 ** 3, I(1) * l2, I(1) * l2 ** 2, I(2) * l2 ** 2, I(3) * l2 ** 2, I(1) * l2 ** 3,
             I(2) * l2 ** 3, l1 * l2 ** 2 * o, I(3) * d * l1, I(3) * d * l2, I(2) * d * l1 ** 2, I(2) * d * l2 ** 2, I(2) * d ** 2 * l1, I(3) * d ** 2 * l1, I(2) * d ** 2 * l2]
        X = np.column_stack(X)
        P = np.exp(X @ RS[type][:, :2])
        cv = L * (K - r) * (X @ RS[type][:, 2])
        c, s = (K - r) / d, (3 - q) * (K - r)
        nan[:, 0] = P[:, 1] * P[:, 0] * c - s
        nan[:, 1] = P[:, 1] ** 2 * P[:, 0] * c - cv - 2 * s
    return nan


def gam(x, m, v):
    with np.errstate(all="ignore"):
        return stats.gamma.sf(x, m ** 2 / v, scale=v / m)


def lrrank(lam, T, K, r, m):
    """Rows of m belong to r. Columns: trace, max-eigenvalue, p trace, p max."""
    r = np.atleast_1d(r)
    l = -T * np.log(1 - lam[:K])
    tr, me = np.array([l[i:].sum() for i in r]), l[r]
    return np.column_stack([tr, me, gam(tr, m[:, 0], m[:, 1]), gam(me, m[:, 2], m[:, 3])])


def glstrend(y, p, Om, A, D):
    """Feasible GLS estimate of the deterministic part; returns the detrended data."""
    K, T = y.shape
    n = len(D)
    S = slopes(A, p)
    Dz = np.einsum("nt,ij->tijn", D, np.eye(K)).transpose(0, 1, 3, 2).reshape(T, K, n * K)       # rows t: D_t' x I_K
    Yz = y.T.copy()
    for j in range(1, p + 1):
        Dz[j:] -= np.einsum("nt,ij->tinj", D[:, :T - j], S[j - 1]).reshape(T - j, K, n * K)
        Yz[j:] -= (S[j - 1] @ y[:, :T - j]).T
    Oi = np.linalg.inv(Om)
    W = np.einsum("tia,ij->tja", Dz, Oi)
    mu = np.linalg.solve(np.einsum("tja,tjb->ab", W, Dz), np.einsum("tja,tj->a", W, Yz))
    return y - mu.reshape(n, K).T @ D


def sldet(type, tD, p, T):
    """Deterministic terms of the Saikkonen-Luetkepohl procedure: (all, restricted, unrestricted)."""
    b, s, im = (list(tD.get(k, ())) for k in ("brk", "shift", "impulse"))
    i2 = sorted({t + j for t in b + s for j in range(p)} | set(im))
    a = ("const", "none") if type == "SL_mean" else ("trend", "const")
    D1 = D_(T, a[0], b, [t for t in s if t not in b], [t for t in im if t not in i2])
    D2 = D_(T, a[1], (), b, i2, tD.get("blip", ()), tD.get("season", 0), True)
    return D_(T, "const" if type == "SL_mean" else "both", b, sorted(set(b + s)), im, (), tD.get("season", 0)), D1, D2


def _sl(y, p, type, tD, m, resid=False, factors=False):
    K, T = y.shape
    D, D1, D2 = sldet(type, tD, p, T)
    R = Def(y, p, D1=D1, D2=D2)
    out, U = [], None
    for r in range(K):
        yy, RR, rk, k = y, R, r, K
        if factors and r:
            yy = oc(R.V[:K, :r]).T @ y
            RR, rk, k = Def(yy, p, D1=D1, D2=D2), 0, K - r
        v = RR.vecm(RR.V[:, :rk])
        x = glstrend(yy, p, v["OMEGA"], vec2var(v["PI"], v["GAMMA"], p, k), D.v)
        out.append(lrrank(Def(x, p).lam, R.T, k, rk, m[r:r + 1])[0])
        if r == 0:
            U = v["resid"]
    return (np.array(out), U) if resid else np.array(out)


def panic(X, k, trend):
    """Bai and Ng (2004): factors from differences, cumulated. X: periods x series."""
    T = len(X)
    d = np.diff(X, axis=0)
    d = d - d.mean(0) if trend else d
    s = np.sqrt((d ** 2).sum(0) / (len(d) - 1))
    if (s == 0).any():
        raise ModelError("A series does not change over time.")
    U, S, _ = np.linalg.svd(d / s, full_matrices=False)
    f = np.sqrt(T - 1) * U[:, :k]
    L = d.T @ f / (T - 1)
    F = np.vstack([np.zeros(k), f]).cumsum(0)
    e = np.vstack([np.zeros(X.shape[1]), d - f @ L.T]).cumsum(0)
    return dict(F=F, L=L, e=e, e2=X - F @ L.T, ev=S ** 2)


def coint_unit(y, p, method="JO", type="Case3", t1=None, t2=None, x=None, q=1):
    """Rank tests of one unit, with breaks (JMN 2000, KN 2019, TSL 2008) and weakly exogenous variables."""
    K, T = y.shape
    t1, t2 = t1 or {}, t2 or {}
    if method == "JO":
        R = Def(y, p, type, t1, t2, x=x, q=q)
        br = bool(t1.get("brk") or t1.get("shift"))
        ty = (("KN_" if R.L else "JMN_") if br else "") + type
        m = moments(K, ty, R.T + p, t1.get("brk", ()), t1.get("shift", ()), R.L)
        return lrrank(R.lam, R.T, K, np.arange(K), m)
    return _sl(y, p, type, t1, moments(K, "TSL_trend" if t1.get("brk") else type, T, t1.get("brk", ())))


def _brkmom(K, type, T, t):
    """Moments of one unit when its deterministic terms have breaks. T: length of the sample."""
    b, s = t.get("brk", ()), t.get("shift", ())
    if type.startswith("SL"):
        if not b:                                          # level shifts do not change the limit distribution
            return moments(K, type)
        if type == "SL_mean":
            raise ModelError("A break in the trend needs a model with a trend. Choose the deterministic terms with a linear trend.")
        type, s = "TSL_trend", ()
    elif b or s:
        if type == "Case2" and b:
            raise ModelError("A break in the trend needs a model with a trend. Choose the linear trend inside the long-run relations (case 4), or enter the date as a level shift.")
        if type == "Case4" and set(s) - set(b):
            raise ModelError("With a linear trend, the distributions of this test cover breaks in the trend, not a level shift alone. Enter the date as a break in the trend, or use the Saikkonen-Luetkepohl test, which allows for level shifts.")
        if type not in ("Case2", "Case4"):
            raise ModelError("With breaks, the distributions of this test are known only when the constant or the linear trend is inside the long-run relations (cases 2 and 4). Choose one of them, or use the Saikkonen-Luetkepohl test.")
        type = "JMN_" + type
    if len(set(b) | set(s)) > 2:
        raise ModelError("The distributions are known for at most two break dates.")
    return moments(K, type, T, b, s)


def _broken(t):
    return bool(t.get("brk") or t.get("shift"))


def _panel(S, P, m):
    """Standardized mean statistic and the p-value combinations of Choi (2001). Rows r, columns units.
    m: moments common to all units (r x 2), or a list with the moments of every unit."""
    N = S.shape[1]
    if isinstance(m, list):
        m = np.mean([a[:, :2] for a in m], 0)
    with np.errstate(all="ignore"):
        lb = np.sqrt(N) * (S.mean(1) - m[:, 0]) / np.sqrt(m[:, 1])
        p = np.maximum(P, 1e-300)
        a = -2 * np.log(p).sum(1)
        b = (a - 2 * N) / np.sqrt(4 * N)
        c = stats.norm.ppf(np.clip(P, 1e-300, 1 - 1e-16)).sum(1) / np.sqrt(N)
    return dict(stat=np.array([lb, a, b, c]), p=np.array([stats.norm.sf(lb), stats.chi2.sf(a, 2 * N), stats.norm.sf(b), stats.norm.cdf(c)]), names=["LR-bar", "Choi P", "Choi Pm", "Choi Z"])


def cain(P, eps):
    """Correlation-augmented inverse normal test (Hartung 1999; Arsova and Oersal 2021). P: r x units."""
    K, N = P.shape
    r = np.arange(K)
    Z = stats.norm.ppf(np.clip(P, 1e-300, 1 - 1e-16))
    s = np.maximum(-1 / N, 1 - ((Z - Z.mean(1, keepdims=True)) ** 2).sum(1) / (N - 1))
    kp = np.column_stack([np.full(K, .2), .1 * (1 + 1 / (N - 1) - s)])
    rho = s[:, None] + kp * np.sqrt(2 / (N + 1)) * (1 - s[:, None])
    h = Z.sum(1)[:, None] / np.sqrt(N + (N * N - N) * rho)
    c = np.array([0.6319575, -0.5193669, 0.2721753, 0.1821374, -0.0856903, 0.0041125, 0.0766267, -0.1008678, 0.1874919, 0.1410229, -0.2029126, 0.0052557, -3.27e-05])
    d, e2, e4 = K - r, eps ** 2, eps ** 4
    X = np.column_stack([np.full(K, e2), np.full(K, np.sqrt(K) * e2), np.full(K, np.sqrt(K) * e4), r / K * e2, r / K * e4, (r * eps) ** 2, r * e2, r * e4, np.sqrt(d) * e2, e2 / d, e4 / d, d ** 2 * e2, d ** 4 * e4])
    rc = X @ c
    t = np.column_stack([h, Z.sum(1) / np.sqrt(N + (N * N - N) * rc)]).T
    return dict(stat=t, p=stats.norm.cdf(t), names=["Hartung K1", "Hartung K2", "CAIN"], rho=np.vstack([rho.T, rc]))


def _u(t, i):
    """Break dates of unit i: one dictionary for all units, or a list."""
    return (t[i] if isinstance(t, list) else t) or {}


def pcoint(Y, lags, method="JO", type="Case3", t1=None, t2=None, factors=0, iterations=0, asis=False):
    """Panel rank tests. Y: list of K x T_i; lags: one per unit. Returns panel and unit results by r.
    asis: distributions without breaks for JO, BR and SL (used only in the tests)."""
    N, K = len(Y), len(Y[0])
    t1, t2 = t1 or {}, t2 or {}
    r = np.arange(K)
    F = None
    br = not asis and any(_broken(_u(t1, i)) for i in range(N))
    if br and factors and (method == "JO" or any(_u(t1, i).get("brk") for i in range(N))):
        raise ModelError("The tests with common factors do not allow for breaks. Set the number of factors to zero, or remove the breaks.")
    if factors:
        if len({y.shape[1] for y in Y}) > 1:
            raise ModelError("The test with common factors needs a balanced panel.")
        F = panic(np.vstack(Y).T, factors, type in ("Case3", "Case4", "SL_trend"))
    if method == "JO":
        if factors:
            Y = [F["e"][:, K * i:K * (i + 1)].T for i in range(N)]
            t1 = t2 = {}
        ty = "SL_trend" if factors else type
        m = moments(K, ty)
        ms = [_brkmom(K, ty, y.shape[1], _u(t1, i)) for i, y in enumerate(Y)] if br else [m] * N
        L = [lrrank((d := Def(y, p, "Case1" if factors else type, _u(t1, i), _u(t2, i))).lam, d.T, K, r, ms[i]) for i, (y, p) in enumerate(zip(Y, lags))]
        S, P = np.array([a[:, 0] for a in L]).T, np.array([a[:, 2] for a in L]).T
        return dict(_panel(S, P, ms if br else MOM[ty][:K][::-1]), S=S, P=P, F=F)
    if method == "BR":
        Df = [Def(y, p, type, _u(t1, i), _u(t2, i)) for i, (y, p) in enumerate(zip(Y, lags))]
        m = moments(K, type)
        S = np.zeros((K, N))
        for rr in r:
            B, V = twostep(Df, rr, range(K), iterations)
            for i, d in enumerate(Df):
                U = oc(V[i]["alpha"]).T @ d.R0
                W = np.vstack([oc(B[i][:K]).T @ d.R1[:K], d.R1[K:]])
                UW = U @ W.T
                S[rr, i] = d.T * np.trace(UW @ np.linalg.solve(W @ W.T, UW.T) @ np.linalg.inv(U @ U.T))
        if br:
            m = [_brkmom(K, type, y.shape[1], _u(t1, i)) for i, y in enumerate(Y)]
            P = np.column_stack([gam(S[:, i], a[:, 0], a[:, 1]) for i, a in enumerate(m)])
        else:
            P = gam(S, m[:, :1], m[:, 1:2])
        return dict(_panel(S, P, m), S=S, P=P, F=None)
    if method == "SL":
        if factors:
            Y = [F["e2"][:, K * i:K * (i + 1)].T for i in range(N)]
            type = "SL_trend"
        m = moments(K, type)
        bt = br and any(_u(t1, i).get("brk") for i in range(N))
        ms = [_brkmom(K, type, y.shape[1], _u(t1, i)) for i, y in enumerate(Y)] if bt else [m] * N
        L = [_sl(y, p, type, _u(t1, i), ms[i], factors=bool(factors)) for i, (y, p) in enumerate(zip(Y, lags))]
        S, P = np.array([a[:, 0] for a in L]).T, np.array([a[:, 2] for a in L]).T
        return dict(_panel(S, P, ms if bt else MOM[type][:K][::-1] if type == "SL_trend" else m), S=S, P=P, F=F)
    TN = max(y.shape[1] for y in Y)
    L, U = [], np.full((K, TN, N), np.nan)
    for i, (y, p) in enumerate(zip(Y, lags)):
        b = _u(t1, i)
        m = moments(K, "TSL_trend" if b.get("brk") else type, y.shape[1], b.get("brk", ()))
        a, u = _sl(y, p, type, b, m, True)
        L.append(a)
        U[:, TN - u.shape[1]:, i] = u
    S, P = np.array([a[:, 0] for a in L]).T, np.array([a[:, 2] for a in L]).T
    mt = max(TN - y.shape[1] + p for y, p in zip(Y, lags))
    U = U[:, mt:]
    low = np.tril_indices(N, -1)
    e = np.mean([np.abs(np.corrcoef(U[k].T)[low]).mean() for k in range(K)])
    return dict(cain(P, e), S=S, P=P, F=None, eps=e)


def twostep(Df, r, pool, iterations=0):
    """Breitung (2005): pooled second step for the cointegrating vectors. Returns beta and VECM of every unit."""
    K = Df[0].K
    B = [d.natural(r) for d in Df]
    if r == 0:
        return B, [d.vecm(b) for d, b in zip(Df, B)]
    i1 = list(range(r))
    i2 = [j for j in sorted(set(pool)) if j >= r]
    RR = sum(d.R1[i2] @ d.R1[i2].T for d in Df) if i2 else None
    for _ in range(iterations + 1):
        V = [d.vecm(b) for d, b in zip(Df, B)]
        a = []
        for v in V:
            g = np.linalg.solve(v["SIGMA"], v["alpha"]).T
            a.append(np.linalg.solve(g @ v["alpha"], g))
        if i2:
            num = 0
            for d, b, w in zip(Df, B, a):
                o = [j for j in range(len(d.R1)) if j not in i2]
                num = num + (w @ d.R0 - b[o].T @ d.R1[o]) @ d.R1[i2].T
            b2 = np.vstack([np.eye(r), np.linalg.solve(RR, num.T)])
        else:
            b2 = np.eye(r)
        nb = []
        for d, w in zip(Df, a):
            i3 = [j for j in range(len(d.R1)) if j not in i1 + i2]
            b = np.zeros((len(d.R1), r))
            b[i1 + i2] = b2
            if i3:
                X = d.R1[i3]
                b[i3] = np.linalg.solve(X @ X.T, X @ (w @ d.R0 - b2.T @ d.R1[i1 + i2]).T)
            nb.append(b)
        B = nb
    return B, V


# ================================================================ panel VAR / VECM
class Panel:
    """Unit-specific VAR (rank None) or VECM with mean-group averages; optional pooled cointegrating vectors."""

    def __init__(self, Y, lags, rank=None, type="const", t1=None, t2=None, pool=None, factors=0, iterations=0, names=None, fixbeta=None, _D=None):
        self.a = dict(rank=rank, type=type, t1=t1, t2=t2, pool=pool, factors=factors, iterations=iterations, names=names)
        self.Y, self.lags, self.N, self.K, self.rank, self.type = Y, list(lags), len(Y), len(Y[0]), rank, type
        K = self.K
        self.names = names or [f"y{i + 1}" for i in range(K)]
        self.pool, self.factors = pool, factors
        U = []
        self.PCA = None
        if rank is None:
            self.D = _D or [D_(y.shape[1], type, *((t := _u(t1, i)).get(k, ()) for k in ("brk", "shift", "impulse", "blip")), t.get("season", 0)) for i, y in enumerate(Y)]
            Z = [lagstack(y, p, d.v) for y, p, d in zip(Y, lags, self.D)]
            X = [y[:, p:] for y, p in zip(Y, lags)]
            if any(z.shape[1] <= z.shape[0] + 1 for z in Z):
                raise ModelError("Some unit has too few periods for these lags and deterministic terms.")
            Tm = min(x.shape[1] for x in X)
            self.Lam, Ft = np.zeros((self.N, K, factors)), np.zeros((factors, Tm))
            ZI = [ols(z) for z in Z]
            for _ in range(iterations + 1 if factors else 1):
                A, U = [], []
                for i in range(self.N):
                    x = X[i].copy()
                    if factors:
                        x[:, x.shape[1] - Tm:] -= self.Lam[i] @ Ft
                    A.append(x @ ZI[i].T)
                    U.append(X[i] - A[i] @ Z[i])
                if factors:
                    W = np.vstack([u[:, u.shape[1] - Tm:] for u in U])
                    s, S, _ = np.linalg.svd((W / np.sqrt((W ** 2).sum(1, keepdims=True) / (Tm - 1))).T, full_matrices=False)
                    Ft = np.sqrt(Tm) * s[:, :factors].T
                    self.Lam = (W @ Ft.T / Tm).reshape(self.N, K, factors)
                    self.PCA = dict(F=Ft, ev=S ** 2, L=self.Lam)
            self.A, self.U = A, U
            self.nd = [len(d.v) for d in self.D]
            self.dn = self.D[0].names
            self.Om = [u @ u.T / u.shape[1] for u in U]
            self.Sig = [o * u.shape[1] / (u.shape[1] - len(z)) for o, u, z in zip(self.Om, U, Z)]
            self.vec = None
        else:
            Df = _D or [Def(y, p, type, _u(t1, i), _u(t2, i)) for i, (y, p) in enumerate(zip(Y, lags))]
            self.Df = Df
            if fixbeta is not None:
                B, V = fixbeta, [d.vecm(b) for d, b in zip(Df, fixbeta)]
            elif pool is None:
                B = [d.natural(rank) for d in Df]
                V = [d.vecm(b) for d, b in zip(Df, B)]
            else:
                B, _ = twostep(Df, rank, pool, iterations)
                V = [d.vecm(b) for d, b in zip(Df, B)]
            self.beta, self.vec = B, V
            self.A = [vec2var(v["PI"], v["GAMMA"], p, K) for v, p in zip(V, lags)]
            self.U, self.Om, self.Sig = [v["resid"] for v in V], [v["OMEGA"] for v in V], [v["SIGMA"] for v in V]
            self.nd = [a.shape[1] - K * p for a, p in zip(self.A, lags)]
            self.dn = Df[0].D2.names + Df[0].D1.names
            self.bn = [f"{a} (-1)" for a in self.names] + Df[0].D1.names
        self.T = np.array([u.shape[1] for u in self.U])
        self.B = [np.eye(K)] * self.N
        self.ident = None
        self.w = None

    # ---- averages
    def cube(self, M, nd, lg):
        """Coefficients on a common layout; missing lags count as zero."""
        K, m = self.K, max(lg)
        o = np.zeros((self.N, K, nd + K * m))
        for i, a in enumerate(M):
            o[i, :, :a.shape[1]] = a
        return o

    def mg(self, C):
        w = np.ones(self.N) / self.N if self.w is None else self.w
        m = np.tensordot(w, C, 1)
        s = np.sqrt(np.tensordot(w ** 2, (C - m) ** 2, 1) * self.N / max(self.N - 1, 1))
        return m, s

    def coef(self):
        n = min(self.nd)
        return self.cube(self.A, n, self.lags), self.dn[:n] + [f"L{l}.{v}" for l in range(1, max(self.lags) + 1) for v in self.names]

    def meanA(self):
        if self.vec is None:
            return self.mg(self.coef()[0])[0]
        K, p = self.K, max(self.lags)
        al, be = np.mean([v["alpha"] for v in self.vec], 0), np.mean(self.beta, 0)
        nd = min(v["GAMMA"].shape[1] - K * (q - 1) for v, q in zip(self.vec, self.lags))
        return vec2var(al @ be.T, self.cube([v["GAMMA"] for v in self.vec], nd, [q - 1 for q in self.lags]).mean(0), p, K)

    def roots(self):
        return [np.sort(abs(np.linalg.eigvals(comp(a, p))))[::-1] for a, p in zip(self.A, self.lags)]

    # ---- identification: sets B for every unit
    def identify(self, how="chol", order=None, SR=None, LR=None, iv=None, combine="pool", s2="NQ", cov="OMEGA", k=None, start=None, seed=1, iters=100, cb=None, orig=None):
        K = self.K
        self.idargs = dict(how=how, order=order, SR=SR, LR=LR, iv=iv, combine=combine, s2=s2, cov=cov, k=k, start=start, seed=seed, iters=iters)
        self.ident, self.idinfo = how, {}
        self.shocks = [f"Shock {i + 1}" for i in range(K)]
        U, S = self.U, self.Sig
        if how == "none":
            self.B = [np.hstack([np.eye(K)] + ([self.Lam[i]] if self.factors else [])) for i in range(self.N)]
            self.shocks = [f"u({v})" for v in self.names] + [f"Factor {j + 1}" for j in range(self.factors)]
        elif how == "chol":
            o = list(range(K)) if order is None else list(order)
            B = []
            for s in S:
                b = np.empty((K, K))
                b[np.ix_(o, o)] = np.linalg.cholesky(s[np.ix_(o, o)])
                B.append(b)
            self.B, self.shocks = B, list(self.names)
        elif how == "bq":
            if self.vec is not None:
                raise ModelError("Long-run recursive shocks need a VAR in stationary variables. For a VECM use the short- and long-run restrictions.")
            B = []
            for a, p, s in zip(self.A, self.lags, S):
                A1 = np.eye(K) - slopes(a, p).sum(0)
                X = np.linalg.inv(A1)
                B.append(A1 @ np.linalg.cholesky(X @ s @ X.T))
            self.B, self.shocks = B, list(self.names)
        elif how == "grt":
            if self.vec is None or not 0 < self.rank < K:
                raise ModelError("Short- and long-run restrictions need a VECM with rank between 1 and the number of variables minus 1.")
            B, X, it = [], [], []
            for v, b, p, T in zip(self.vec, self.beta, self.lags, self.T):
                G1 = np.eye(K) - (slopes(v["GAMMA"], p - 1).sum(0) if p > 1 else 0)
                ao, bo = oc(v["alpha"]), oc(b[:K])
                Xi = bo @ np.linalg.solve(ao.T @ G1 @ bo, ao.T)
                bb, n = svecm(v["OMEGA"], Xi, LR, SR, start)
                B.append(bb), X.append(Xi @ bb), it.append(n)
            self.B, self.idinfo = B, dict(LR=X, iters=it)
        elif how == "iv":
            C = self.Om if cov == "OMEGA" else S
            M = [m[:, m.shape[1] - u.shape[1]:] for m, u in zip(iv, U)]
            if any(not np.isfinite(m).all() for m in M):
                raise ModelError("The instruments have missing values inside the sample.")
            nm = len(M[0])
            if combine == "pool":
                L = [np.linalg.cholesky(c) for c in C]
                E = np.hstack([np.linalg.solve(l, u) for l, u in zip(L, U)])
                Q = nqrot(E, np.hstack(M), K)
                self.B, self.idinfo = [l @ Q for l in L], dict(eps=E)
            else:
                self.B = [ivid(u, m, c, s2) for u, m, c in zip(U, M, C)]
                self.shocks = self.shocks[:self.B[0].shape[1]]
            self.idinfo["F"] = np.array([ivF(u, m) for u, m in zip(U, M)])
            self.idinfo["nm"] = nm
        elif how in ("dc", "cvm"):
            f = (lambda E, w=None: dcica(E, iters, w)) if how == "dc" else (lambda E, w=None: cvmica(E, seed, iters, cb))
            k = K if k is None or combine != "group" else k
            if combine == "group":
                Tm = min(self.T)
                V = np.sqrt(Tm) * np.hstack([np.linalg.svd(u[:, u.shape[1] - Tm:].T, full_matrices=False)[0] for u in U])
                E = np.sqrt(Tm) * np.linalg.svd(V, full_matrices=False)[0][:, :k]
                W = f(E) if k > 1 else np.eye(1)
                E = E @ W
                B = [u[:, u.shape[1] - Tm:] @ E / (Tm - 1) for u in U]
                g = np.sign(np.sign(np.mean(B, 0)).sum(0) + 1e-9)
                self.idinfo = dict(eps=E * g, W=W)
                self.B = [b * g for b in B] if orig is None else B
                self.shocks = [f"Shock {i + 1}" for i in range(k)]
            elif combine == "pool":
                L = [np.linalg.cholesky(s) for s in S]
                E = np.vstack([np.linalg.solve(l, u).T for l, u in zip(L, U)])
                W = f(E)
                B = [l @ W for l in L]
                P = sico(np.mean(B, 0))
                self.B, self.idinfo = [b @ P for b in B], dict(eps=E @ W @ P, W=W @ P)
            else:
                self.B = []
                for i, (s, u) in enumerate(zip(S, U)):
                    l = np.linalg.cholesky(s)
                    b = l @ f(np.linalg.solve(l, u).T)
                    self.B.append(b @ sico(b))
                    if cb:
                        cb((i + 1) / self.N)
            if orig is not None:
                self.B = [match(b, o) for b, o in zip(self.B, orig)]
        return self

    def irf(self, H=20, unitsize=False, mean="irf"):
        """units x response x shock x step, and the mean-group response."""
        f = (lambda b: b / np.diag(b)) if unitsize else (lambda b: b)
        X = np.array([theta(a, f(b), p, H) for a, b, p in zip(self.A, self.B, self.lags)])
        if mean == "irf":
            return X, self.mg(X)[0]
        return X, theta(self.meanA(), f(np.mean(self.B, 0)), max(self.lags), H)

    def fevd(self, H=10):
        """units x response x shock x step 1..H."""
        o = []
        for a, b, p, s in zip(self.A, self.B, self.lags, self.Sig):
            X, P = theta(a, b, p, H - 1), theta(a, np.eye(self.K), p, H - 1)
            t = np.einsum("kih,ij,kjh->kh", P, s, P).cumsum(1)
            o.append((X ** 2).cumsum(2) / t[:, None])
        return np.array(o)

    def persistence(self, H=20):
        """Persistence profiles of the cointegrating relations (Lee and Pesaran 1993; Pesaran and Shin 1996).
        System-wide: units x r x r x step; to each shock: units x r x shock x step."""
        s, v = [], []
        for a, b, p, S, B in zip(self.A, self.beta, self.lags, self.Sig, self.B):
            P = theta(a, np.eye(self.K), p, H)
            X = np.einsum("kr,kih->rih", b[:self.K], P)
            Z = np.einsum("rih,ij,sjh->rsh", X, S, X)
            g = np.diag(Z[:, :, 0]) ** -.5
            s.append(Z * g[:, None, None] * g[None, :, None])
            v.append(np.einsum("rih,ij->rjh", X, np.linalg.cholesky(S) if self.ident is None else B))
        return np.array(s), np.array(v)

    # ---- panel moving block bootstrap
    def boot(self, H=20, reps=500, bt=1, bi=1, fixbeta=True, bias=False, unitsize=False, seed=1, cb=None, mean="irf"):
        """Panel block bootstrap of Empting et al. (2025): blocks of periods common to all units, blocks of units."""
        rng = np.random.default_rng(seed)
        N, K, Tm = self.N, self.K, int(min(self.T))
        U = [u[:, u.shape[1] - Tm:] for u in self.U]
        if self.vec is None:
            D = [d.v for d in self.D]
            A = self.A
        else:
            A, D = [], []
            for d, a, n in zip(self.Df, self.A, self.nd):
                k = [j for j, nn in enumerate(self.dn) if nn not in d.nl]
                D.append(np.vstack([d.D2.v, np.hstack([np.zeros((len(d.D1.v), 1)), d.D1.v[:, :-1]])])[k])
                A.append(np.hstack([a[:, k], a[:, n:]]))
        kw = dict(self.a)
        ub = None
        if bt > 0:
            nb = Tm - bt + 1
            s = np.arange(Tm) % bt
            ub = [np.array([u[:, j:j + nb].mean(1) for j in range(bt)]).T[:, s] for u in U]
        else:
            ub = [u.mean(1, keepdims=True) for u in U]
        o, As, Bs, fail, betas = [], [], [], 0, []
        psi = getattr(self, "psi", None)
        for r in range(reps):
            t = np.repeat(rng.integers(0, Tm - bt + 1, -(-Tm // bt)), bt)[:Tm] + np.arange(Tm) % bt if bt > 0 else np.arange(Tm)
            i_ = (np.repeat(rng.integers(0, N, -(-N // bi)), bi)[:N] + np.arange(N) % bi) % N if bi > 0 else np.arange(N)
            Ys = []
            for i in range(N):
                y = self.Y[i].copy()
                _sim(y, A[i], D[i], U[i_[i]][:, t] - ub[i_[i]], self.lags[i], Tm)
                Ys.append(y)
            try:
                m = Panel(Ys, self.lags, **kw, fixbeta=self.beta if self.vec is not None and fixbeta else None, _D=self.D if self.vec is None else [Def(y, p, D1=d.D1, D2=d.D2) for y, p, d in zip(Ys, self.lags, self.Df)])
                m.w = self.w
                if psi is not None:
                    m.A = [babc(a, q, p) for a, q, p in zip(m.A, psi, self.lags)]
                if self.ident:
                    q = dict(self.idargs)
                    if self.ident == "iv":
                        q["iv"] = [q["iv"][i_[i]][:, q["iv"][i_[i]].shape[1] - Tm:][:, t] for i in range(N)]
                    m.identify(**q, orig=self.B if self.ident in ("dc", "cvm") else None)
                else:
                    m.B = self.B
                X = m.irf(H, unitsize, mean)[1]
                if not np.isfinite(X).all():
                    raise ModelError("")
                o.append(X), As.append(m.A), Bs.append(np.mean(m.B, 0))
            except (ModelError, np.linalg.LinAlgError, ValueError):
                fail += 1
            if cb:
                cb((r + 1) / reps)
        if len(o) < reps / 2:
            raise ModelError("Too many bootstrap samples failed. Use fewer lags or variables.")
        if bias and psi is None:
            self.psi = [np.mean([a[i] for a in As], 0) - self.A[i] for i in range(N)] if self.vec is None else None
            if self.psi is None:
                raise ModelError("The bias correction is available for the VAR, not for the VECM.")
            m = Panel(self.Y, self.lags, **kw)
            m.w, m.psi = self.w, self.psi
            m.A = [babc(a, q, p) for a, q, p in zip(m.A, self.psi, self.lags)]
            m.identify(**self.idargs)
            z = m.boot(H, reps, bt, bi, fixbeta, False, unitsize, seed + 1, cb, mean)
            z["model"] = m
            return z
        return dict(irf=self.irf(H, unitsize, mean)[1], draws=np.array(o), fail=fail, B=np.array(Bs), A=As, model=self)


@njit(cache=True)
def _sim(y, A, D, U, p, Tm):
    K, T = y.shape
    nd = A.shape[1] - K * p
    for t in range(T - Tm, T):
        for k in range(K):
            s = U[k, t - T + Tm]
            for j in range(nd):
                s += A[k, j] * D[j, t]
            for l in range(p):
                for j in range(K):
                    s += A[k, nd + l * K + j] * y[j, t - 1 - l]
            y[k, t] = s


def babc(A, psi, p):
    """Kilian (1998) correction, shrunk until the model is stable."""
    r = lambda a: abs(np.linalg.eigvals(comp(a, p))).max()
    if r(A) >= 1:
        return A
    for d in np.cumprod(np.arange(100, -1, -1) / 100):
        a = A - d * psi
        if r(a) < 1:
            return a
    return A


# ================================================================== identification
def svecm(Om, Xi, LR, SR, start=None, maxit=100, tol=1e-7):
    """Scoring algorithm for the B matrix with zero restrictions on B and on Xi B. NaN marks free elements."""
    K = len(Om)
    K2 = K * K
    I, I2 = np.eye(K), np.eye(K2)
    Com = I2[:, np.concatenate([np.arange(i, K2, K) for i in range(K)])]
    z = lambda M: np.flatnonzero((np.asarray(M, float) == 0).ravel("F")) if M is not None else np.array([], int)
    R = np.vstack([I2[z(LR)] @ np.kron(I, Xi), I2[z(SR)]])
    if np.linalg.matrix_rank(R) < K * (K - 1) / 2:
        raise ModelError(f"The shocks are not identified. At least {K * (K - 1) // 2} independent zero restrictions are needed; these give {np.linalg.matrix_rank(R)}.")
    U, s, Vt = np.linalg.svd(R)
    Sb = Vt[(s > 1e-10 * s[0]).sum():].T
    g = Sb.T @ np.linalg.cholesky(Om).ravel("F") if start is None else np.asarray(start, float)
    g = g + 1e-3 * np.linspace(-1, 1, len(g)) * np.sqrt(np.diag(Om).mean())
    M = I2 + Com
    n = 0
    for n in range(1, maxit + 1):
        B = (Sb @ g).reshape(K, K, order="F")
        try:
            Bi = np.linalg.inv(B)
            J = -np.kron(I, Bi.T)
            H = Sb.T @ J @ M @ J.T @ Sb
            sc = Sb.T @ (-np.kron(Bi, Bi.T)) @ (B.T.ravel("F") - np.kron(Om, I) @ Bi.ravel("F"))
            d = np.linalg.solve(H, sc)
        except np.linalg.LinAlgError:
            raise ModelError("The shocks are not identified by these restrictions. Change the zeros.")
        l = abs(d).max()
        g = g + d / max(l, 1)
        if l < tol:
            break
    B = (Sb @ g).reshape(K, K, order="F")
    if np.linalg.cond(H) > 1e12:
        raise ModelError("The shocks are not identified by these restrictions. Change the zeros.")
    B = B * np.where(np.diag(B) < 0, -1, 1)
    B[abs(B) < 1e-9] = 0
    return B, n


def nqrot(E, M, K):
    """Rotation of Jentsch and Lunsford (2022) from the covariance of orthogonal errors with the instruments."""
    L = len(M)
    C = E @ M.T / E.shape[1]
    U, s, Vt = np.linalg.svd(np.hstack([C, np.zeros((K, K - L))]))
    V = Vt.T[:, :L]
    if K > L:
        q, r = np.linalg.qr(U[:K - L, L:].T)
        V = np.hstack([V, np.vstack([np.zeros((L, K - L)), q.T])])
    Q = U @ V.T
    return Q * np.where(np.diag(Q) < 0, -1, 1)


def ivid(u, m, S, s2):
    K, T, L = len(u), u.shape[1], len(m)
    if s2 == "NQ":
        c = np.linalg.cholesky(S)
        return c @ nqrot(np.linalg.solve(c, u), m, K)
    C = u @ m.T / T
    if s2 == "JL":
        Pi = np.linalg.solve(S, C)
        return C @ np.linalg.inv(np.linalg.cholesky(C.T @ Pi).T)
    a, b = slice(0, L), slice(L, K)
    R = np.linalg.solve(C.T[:, a], C.T[:, b]).T
    X = R @ S[b, a].T
    Z = S[b, b] - X - X.T + R @ S[a, a] @ R.T
    Y = S[b, a] - R @ S[a, a]
    B11 = S[a, a] - Y.T @ np.linalg.solve(Z, Y)
    B22 = S[b, b] - R @ B11 @ R.T
    P = (S[b, a].T - B11 @ R.T) @ np.linalg.inv(B22)
    G = np.eye(L) - P @ R
    b1 = np.linalg.solve(G, np.linalg.cholesky(G @ B11 @ G.T))
    return np.vstack([b1, R @ b1])


def ivF(u, m):
    """F statistic of the regression of each instrument on the residuals."""
    T, K = u.shape[1], len(u)
    e = m - (m @ u.T) @ np.linalg.solve(u @ u.T, u)
    return (T - K) / K * ((m ** 2).sum(1) - (e ** 2).sum(1)) / (e ** 2).sum(1)


def sico(B):
    """Column order and signs that give the largest absolute diagonal."""
    K, S = B.shape
    i, j = linear_sum_assignment(-np.abs(B[:K]))
    P = np.zeros((S, S))
    for a, b in zip(i, j):
        P[b, a] = -1 if B[a, b] < 0 else 1
    rest = [b for b in range(S) if b not in j]
    for a, b in zip(range(K, S), rest):
        P[b, a] = 1
    return P


def _sq(S):
    d, U = np.linalg.eigh(S)
    return (U * np.sqrt(np.maximum(d, 0))) @ U.T


def match(B, O):
    """Reorders the columns of B to the original shocks."""
    if B.shape[0] == B.shape[1]:
        s = _sq(O @ O.T)
        P = s @ np.linalg.solve(_sq(B @ B.T), B)
        a, b = P / np.diag(s)[:, None], O / np.diag(s)[:, None]
    else:
        a, b = B, O
    a, b = a / np.linalg.norm(a, axis=0), b / np.linalg.norm(b, axis=0)
    C = b.T @ a
    _, j = linear_sum_assignment(-np.abs(C))
    return B[:, j] * np.where(C[np.arange(len(j)), j] < 0, -1, 1)


def rot(th, d):
    W = np.eye(d)
    for a, (i, j) in zip(th, itertools.combinations(range(d), 2)):
        G = np.eye(d)
        G[i, i] = G[j, j] = np.cos(a)
        G[i, j], G[j, i] = -np.sin(a), np.sin(a)
        W = W @ G
    return W


@njit(cache=True, parallel=True, fastmath=True)
def _mdcov(S):
    """Sum over components of the distance covariance (U statistic) between a component and the others."""
    n, d = S.shape
    sx, sy, sxy = np.zeros((n, d)), np.zeros((n, d)), np.zeros((n, d))
    for i in prange(n):
        for k in range(n):
            t = 0.
            for j in range(d):
                t += (S[i, j] - S[k, j]) ** 2
            for j in range(d):
                a = S[i, j] - S[k, j]
                x, y = abs(a), np.sqrt(max(t - a * a, 0.))
                sx[i, j] += x
                sy[i, j] += y
                sxy[i, j] += x * y
    o = 0.
    for j in range(d):
        A, X, Y, C = 0., 0., 0., 0.
        for i in range(n):
            A += sxy[i, j]
            X += sx[i, j]
            Y += sy[i, j]
            C += sx[i, j] * sy[i, j] - sxy[i, j]
        o += A / (n * (n - 1.)) + X * Y / (n * (n - 1.)) ** 2 - 2 * C / (n * (n - 1.) * (n - 2.))
    return o


def dcica(E, iters=100, w=None):
    """Independent components by distance covariance (Matteson and Tsay 2017). E: observations x components."""
    d = E.shape[1]
    f = lambda t: _mdcov(E @ rot(t, d)) * 1e4
    r = optimize.minimize(f, np.zeros(d * (d - 1) // 2), method="BFGS", options=dict(gtol=1e-6, maxiter=iters, eps=1e-5))
    if d < 6:
        r = optimize.minimize(f, r.x, method="Nelder-Mead", options=dict(maxiter=iters, xatol=1e-5, fatol=1e-9))
    return rot(r.x, d)


@njit(cache=True, parallel=True, fastmath=True)
def _cvm(R):
    """Cramer-von Mises distance between the empirical copula and independence. R: ranks."""
    n, d = R.shape
    K = np.zeros((n, d))
    a = np.zeros(n)
    for i in prange(n):
        s = 0.
        for k in range(n):
            p = 1.
            for j in range(d):
                v = 1 - max(R[i, j], R[k, j]) / n
                K[i, j] += v / n
                p *= v
            s += p
        a[i] = s
    A, B, C = 0., 0., 1.
    for i in range(n):
        A += a[i]
        q = 1.
        for j in range(d):
            q *= K[i, j]
        B += q
    for j in range(d):
        s = 0.
        for i in range(n):
            s += K[i, j] / n
        C *= s
    return A / n - 2 * B + n * C


def cvm(S):
    return _cvm(stats.rankdata(S, axis=0))


def cvmica(E, seed=1, iters=100, cb=None):
    """Independent components by the Cramer-von Mises distance (Herwartz and Ploedt 2016)."""
    d = E.shape[1]
    n = d * (d - 1) // 2
    f = lambda t: cvm(E @ rot(np.atleast_1d(t), d).T)
    c = [0]

    def step(*a, **k):
        c[0] += 1
        if cb:
            cb(min(c[0] / iters, .97))
    r = optimize.differential_evolution(f, [(0, np.pi)] * n, maxiter=iters, popsize=12, seed=seed, tol=1e-8, polish=False, callback=step)
    g = np.random.default_rng(seed)
    best = (r.fun, r.x)
    for s in [r.x] + list(r.x + .3 * g.standard_normal((8, n))):
        q = optimize.minimize(f, s, method="Nelder-Mead", options=dict(maxiter=300, xatol=1e-5, fatol=1e-9))
        if q.fun < best[0]:
            best = q.fun, q.x
    return rot(np.atleast_1d(best[1]), d).T


# =============================================================== specification, diagnostics
def mic(Om, K, n, T):
    l = np.log(np.linalg.det(Om))
    s = np.log(T)
    return [l + c * K * n / T for c in (2, 2 * np.log(s), s)] + [np.linalg.det(Om) * ((T + n) / (T - n)) ** K]


def lagsel(y, D, pmax, breaks=0, trim=.15, btype="const", dummy=False):
    """Criteria for p = 1..pmax, jointly with `breaks` unknown break dates. Rows: p, dates, AIC, HQC, SIC, FPE."""
    K, T = y.shape
    h = max(int(trim * T), 1) if trim < 1 else int(trim)
    if breaks and h <= pmax + (btype != "const"):
        raise ModelError("The segments between breaks must be longer than the largest lag. Use fewer lags or longer segments.")
    taus = [()] if not breaks else [c for c in itertools.combinations(range(1, T + 1), breaks) if min(np.diff((1,) + c + (T + 1,))) >= h]
    if not taus:
        raise ModelError("The sample is too short for this number of breaks and minimum segment.")
    o = []
    Y = y[:, pmax:]
    for p in range(1, pmax + 1):
        Z0 = lagstack(y[:, pmax - p:], p, D.v)
        for c in taus:
            d = D_(T, "none", c if btype != "const" else (), c if btype != "trend" else (), [t + j for t in c for j in range(p)] if dummy else ()).v[:, pmax:]
            Z = np.vstack([Z0, d])
            try:
                E = Y - (Y @ Z.T) @ np.linalg.solve(Z @ Z.T, Z)
            except np.linalg.LinAlgError:
                continue
            o.append([p, *c, *mic(E @ E.T / E.shape[1], K, len(Z), E.shape[1])])
    return np.array(o)


def lagpanel(Y, t0, type, pmax, breaks=0, trim=.15, btype="const", dummy=False, cb=None):
    """Criteria of the whole panel: one lag order and the same break dates for all units, own coefficients for each unit.
    Rows: p, dates (calendar codes), AIC, HQC, SIC, log FPE; sums over units weighted by their periods."""
    A, n = {}, 0
    for i, y in enumerate(Y):
        a = lagsel(y, D_(y.shape[1], type), pmax, breaks, trim, btype, dummy)
        T = y.shape[1] - pmax
        n += T
        for q in a:
            k = (int(q[0]), *(int(b) + t0[i] - 1 for b in q[1:1 + breaks]))
            v = A.setdefault(k, [0, np.zeros(4)])
            v[0] += 1
            v[1] += T * np.r_[q[1 + breaks:4 + breaks], np.log(q[4 + breaks])]
        if cb:
            cb((i + 1) / len(Y))
    o = np.array([[*k, *(v[1] / n)] for k, v in A.items() if v[0] == len(Y)])
    if not len(o):
        raise ModelError("No break date lies inside the sample of every unit. Use a shorter minimum segment or a balanced sample.")
    return o


def fisher(P):
    """Panel tests from the p-values of independent units (Maddala and Wu 1999; Choi 2001). Columns: P, its p, Z, its p."""
    P = P[np.isfinite(P)]
    n = len(P)
    if n < 2:
        return np.full(4, np.nan)
    a, z = -2 * np.log(np.maximum(P, 1e-300)).sum(), stats.norm.ppf(np.clip(P, 1e-300, 1 - 1e-16)).sum() / np.sqrt(n)
    return np.array([a, stats.chi2.sf(a, 2 * n), z, stats.norm.cdf(z)])


def nfactors(X, kmax, iters=4, diff=False, center=False, scale=False):
    """Bai and Ng (2002), Bai (2004), Onatski (2010), Ahn and Horenstein (2013). X: periods x series."""
    T, M = X.shape
    x = np.diff(X, axis=0) if diff else X
    x = x - x.mean(0) if center else x
    if scale:
        x = x / np.sqrt((x ** 2).sum(0) / (len(x) - 1))
    e = np.linalg.svd(x, compute_uv=False) ** 2 / (T - diff)
    C2 = len(e)
    kmax = int(min(kmax, C2 - 6))
    if kmax < 1:
        raise ModelError("The panel is too small to choose the number of factors.")
    k = np.arange(kmax + 1)
    s = e.sum()
    v0 = np.r_[s / (C2 * np.log(C2)), e[:kmax + 1]]
    st = v0 / (s - np.r_[0, e[:kmax + 1]].cumsum())
    ER, GR = v0[:-1] / v0[1:], np.log(1 + st[:-1]) / np.log(1 + st[1:])
    dl = e[:kmax] - e[1:kmax + 1]
    j, h, dd = kmax + 1, [], []
    for _ in range(iters):
        if j + 4 > C2:
            break
        xx = np.column_stack([np.ones(5), np.arange(j - 1, j + 4) ** (2 / 3)])
        dd.append(2 * abs(np.linalg.lstsq(xx, e[j - 1:j + 4], rcond=None)[0][1]))
        q = np.flatnonzero(dl >= dd[-1])
        h.append(int(q[-1] + 1) if len(q) else 0)
        j = h[-1] + 1
    ed = next((h[i] for i in range(len(h) - 1) if h[i] == h[i + 1]), -1)
    V = (s - np.r_[0, e[:kmax]].cumsum()) / M
    nT = M * T
    p = np.array([(M + T) / nT * np.log(nT / (M + T)), (M + T) / nT * np.log(min(M, T)), np.log(min(M, T)) / min(M, T)])
    PC, IC = V[:, None] + k[:, None] * V[-1] * p, np.log(V)[:, None] + k[:, None] * p
    aT = T / (4 * np.log(np.log(T)))
    IPC = V[:, None] + k[:, None] * V[-1] * aT * np.column_stack([np.tile(p[:2], (kmax + 1, 1)), (M + T - k) / nT * np.log(nT)])
    pick = {f"PC{i + 1}": int(PC[:, i].argmin()) for i in range(3)} | {f"IC{i + 1}": int(IC[:, i].argmin()) for i in range(3)} | ({} if diff else {f"IPC{i + 1}": int(IPC[:, i].argmin()) for i in range(3)})
    pick |= {"Eigenvalue ratio": int(ER.argmax()), "Growth ratio": int(GR.argmax()), "Edge distribution": ed}
    return dict(ev=e, ER=ER, GR=GR, PC=PC, IC=IC, IPC=IPC, pick=pick, onatski=np.array([dd, h]))


def jb(u, pv=True):
    """Luetkepohl's multivariate normality test: JB, skewness, kurtosis."""
    u = np.atleast_2d(u)
    u = u - u.mean(1, keepdims=True)
    K, T = u.shape
    s = np.linalg.solve(np.linalg.cholesky(u @ u.T / T), u)
    a, b = T * ((s ** 3).mean(1) ** 2).sum() / 6, T * (((s ** 4).mean(1) - 3) ** 2).sum() / 24
    r = np.array([a + b, a, b])
    return np.r_[r, stats.chi2.sf(r, np.array([2, 1, 1]) * K)] if pv else r


def serial(u, X, h):
    """Breusch-Godfrey LM test and its F version (Edgerton and Shukur 1999)."""
    K, T = u.shape
    Z = np.vstack([X] + [np.hstack([np.zeros((K, i)), u[:, :T - i]]) for i in range(1, h + 1)])
    r = lambda A: u - (u @ A.T) @ np.linalg.solve(A @ A.T, A)
    e, eR = r(Z), r(X)
    S, SR = e @ e.T / T, eR @ eR.T / T
    LM = T * (K - np.trace(np.linalg.solve(SR, S)))
    m = K * h
    c = 1. if K == 1 else np.sqrt((K ** 2 * m ** 2 - 4) / (K ** 2 + m ** 2 - 5))
    q = .5 * K * m - 1
    N = T - len(X) - m - .5 * (K - m + 1)
    R = np.linalg.det(SR) / np.linalg.det(S)
    F = (R ** (1 / c) - 1) * (N * c - q) / (K * m)
    return LM, stats.chi2.sf(LM, h * K * K), F, stats.f.sf(F, h * K * K, N * c - q)


def arch(u, h):
    K = len(u)
    i, j = np.tril_indices(K)
    s = u[i] * u[j]
    Y = s[:, h:]
    T = Y.shape[1]
    Z = np.vstack([np.ones(T)] + [s[:, h - l:s.shape[1] - l] for l in range(1, h + 1)])
    if T <= len(Z):
        return np.nan, np.nan
    e = Y - (Y @ Z.T) @ np.linalg.solve(Z @ Z.T, Z)
    LM = .5 * T * K * (K + 1) - T * np.trace(np.atleast_2d(np.cov(e)) @ np.linalg.inv(np.atleast_2d(np.cov(Y))))
    return LM, stats.chi2.sf(LM, h * K * K * (K + 1) ** 2 / 4)


def bootjb(m, i, reps=1000, seed=1, cb=None):
    """Bootstrap normality test of unit i (Kilian and Demiroglu 2000). Rows JB, skewness, kurtosis; columns: joint, each variable."""
    rng = np.random.default_rng(seed)
    K, p, T, y = m.K, m.lags[i], int(m.T[i]), m.Y[i]
    f = lambda u: np.column_stack([jb(u, False)] + [jb(u[k:k + 1], False) for k in range(K)])
    if m.vec is None:
        D, A = m.D[i].v, m.A[i]
    else:
        d = m.Df[i]
        k = [j for j, nn in enumerate(m.dn) if nn not in d.nl]
        D = np.vstack([d.D2.v, np.hstack([np.zeros((len(d.D1.v), 1)), d.D1.v[:, :-1]])])[k]
        A = np.hstack([m.A[i][:, k], m.A[i][:, m.nd[i]:]])
    L, o = np.linalg.cholesky(m.Sig[i]), []
    for r in range(reps):
        x = np.empty((K, T + p))
        s = rng.integers(0, T + 1)
        x[:, :p] = y[:, s:s + p]
        _sim(x, A, D[:, D.shape[1] - T - p:].copy(), L @ rng.standard_normal((K, T)), p, T)
        try:
            u = Panel([x], [p], **(m.a | dict(pool=None, factors=0)), _D=[m.D[i]] if m.vec is None else [Def(x, p, D1=m.Df[i].D1, D2=m.Df[i].D2)]).U[0]
            o.append(f(u))
        except (np.linalg.LinAlgError, ModelError):
            pass
        if cb and r % 20 == 0:
            cb((r + 1) / reps)
    s = f(m.U[i])
    return s, (np.array(o) > s).mean(0)
