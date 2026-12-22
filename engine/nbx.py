"""Compiled helpers shared by the samplers."""
import threading
import warnings
import numpy as np
import numba
from numba import njit

warnings.filterwarnings("ignore", category=numba.errors.NumbaPerformanceWarning)
jit = njit(cache=True, nogil=True)
ca = np.ascontiguousarray


@jit
def seed_nb(s):
    np.random.seed(s)


@jit
def chol(S):
    """Lower Cholesky factor; adds a small ridge when needed, NaN when it fails."""
    n = S.shape[0]
    tr = 0.0
    for i in range(n):
        tr += S[i, i]
    for tr_ in range(9):
        rid = 0.0 if tr_ == 0 else tr / n * 10.0 ** (tr_ - 13)
        L = np.zeros((n, n))
        ok = True
        for i in range(n):
            for j in range(i + 1):
                s = .5 * (S[i, j] + S[j, i])
                if i == j:
                    s += rid
                for k in range(j):
                    s -= L[i, k] * L[j, k]
                if i == j:
                    if not s > 0:
                        ok = False
                        break
                    L[i, i] = np.sqrt(s)
                else:
                    L[i, j] = s / L[j, j]
            if not ok:
                break
        if ok:
            return L
    return np.full((n, n), np.nan)


@jit
def lsolve(L, b):
    n = len(b)
    x = b.copy()
    for i in range(n):
        for k in range(i):
            x[i] -= L[i, k] * x[k]
        x[i] /= L[i, i]
    return x


@jit
def ltsolve(L, b):
    """Solves L'x = b."""
    n = len(b)
    x = b.copy()
    for i in range(n - 1, -1, -1):
        x[i] /= L[i, i]
        for k in range(i):
            x[k] -= L[i, k] * x[i]
    return x


@jit
def ndraw(Q, b):
    L = chol(Q) if Q.shape[0] <= 80 else np.linalg.cholesky(Q)
    return ltsolve(L, lsolve(L, b) + np.random.standard_normal(len(b)))


@jit
def sinv(A):
    R = np.linalg.inv(ca(A))
    return .5 * (R + R.T)


@jit
def wish(S, df):
    L = chol(sinv(.5 * (S + S.T)))
    n = S.shape[0]
    A = np.zeros((n, n))
    for i in range(n):
        A[i, i] = np.sqrt(np.random.chisquare(df - i))
        for j in range(i):
            A[i, j] = np.random.standard_normal()
    A = L @ A
    return A @ A.T


@jit
def igam(a, b):
    """Inverse gamma, shape a and scale b."""
    return 1.0 / np.random.gamma(a, 1.0 / b)


@jit
def kron(A, B):
    m, n = A.shape
    p, r = B.shape
    out = np.empty((m * p, n * r))
    for i in range(m):
        for j in range(n):
            for k in range(p):
                for l in range(r):
                    out[i * p + k, j * r + l] = A[i, j] * B[k, l]
    return out


@jit
def irf(A, B, H, cum):
    """Flat responses: shock, response, step (step fastest)."""
    K = A.shape[0]
    p = A.shape[1] // K
    S = B.shape[1]
    X = np.zeros((H + 1, K, S))
    X[0] = B
    for h in range(1, H + 1):
        C = np.zeros((K, S))
        for j in range(1, min(p, h) + 1):
            C += ca(A[:, (j - 1) * K:j * K]) @ X[h - j]
        X[h] = C
    R = np.empty(S * K * (H + 1))
    c = 0
    for m in range(S):
        for j in range(K):
            a = 0.0
            for h in range(H + 1):
                a = a + X[h, j, m] if cum[j] else X[h, j, m]
                R[c] = a
                c += 1
    return R


@jit
def maxroot(A):
    K = A.shape[0]
    n = A.shape[1]
    C = np.zeros((n, n), dtype=np.complex128)
    for i in range(K):
        for j in range(n):
            if not np.isfinite(A[i, j]):
                return np.nan
            C[i, j] = A[i, j]
    for i in range(n - K):
        C[K + i, i] = 1.0
    return np.abs(np.linalg.eigvals(C)).max()


def run(fn, args, total, cb=None, prog=None):
    """Runs a compiled sampler; cb(share) is called while it works."""
    prog = np.zeros(2, np.int64) if prog is None else prog
    if cb is None:
        return fn(*args, prog)
    box = {}

    def go():
        try:
            box["r"] = fn(*args, prog)
        except BaseException as e:
            box["e"] = e
    th = threading.Thread(target=go, daemon=True)
    th.start()
    while th.is_alive():
        th.join(.25)
        cb(min(prog[0] / total, 1.0))
    if "e" in box:
        raise box["e"]
    return box["r"]


def summ(D, level):
    e = (100 - level) / 200
    return np.column_stack([D.mean(0), D.std(0, ddof=1)] + [np.quantile(D, p, axis=0) for p in (.5, e, 1 - e)])


def _nwvar(x):
    n = len(x)
    d = x - x.mean()
    l = min(n - 1, int(4 * (n / 100) ** (2 / 9)) + 4)
    v = d @ d / n
    for j in range(1, l + 1):
        v += 2 * (1 - j / (l + 1)) * (d[:n - j] @ d[j:]) / n
    return max(v, 1e-300)


def diag(x):
    """Autocorrelation of order 10 and Geweke z."""
    n = len(x)
    d = x - x.mean()
    m = d @ d
    if n < 40 or m <= 0:
        return np.full(2, np.nan)
    x1, x2 = x[:int(.1 * n)], x[int(np.ceil(.5 * n)) - 1:]
    return np.array([d[:n - 10] @ d[10:] / m,
                     (x1.mean() - x2.mean()) / np.sqrt(_nwvar(x1) / len(x1) + _nwvar(x2) / len(x2))])


def irf_plan(nk, m):
    ni = min(nk, max(200, int(2.5e7 // m)))
    st = int(np.ceil(nk / ni))
    return st, nk // st
