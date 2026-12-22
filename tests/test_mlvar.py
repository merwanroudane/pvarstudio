"""Compares engine/mlvar.py with the R package mlVAR (lme4) and a random-intercept cross-lagged panel model in lavaan (tests/ref/m1.R, m2.R)."""
from util import *
import time
import pandas as pd
from engine import mlvar as M
def units(f, v):
    d = pd.read_csv(os.path.join(REF, f)); o = []
    for _, g in d.groupby('id'): a = np.full((g.t.max() - g.t.min() + 1, len(v)), np.nan); a[g.t - g.t.min()] = g[v]; o.append(a)
    return o
def ml():
    Y = units('m_ml.csv', ['a', 'b', 'c'])
    for n, k in (('cc', {}), ('oo', dict(lags=2, temporal='orthogonal', contemp='orthogonal')), ('ff', dict(temporal='fixed', contemp='fixed', scale=False)), ('cu', dict(contemp='unique', scalewithin=True)), ('ar', dict(contemp='fixed', ar=True))):
        t = time.time(); r = M.mlvar(Y, **k); t = time.time() - t; R = lambda a: S(f'm_{n}_{a}'); a = r['fit'][:, 1] - R('fit').ravel(); print(f'    {n}: {t:.1f} s, AIC minus AIC of lmer', a, 'on the boundary' if any(r['singular']) else '')
        chk(n + ' coefficients', r['B'], R('B')[:3], 1e-4); chk(n + ' s.e.', r['SE'], R('B')[3:6], 1e-3); chk(n + ' s.d. between units', r['SD'], R('B')[6:9][:, :r['SD'].shape[1]], 2e-3)
        chk(n + ' means', np.array([r['mu'], r['muse'], r['musd']]), R('mu'), 1e-3); chk(n + ' between covariance', r['Sb'], R('Sb'), 2e-3); chk(n + ' contemporaneous covariance', r['Se'], R('Se'), 1e-3)
        if n != 'ff': chk(n + ' coefficients of unit 7', r['Bu'][6], R('Bu'), 1e-3)
        if n in ('cc', 'oo', 'cu'): chk(n + ' contemporaneous covariance of unit 7', r['Seu'][6], R('Su'), 2e-3)
def ri():
    Y = units('m_ri.csv', ['p', 'q']); r = S('m_ri'); t = time.time(); m = M.RIVar(Y, 'free', scale=False); print(f'    {time.time() - t:.1f} s, gradient {m.gmax:.1e}')
    e = np.r_[m.F.ravel(), m.Se[0, 0], m.Se[0, 1], m.Se[1, 1], m.Sb[0, 0], m.Sb[0, 1], m.Sb[1, 1], m.G1[0, 0], m.G1[0, 1], m.G1[1, 1], m.mu]; chk('random-intercept VAR: estimates', e, r[:15, 0], 1e-5); chk('log likelihood', m.ll_data, r[15, 0], 1e-7)
    b, V = m.stat(lambda F, Se, Sb: np.r_[F.ravel(), Se[0, 0], Se[0, 1], Se[1, 1], Sb[0, 0], Sb[0, 1], Sb[1, 1]]); chk('standard errors (expected against observed information)', np.sqrt(np.diag(V)), r[:10, 1], .15)
    m2 = M.RIVar(Y, 'free'); chk('estimation on standardized data', m2.F * np.outer(m2.sc, 1 / m2.sc), m.F, 1e-5); chk('log likelihood, standardized', m2.ll_data, m.ll_data, 1e-7)
def dense():
    """Exact likelihood against the multivariate normal density, with missing periods and the stationary start."""
    Y = units('m_ri.csv', ['p', 'q'])[:40]; rng = np.random.default_rng(1); Y = [np.where(rng.random((len(y), 1)) < .2, np.nan, y) for y in Y]; Y = [y for y in Y if np.isfinite(y).all(1).sum() > 1]
    m = M.RIVar(Y, scale=False); F, Se, Sb, G = m.parts(m.x); ll = 0
    for y in Y:
        T = len(y); C = np.zeros((2 * T, 2 * T))
        for s in range(T):
            for t in range(s, T): c = np.linalg.matrix_power(F, t - s) @ G + Sb; C[2 * t:2 * t + 2, 2 * s:2 * s + 2] = c; C[2 * s:2 * s + 2, 2 * t:2 * t + 2] = c.T
        k = np.isfinite(y.ravel()); e = (y - m.mu).ravel()[k]; V = C[np.ix_(k, k)]; ll -= .5 * (np.linalg.slogdet(V)[1] + e @ np.linalg.solve(V, e) + k.sum() * np.log(2 * np.pi))
    chk('exact likelihood with gaps', m.ll, ll, 1e-9); print(f'    gradient {m.gmax:.1e}, eigenvalues {np.abs(np.linalg.eigvals(m.F)).round(3)}')
if __name__ == '__main__':
    import traceback
    for f in (ml, ri, dense):
        try: f()
        except Exception: traceback.print_exc(limit=-3)
    sys.exit(bool(report('-v' not in sys.argv)))
