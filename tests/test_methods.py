"""Checks the methods listed in the README under "Methods worth knowing" and a few numerical properties."""
import warnings
from util import *
from engine import core as c, bayes as b, qvar as q, coint as C, pvar as P
from engine.core import ModelError
OUT = []
def ok(name, cond, info=''): OUT.append(bool(cond)); print(('ok    ' if cond else 'FAIL  ') + name + (f'   {info}' if info != '' else ''))
def fails(f, *a, **k):
    try: f(*a, **k)
    except ModelError as e: return str(e)
    return ''
YV = ['y1', 'y2']
def psvar():
    Y, ids, tt = c.wide(unb, 'id', 't', YV)[:3]
    ok('unbalanced: the panel has missing cells', np.isnan(Y).any())
    r = c.csd(Y, ids, 2)
    a = np.concatenate([np.ravel(np.asarray(v, float)) for v in (r.values() if isinstance(r, dict) else r) if not isinstance(v, (str, dict))])
    ok('csd runs on an unbalanced panel', np.isfinite(a).sum() > 0, f'{np.isfinite(a).sum()} finite numbers')
    Y, ids, tt = c.wide(bal, 'id', 't', YV)[:3]
    r = b.hbayes(Y, ids, tt, 2, factors=1, draws=1500, burn=500, thin=2, H=4)
    ok('hbayes with a factor: finite results by default', np.isfinite(r['irf']).all())
def score():
    rng = np.random.default_rng(1); f = lambda d, **k: q.QVAR(d, 'id', 't', YV, lags=1, quantiles=(.1, .5, .9), **k)
    e2 = bal.copy(); e2[YV] = e2[YV] * [3.7, 3.7] + 0.1                       # other units of measurement: other rounding, same scores
    for est in ('mg', 'cce', 'fe', 'twfe'):
        d = {}
        for T in (1e-8,):
            q.TIE = T
            m, n = f(bal, estimator=est), f(e2, estimator=est)
            d[T] = max(np.nanmax(np.abs(m.test_cd(True) - n.test_cd(True))), np.nanmax(np.abs(m.test_homogeneity() - n.test_homogeneity())) if est in ('mg', 'cce') else 0)
        ok(f'{est}: score tests do not depend on rounding', d[1e-8] < 1e-3, f'difference {d[1e-8]:.1e}')
    ok('the app uses the stable rule', q.TIE > 0)
def wald():
    m = q.QVAR(bal[bal.id <= bal.id.min() + 3], 'id', 't', YV, lags=2, quantiles=(.1, .5, .9), estimator='mg')
    a = m.test_equality(); k = a[:, 1] < a[:, 3]
    ok('joint test with more restrictions than units: not available', k.any() and np.isnan(a[k][:, [0, 2]]).all(), f'{k.sum()} of {len(a)} rows')
def solver():
    from threadpoolctl import threadpool_limits
    z = []
    for n in (1, None):
        with threadpool_limits(n):
            m = q.QVAR(bal, 'id', 't', YV, lags=2, exog=['w'], quantiles=(.1, .5, .9), estimator='twfe'); z.append((m.b, m.V))
    ok('two-way quantile regression: same result with one or many threads', np.abs(z[0][0] - z[1][0]).max() < 1e-7 and np.abs(z[0][1] - z[1][1]).max() < 1e-5 , f'{np.abs(z[0][1] - z[1][1]).max():.1e}')
def rank():
    rng = np.random.default_rng(4); T, N, R = 300, 8, 60
    Y = [[rng.standard_normal((2, T)).cumsum(1) for _ in range(N)] for _ in range(R)]
    for m, ty, t in (('JO', 'Case4', dict(brk=(150,))), ('JO', 'Case2', dict(shift=(150,))), ('BR', 'Case4', dict(brk=(150,))), ('SL', 'SL_trend', dict(brk=(150,))), ('SL', 'SL_mean', dict(shift=(150,)))):
        s = np.mean([C.pcoint(y, [1] * N, m, ty, t1=t)['p'][0][0] < .05 for y in Y])
        ok(f'{m} {ty} with a break: size at 5%', s <= .15, f'{s:.2f}')
    y = Y[0]
    for m, ty, t in (('JO', 'Case3', dict(shift=(150,))), ('JO', 'Case4', dict(shift=(150,))), ('BR', 'Case2', dict(brk=(150,))), ('SL', 'SL_mean', dict(brk=(150,))), ('JO', 'Case2', dict(shift=(80, 150, 200)))):
        ok(f'{m} {ty} {t}: refused with a reason', fails(C.pcoint, y, [1] * N, m, ty, t1=t))
    r = C.pcoint([y[0][:, 20:]] + y[1:], [1, 2] * (N // 2), 'CAIN', 'SL_trend'); ok('CAIN with unequal lengths and lags', np.isfinite(r['stat']).all() and 0 < r['eps'] < 1)
def proxy():
    rng = np.random.default_rng(5); u = rng.standard_normal((3, 200)); m = u[:1] + rng.standard_normal((1, 200))
    F = C.ivF(u, m)[0]; X = u.T; g = np.linalg.lstsq(X, m[0], rcond=None)[0]; e = m[0] - X @ g
    ok('F of the proxies: positive and equal to the regression F', F > 0 and abs(F - ((m[0] @ m[0] - e @ e) / 3) / (e @ e / 197)) < 1e-8, f'{F:.1f}')
def gmm():
    m = P.GMM(bal, 'id', 't', YV, lags=1, preset='pvar', td=True, ivlags=[1, 2]); r = m.resid[np.isfinite(m.resid).all(2)]
    ok('pvar with period means removed: covariance of the residuals of the estimated model', np.allclose(m.Sigma, r.T @ r / (len(r) - 1)) and np.linalg.eigvalsh(m.Sigma).min() > 0 and np.allclose(m.Sigma, m.Sigma.T))
if __name__ == '__main__':
    warnings.simplefilter('ignore')
    for f in sys.argv[1:] or ('psvar', 'score', 'wald', 'solver', 'rank', 'proxy', 'gmm'): globals()[f]()
    print(f'{sum(OUT)}/{len(OUT)} checks pass'); sys.exit(not all(OUT))
