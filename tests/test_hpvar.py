"""Compares engine/hpvar.py with the R package bpvars (tests/ref/h1.R): conditional draws, posteriors, forecasts."""
from util import *
from engine import hpvar as H
R = lambda n: S('h_' + n)
Y = np.split(R('Y'), 10); C, N, K = 6, 4, 5
f3 = lambda n, *s: R('in_' + n).reshape(s, order='F')
def cond():
    Ac, Sc = f3('Ac', K, N, C).transpose(2, 0, 1).copy(), f3('S', N, N, C).transpose(2, 0, 1).copy(); A, V, Sg = f3('A', K, N).copy('C'), f3('V', K, K).copy('C'), f3('Sg', N, N).copy('C')
    Si, Vi = np.array([H.sym(np.linalg.inv(s)) for s in Sc]), H.sym(np.linalg.inv(V)); s, m, w, nu = .7, .8, 1.3, 9.5; M = np.eye(K)[:, :N].copy(); W = np.diag([1., 1, 1, 1, 10]); H.seed_(1); n = 10000
    def cmp(name, d):
        r = R(name); d = np.array(d); se = r[1] / np.sqrt(n) + 1e-9; chk(name + ' mean, in s.e.', (d.mean(0) - r[0]) / se / 6, 0 * r[0], 1.); chk(name + ' sd ratio', d.std(0) / r[1], np.ones(len(r[1])), .12)
    f = lambda t: np.concatenate([x.ravel('F') for x in t])
    cmp('m', [[H.draw_m(A, Vi, s, M, 1., 1., w)] for _ in range(n)]); cmp('w', [[H.draw_w(Vi, W, 1., 1., 5., True)] for _ in range(n)]); cmp('s', [[H.draw_s(A, Vi, Sg, m, M, 1., 3., 5.)] for _ in range(n)])
    cmp('Sig', [H.draw_S(Si, nu, s, 5.).ravel('F') for _ in range(n)]); cmp('AV', [f(H.draw_AV(Ac, Si, s, m, w, M, W, 5.)[:2]) for _ in range(n)])
    y = Y[0][1:].copy(); x = np.column_stack([Y[0][:-1], np.ones(len(y))]).copy(); cmp('AS', [f(H.draw_AS(y, x, A, Vi, (nu - N - 1) * Sg, nu)) for _ in range(n)])
    g = [7., 8, 10, 20, 50]; k = np.array([H.lk_nu(v, C, N, sum(map(H.ld, Sc)), H.ld(Sg), sum((Sg * q).sum() for q in Si), 1 / 72) for v in g]); r = R('nu').ravel(); chk('kernel of nu, differences', np.diff(k), np.diff(r), 1e-6)
def post():
    kw = dict(asis=True, first='mean', draws=20000, burn=5000)
    def cmp(n, m, S_=True):
        a, h = R(n + '_A'), R(n + '_h'); q = lambda f: f(m.A, 0).transpose(1, 2, 0).ravel('F'); chk(n + ' A mean, in posterior s.d.', (q(np.mean) - a[:, 0]) / a[:, 1], 0 * a[:, 0], .5); chk(n + ' A sd ratio', np.median(q(np.std) / a[:, 1]), 1., .12)
        b = R(n + '_S'); q = lambda f: f(m.S, 0).transpose(1, 2, 0).ravel('F'); chk(n + ' Sigma mean, in posterior s.d.', (q(np.mean) - b[:, 0]) / b[:, 1], 0 * b[:, 0], .35); print('   ', n, 'nu m w s:', m.H.mean(0).round(3), h[:, 0].round(3), 'sd', m.H.std(0).round(3), h[:, 1].round(3), 'accept', round(m.acc, 2))
    def fc(n, m, **k):
        F = m.forecast(3, **k)[0]; r = R(n); mu = np.moveaxis(F.mean(0), 0, -1).transpose(1, 0, 2).reshape(12, 10, order='F'); sd = np.moveaxis(F.std(0), 0, -1).transpose(1, 0, 2).reshape(12, 10, order='F'); chk(n + ' mean, in s.d.', (mu - r[:12]) / np.maximum(r[12:], 1e-9) * (r[12:] > 1e-9), 0 * mu, .3); chk(n + ' sd ratio', np.median((sd / np.maximum(r[12:], 1e-9))[r[12:] > 1e-9]), 1., .12)
    if not os.path.exists(os.path.join(REF, 'h_gprior_h.txt')): print('waiting for the other references')
    m = H.HP(Y, **kw); cmp('panel', m); fc('panel_f', m); c = np.full((10, 3, 4), np.nan); c[:, :, 0] = np.array([y[-1, 0] + .02 for y in Y])[:, None]; fc('panel_c', m, cond=c)
def dense():
    """Density used by the rescaling step against a dense Gaussian marginal likelihood."""
    r = np.random.default_rng(1); C, K, N, G, T = 5, 4, 2, 2, 9; ga = np.array([0, 1, 0, 1, 1]); W = np.diag([1., 1, 4, 10]); M = np.eye(K)[:, :N].copy(); m, s, eta, sw, aw = .8, .6, 3., 1., 1.
    def wis(n, k): x = r.normal(size=(k, n)); return x.T @ x / k
    V = wis(K, 9); Sc = np.array([wis(N, 9) + .1 * np.eye(N) for _ in range(C)]); Si = np.linalg.inv(Sc); X, Y_ = r.normal(size=(C, T, K)), r.normal(size=(C, T, N))
    F = np.array([np.linalg.cholesky(x.T @ x) for x in X]); c0 = np.array([np.linalg.solve(f, x.T @ y) for f, x, y in zip(F, X, Y_)]); c1 = c0 @ Si
    def f(t):
        z, out = np.zeros((G, K * N)), np.zeros((G, K, N)); v = H._lsc(t, (Si, F, c0, c1, V, H.inv(V), W, M, ga, np.array([H.ld(V), aw + K * eta / 2, eta, sw, m, s]), z, out), np.array([G, 1])); return v, out
    def g(t):
        U = V * np.exp(np.add.outer(t, t)); v = -.5 * (eta + K + 1) * np.linalg.slogdet(U)[1] + (K + 1) * t.sum() - (aw + K * eta / 2) * np.log(1 / sw + .5 * np.trace(W @ np.linalg.inv(U))); B = []
        for j in range(G):
            i = np.where(ga == j)[0]; Z = np.vstack([np.kron(np.eye(N), X[c]) for c in i]); mu = (m * M).ravel('F'); S0 = np.kron(s * np.eye(N), U); O = Z @ S0 @ Z.T
            for a, c in enumerate(i): q = slice(a * T * N, (a + 1) * T * N); O[q, q] += np.kron(Sc[c], np.eye(T) + X[c] @ U @ X[c].T)
            e = np.concatenate([Y_[c].ravel('F') for c in i]) - Z @ mu; v += -.5 * np.linalg.slogdet(O)[1] - .5 * e @ np.linalg.solve(O, e); B.append((mu + S0 @ Z.T @ np.linalg.solve(O, e)).reshape(K, N, order='F'))
        return v, np.array(B)
    t0 = np.zeros(K)
    for t in (r.normal(size=K), np.full(K, -3.), np.array([5, -5, 1, 0.])): a, b = f(t), g(t); chk('density of the rescaling step', [a[0] - f(t0)[0]], [b[0] - g(t0)[0]], 1e-8); chk('mean of the global coefficients', a[1], b[1], 1e-8)
def bounds():
    """Bounded forecasts against rejection sampling."""
    m = H.HP(Y, asis=True, first='mean', draws=6000, burn=1500); lb, ub = [-np.inf, 0, 0, 0], [np.inf, 100, 100, 100]; F = m.forecast(1, lb=lb, ub=ub)[0]; rng = np.random.default_rng(1)
    for c in (0, 2, 4, 6):
        mu = np.append(Y[c][-1], 1.) @ m.A[:, c]; L = np.linalg.cholesky(m.S[:, c]); e = np.full((6000, 4), np.nan)
        for _ in range(400):
            k = np.isnan(e[:, 0])
            if not k.any(): break
            z = mu[k] + np.einsum('nij,nj->ni', L[k], rng.normal(size=(k.sum(), 4))); ok = ((z > lb) & (z < ub)).all(1); e[np.where(k)[0][ok]] = z[ok]
        chk(f'unit {c + 1}: bounded forecast mean, in s.d.', (F[:, c, 0].mean(0) - np.nanmean(e, 0)) / np.nanstd(e, 0), np.zeros(4), .08); chk(f'unit {c + 1}: bounded forecast sd ratio', F[:, c, 0].std(0) / np.nanstd(e, 0), np.ones(4), .06)
def nested():
    """The other variants through cases with a known answer."""
    q = np.concatenate(Y); z = [(y - q.mean(0)) / q.std(0) for y in Y]
    kw = dict(draws=30000, burn=3000, thin=2)
    a, b = H.HP(z, **kw), H.HP(z, kind='gprior', groups=[0] * 10, **kw); chk('group prior with one group = panel, A in s.d.', (a.A.mean(0) - b.A.mean(0)) / a.A.std(0), 0 * a.A[0], .4); chk('same, median sd ratio', np.median(a.A.std(0) / b.A.std(0)), 1., .15); chk('same, Sigma in s.d.', (a.S.mean(0) - b.S.mean(0)) / a.S.std(0), 0 * a.S[0], .2)
    rng = np.random.default_rng(3); B = [np.array([[.8, .1], [0, .5]]), np.array([[.1, -.4], [.3, .9]])]; t = np.arange(12) % 2; D = []
    for c in range(12):
        y = np.zeros((80, 2))
        for k in range(1, 80): y[k] = y[k - 1] @ B[t[c]] + rng.normal(size=2)
        D.append(y[20:])
    for k in ('group', 'gprior'):
        m = H.HP(D, kind=k, G=2, stationary=[True, True], draws=1000, burn=1500, seed=2); a = np.array([np.bincount(m.ga[:, c], minlength=2) for c in range(12)]).argmax(1); chk(k + ': estimated groups', [float((a == t).all() or (a == 1 - t).all())], [1.], 0)
        chk(k + ': coefficients of the groups', np.array([m.A.mean(0)[c, :2] for c in range(12)]), np.array([B[t[c]] for c in range(12)]), .45)
    m = H.HP(Y, kind='jaro', draws=1000, burn=500, scale=True); print('    jaro s', np.percentile(m.H[:, 3], [5, 50, 95]).round(3))
    a = H.HP(D, kind='jaro', draws=1000, burn=500); chk('jaro: unit coefficients', a.A.mean(0)[:, :2], np.array([B[t[c]] for c in range(12)]), .45)
    a = H.HP(Y, p=2, scale=True, draws=300, burn=100); b = H.HP(z, p=2, draws=300, burn=100); chk('standardized sampler = standardized data', a.forecast(4)[0], b.forecast(4)[0] * q.std(0) + q.mean(0), 1e-8)
if __name__ == '__main__':
    import traceback
    for f in (cond, dense, post, bounds, nested):
        if len(sys.argv) > 2 and f.__name__ not in sys.argv[2:]: continue
        try: f()
        except Exception: traceback.print_exc(limit=-3)
    sys.exit(bool(report('-v' not in sys.argv)))
