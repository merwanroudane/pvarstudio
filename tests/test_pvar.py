"""Compares engine/pvar.py with Stata xtvar and pvar and with R panelvar (tests/ref/g1.do, g2.do, g3.R)."""
from util import *
from engine import pvar as P
Bal, Unb = (pd.read_csv(os.path.join(REF, f'g_{s}.csv')) for s in ('bal', 'unb'))
Y = ['y1', 'y2']
def G(d=Bal, **k): return P.GMM(d, 'id', 't', Y, **k)
def sb(m, xt):
    """Order of the coefficients in Stata: by equation; pvar lists the lags of each variable together."""
    K, p, q = m.K, m.p, m.q; r = [l * K + j for j in range(K) for l in range(p)] if not xt else [l * K + j for j in range(K) for l in range(p)]
    r += list(range(K * p, q)); return [c * K + e for e in range(K) for c in r]
def stata(n, m, J='e_J', df='e_df_J', tol=1e-6):
    i = sb(m, n[0] == 'x'); chk(n + ' b', m.B.T.ravel()[i], S(n + '_e_b'), tol); chk(n + ' V', m.V[np.ix_(i, i)], S(n + '_e_V'), tol); chk(n + ' Sigma', m.Sigma, S(n + '_e_Sigma'), tol) if n not in ('p4', 'p8', 'p9') else None; (chk(n + ' N', m.n, S(n + '_e_N')) if n[0] == 'x' else None)
    if m.df > 0: chk(n + ' J', m.J, S(f'{n}_{J}'), tol); chk(n + ' df', m.df, S(f'{n}_{df}'))
def rr(n, m, se=True, tol=1e-6, n0=1, i=slice(None)):  # n0: observations in the divisor
    chk(n + ' b', m.B[:, i], S(n + '_b'), tol)
    if se: chk(n + ' se', m.se()[:, i], S(n + '_se'), tol)
    chk(n + ' Sigma', m.Sigma * n0, S(n + '_S'), tol)
def xt():
    m = G(); stata('x1', m); I = S('x1irf_M')
    for j, (k, c) in enumerate((('irf', 0), ('oirf', 0), ('irf', 1), ('oirf', 1))):
        r = m.irf(k, 6, bool(c), bands='delta'); chk(f'x1 {k}{c}', r['irf'].transpose(1, 0, 2).ravel(), I[:, 1 + 2 * j]); chk(f'x1 {k}{c} se', r['se'].transpose(1, 0, 2).ravel(), I[:, 2 + 2 * j], 1e-5)
    chk('x1 roots', abs(m.roots()), S('x1st_r_Modulus')[0]); g = m.granger(); chk('x1 granger', g[:, 2], S('x1g_r_gstats')[::2, 0])
    m = G(trans='fd', lags=2, maxlag=2); stata('x2', m); chk('x2 granger', m.granger()[:, 2], S('x2g_r_gstats')[::2, 0])
    e = dict(exog=['x'], endog=['w'], predet=['v']); stata('x3', G(iv='collapse', **e)); stata('x4', G(trans='fd', steps='one', vce='robust')); stata('x5', G(winit='identity', iv='collapse')); stata('x7', G(vce='robust', maxlag=3, lags=2, iv='collapse'))
    d = Unb[Unb.id != 50]; stata('x9', G(d)); stata('x10', G(d, steps='one', vce='robust'))
    stata('x8', G(Unb, trans='fd', iv='collapse', exog=['x']))
def soc():
    for n, f in (('psoc_r_stats', lambda p, **k: G(preset='pvar', lags=p, ivlags=range(1, 5), **k)), ('x7soc_r_results', lambda p, **k: G(lags=p, vce='robust', maxlag=3, iv='collapse', **k))):
        a = f(3); m = [f(p, smp=a.sample) for p in (1, 2, 3)]; R = S(n)
        if n[0] == 'p': A = np.array([[q.cd(), q.J, q.pJ, *q.mmsc()] for q in m]); chk('pvarsoc', A[:, 1:], R[:, 1:]); chk('pvarsoc CD', A[2, 0], R[2, 0])  # pvarsoc divides by the full-sample variance for the shorter lags
        else: chk('xtvarsoc', [[q.n, q.J, q.df, q.pJ, *q.mmsc()[[1, 0, 2]]] for q in m[:2]], R[:2, 3:][:, [0, 2, 3, 4, 5, 6, 7]])
def pv():
    a = lambda d=Bal, **k: G(d, preset='pvar', **k); s = lambda n, m: stata(n, m, 'e_J', 'e_J_df')
    s('p1', a(ivlags=[1])); m = a(lags=2, ivlags=range(1, 5)); s('p2', m); chk('p2 granger', m.granger()[:, 2], S('p2g_r_pgstats')[::2, 0]); chk('p2 roots', np.sort(abs(m.roots())), np.sort(S('p2st_r_Modulus').ravel()))
    s('p3', a(trans='fd', ivlags=[2])); s('p4', a(td=True, exog=['x'], vce='robust', ivlags=[1, 2])); s('p5', a(ivlags=range(1, 5), missing='zero')); s('p6', a(ivlags=range(1, 4), vce='cluster'))
    m = a(td=True, lags=2, ivlags=[1, 2]); s('p9', m); chk('p9 Sigma[2]', m.Sigma[1], S('p9_e_Sigma')[1]); s('p7', a(Unb, ivlags=range(1, 4))); s('p8', a(Unb, td=True, trans='fd', exog=['x'], ivlags=[2]))
def pr():
    a = lambda **k: G(preset='panelvar', **k); T = dict(steps='two'); O = dict(steps='one', vce='robust'); xv = dict(exog=['x'], predet=['v'])
    m = a(trans='fd'); rr('r1', m); chk('r1 J', [m.J, m.df, m.pJ], S('r1_J')); f = lambda r: r['irf'].transpose(1, 2, 0).reshape(-1, 2)
    chk('r1 oirf', f(m.irf('oirf', 6, bands=None)), S('r1_oirf')); chk('r1 girf', f(m.irf('girf', 6, bands=None)), S('r1_girf')); chk('r1 fevd', m.fevd(7)[:, :, 1:].transpose(0, 2, 1).reshape(-1, 2), S('r1_fevd')); chk('r1 fe', m.fe, S('r1_fe')); chk('r1 roots', abs(m.roots()), S('r1_st').ravel())
    rr('r2', a(**O)); m = a(system=True, iv='collapse'); rr('r3', m, n0=1297 / 1397); chk('r3 J', m.J, S('r3_J')[0, 0]); m = a(lags=2, system=True, iv='collapse', trans='fd', **xv); rr('r4', m, i=[0, 1, 2, 3, 5, 4, 6]); chk('r4 J', m.J, S('r4_J')[0, 0]); m = a(maxlag=3, prelags=(1, 3), **xv); rr('r5', m, i=[0, 1, 3, 2])
    rr('r6', a(system=True, trans='fd', **O)); rr('r7', a(system=True, predet=['v'], **O), n0=1296 / 1396); rr('r8', a(steps='iter', iv='collapse')); rr('r9', a(pca=1))
    m = P.FE(Bal, 'id', 't', Y, 2, ['x'], center='own'); rr('f1', m); chk('f1 oirf', f(m.irf('oirf', 6, bands=None)), S('f1_oirf'))
    for n, x in (('h1', []), ('h2', ['x'])): m = P.FE(Bal, 'id', 't', Y, 1, x, 'hk', center='own'); chk(n + ' ols', m.ols, S(n + '_ols').T[:2]); chk(n + ' b', m.B, S(n + '_b')[:2]); chk(n + ' se', m.se().T, S(n + '_se')[:, :2])
if __name__ == '__main__':
    import traceback
    for f in (xt, soc, pv, pr):
        try: f()
        except Exception: traceback.print_exc(limit=-2)
    sys.exit(bool(report('-v' not in sys.argv)))
