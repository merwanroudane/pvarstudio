"""Compares engine/coint.py with the R package pvars (tests/ref/c1.R, c2.R)."""
from util import *
from engine import coint as C
d = pd.read_csv(os.path.join(REF, 'c_pcap.csv')); ids = list(dict.fromkeys(d.id_i)); V = ['g', 'k', 'l', 'y']   # the last year is missing
def un(v=V, k=None): return [d[d.id_i == i][v].to_numpy()[:60].T for i in (ids if k is None else ids[:k])]
L = un(); U = [y.copy() for y in L]; U[0] = U[0][:, 4:]; U[2] = U[2][:, 2:]; L3 = un(['g', 'k', 'y']); N = len(L); lg = [2 + i % 2 for i in range(N)]; two = [2] * N
R = lambda n: S('c_' + n)
# tolerance for models with trending levels
TOL = 1e-4
def pt(n, r, u=True):
    chk = lambda a, b, c: globals()['chk'](a, b, c, TOL)
    if not u: chk(n + ' units', r['S'], R(n + '_s')); chk(n + ' units p', r['P'], R(n + '_p')); return
    chk(n + ' panel', r['stat'], R(n + '_ps')); chk(n + ' panel p', r['p'], R(n + '_pp')); chk(n + ' units', r['S'], R(n + '_s')); chk(n + ' units p', r['P'], R(n + '_p'))
def rank():
    P = C.pcoint
    for k in range(1, 5): pt(f'jo{k}', P(U, two, 'JO', f'Case{k}'))
    pt('jof', P(L, lg, 'JO', 'Case4', factors=2)); pt('jod', P(L, two, 'JO', 'Case4', dict(shift=[30]), dict(impulse=[40], season=4), asis=True))
    pt('br3', P(U, lg, 'BR', 'Case3')); pt('br4', P(L, two, 'BR', 'Case4', iterations=2)); pt('slt', P(U, lg, 'SL', 'SL_trend')); pt('slm', P(L, two, 'SL', 'SL_mean', dict(shift=[25]))); pt('slf', P(L, lg, 'SL', 'SL_trend', factors=2))
    a = P(U, lg, 'CAIN', 'SL_trend'); pt('ca', a, False)
    chk('ca Hartung', a['stat'][:2], R('ca_ps')[:2], TOL)
    pt('cab', P(L, two, 'CAIN', 'SL_trend', dict(brk=[25])))
def unit():
    c, y = C.coint_unit, L[1]; z = y[[0, 1, 3]]; f = lambda n, a: chk('unit ' + n, a, R(n))
    f('u1', c(y, 2, 'JO', 'Case4')); f('u2', c(y, 2, 'JO', 'Case4', dict(brk=[20, 40]))); f('u3', c(y, 3, 'JO', 'Case2', dict(shift=[30]))); f('u4', c(z, 2, 'JO', 'Case4', x=y[2:3], q=2)); f('u5', c(z, 2, 'JO', 'Case4', dict(brk=[22]), x=y[2:3], q=2))
    f('u6', c(y, 2, 'SL', 'SL_trend', dict(brk=[20, 45], shift=[30]))); f('u7', c(y, 2, 'SL', 'SL_mean'))
def M(n, m, sel=None, A=True, tol=TOL):
    if A: chk(n + ' A', np.hstack(m.A) if sel is None else np.hstack([a[:, sel] for a in m.A]), R(n + '_A'), tol); chk(n + ' Sigma', np.hstack(m.Sig), R(n + '_S'), tol); chk(n + ' mean A', m.meanA() if sel is None else m.meanA()[:, sel], R(n + '_mA'), tol)
    chk(n + ' B', np.hstack(m.B), R(n + '_B'), tol); X = m.irf(8)[1]; chk(n + ' irf', X.transpose(2, 0, 1).reshape(9, -1), R(n + '_irf'), tol)
def var():
    m = C.Panel(U, lg, type='both').identify('chol', [1, 0, 3, 2]); M('v1', m); m.identify('chol'); chk('v1 fevd', 100 * m.fevd(8)[1].transpose(2, 0, 1).reshape(8, -1), R('v1_fevd'), TOL)
    M('v2', C.Panel(L, two, type='const', t1=dict(shift=[30]), factors=2, iterations=3).identify('none'))
    m = C.Panel(L3, two, 1, 'Case4').identify('chol'); M('e1', m); chk('e1 beta', np.array([b.ravel('F') for b in m.beta]).T, R('e1_beta')); s, v = m.persistence(8); chk('persist system', s[:, 0, 0].T, R('e1_pp')); chk('persist shock', v[0, 0].T, R('e1_pv'))
    m = C.Panel(U, lg, 2, 'Case4', dict(brk=[30]), pool=range(4), iterations=1).identify('none'); M('e2', m, A=False); chk('e2 beta', np.array([b.ravel('F') for b in m.beta]).T, R('e2_beta'), TOL)
    f = np.nan; m = C.Panel(L3, two, 1, 'Case4').identify('grt', SR=[[f, 0, f], [f, f, f], [f, f, f]], LR=[[f, f, 0]] * 3)
    s = np.sign((np.hstack(m.B) * R('g1_B')).sum(0)); chk('g1 B', np.hstack(m.B) * s, R('g1_B'), 1e-5); chk('g1 irf', m.irf(8)[1].transpose(2, 0, 1).reshape(9, -1), R('g1_irf'), 1e-5)
def ident():
    m = C.Panel(L3, two, type='both'); iv = np.split(R('iv'), N, 1); i1 = [z[:1] for z in iv]
    M('i1', m.identify('iv', iv=i1), A=False); m.identify('iv', iv=iv); B = R('i2_B'); M('i2', m, A=False)
    chk('i3 B', np.hstack(m.identify('iv', iv=i1, combine='indiv', s2='MR').B), R('i3_B')); m.identify('iv', iv=iv, combine='indiv', s2='JL'); chk('i4 B', np.hstack(m.B), R('i4_B'))
    F = R('i4_F'); F = F if F.shape[0] == 2 else F[[0, 3]]   # pvars divides one of the two sums of squares by T, so its F is negative
    T, f = m.T[0], m.idinfo['F'].T; chk('i4 F', (T - 3) / 3 * ((f * 3 / (T - 3) + 1) / T - 1), F, TOL)
    e = R('cvm_E'); Q = np.array([[.8, .6, 0], [-.6, .8, 0], [0, 0, 1]]); chk('copula distance', [C.cvm(e), C.cvm(e @ Q)], R('cvm_v'))
    for k in ('group', 'pool'):
        m.identify('dc', combine=k, iters=300); E, W = R(f'dc_{k}_eps'), m.idinfo['eps']; print('    dcov', k, C._mdcov(W), C._mdcov(E), R(f'dc_{k}_f')); a = np.abs(np.corrcoef(W.T, E.T)[:3, 3:]); chk('dc shocks ' + k, a.max(0), np.ones(3), 2e-3)
def spec():
    c = lambda x, D, *a, **k: C.lagsel(x, D, *a, **k); T = L[1].shape[1]
    chk('lags', c(L[1], C.D_(T, 'both'), 4), R('s1')); a = c(L[1], C.D_(T, 'const'), 3, 1, .2, 'const', True); b = R('s2'); a = a[np.lexsort((a[:, 1], a[:, 0]))]; b = b[np.lexsort((b[:, 1], b[:, 0]))]; chk('breaks', a, b, 1e-5)
    X = np.vstack(L).T; f = C.nfactors(X, 10); chk('PC', f['PC'].T, R('f1_pc')); chk('IC', f['IC'].T, R('f1_ic')); chk('IPC', f['IPC'].T, R('f1_ipc')); chk('AH', [f['ER'], f['GR']], R('f1_ahn')[1:]); chk('Onatski', f['onatski'], R('f1_ona')); chk('choice', list(f['pick'].values())[:-1], R('f1_sel').ravel()[:-1])
    f = C.nfactors(X, 10, diff=True, center=True, scale=True); chk('choice diff', list(f['pick'].values()), R('f2_sel')); chk('eigenvalues', f['ev'], R('f2_ev'))
    m = C.Panel(L3, two, type='both'); u = m.U[1]; Z = C.lagstack(L3[1], 2, m.D[1].v); chk('JB', C.jb(u), R('t_jb'), TOL); s = C.serial(u, Z, 2); chk('serial', [s[1], s[3]], R('t_ser'), TOL); chk('ARCH', C.arch(u, 1)[1], R('t_arch'), 1e-3)
    s, p = C.bootjb(m, 1, 1500); b = R('t_bjb'); chk('boot JB stat', s, b[:, :4], TOL); chk('boot JB p', p, b[:, 4:], .05); m = C.Panel(L3, two, 1, 'Case4'); s, p = C.bootjb(m, 1, 1500); b = R('t_bje'); chk('boot JB vecm', s, b[:, :4], TOL); chk('boot JB vecm p', p, b[:, 4:], .05)
def boot():
    v = ['g', 'k', 'y']; Y = un(v, 8); g = lambda n, z, k=1: (chk(n + ' sd ratio', z['draws'].std(0, ddof=1).transpose(2, 0, 1).reshape(9, -1)[1:] / R(n + '_sd')[1:], np.ones((8, 9)), .15), chk(n + ' mean', ((z['draws'].mean(0).transpose(2, 0, 1).reshape(9, -1) - R(n + '_m')) / R(n + '_sd').mean(0)), np.zeros((9, 9)), .2))
    m = C.Panel(Y, [2] * 8, type='both').identify('chol'); g('b1', m.boot(8, 1000, 3, 1)); z = m.boot(8, 1000, 3, 1, bias=True); g('b2', z); m = C.Panel(Y, [2] * 8, 1, 'Case4').identify('chol'); g('b3', m.boot(8, 1000, 5, 0))
if __name__ == '__main__':
    import traceback
    for f in (rank, unit, var, ident, spec, boot):
        if len(sys.argv) > 2 and f.__name__ not in sys.argv[2:]: continue
        try: f()
        except Exception: traceback.print_exc(limit=-3)
    sys.exit(bool(report('-v' not in sys.argv)))
