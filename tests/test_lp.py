"""Compares engine/lp.py with xtlp, xtreg, xtivreg, regress, xtabond (tests/ref/l1.do) and the R package lpirfs (tests/ref/l2.R)."""
from util import *
import pandas as pd
from engine import lp as L
def wide(f):
    d = pd.read_csv(os.path.join(REF, f)); n, t = d.id.to_numpy() - d.id.min(), (d.t - d.t.min()).to_numpy(); o = {}
    for v in ('y1', 'y2', 'x', 'w', 'v'): a = np.full((n.max() + 1, t.max() + 1), np.nan); a[n, t] = d[v]; o[v] = a
    o['g'] = np.repeat(((np.arange(n.max() + 1) + d.id.min()) % 7)[:, None], t.max() + 1, 1).astype(float); return o
u, B = wide('g_unb.csv'), wide('g_bal.csv')
V8 = [('unadjusted', ('id',), {}), ('robust', ('id',), {}), ('cluster', ('id',), {}), ('cluster', ('id', 'time'), {}), ('dk', ('id',), {}), ('dk', ('id',), dict(L=3, scc=True)), ('cluster', (u['g'],), dict(small=False)), ('cluster', ('time',), {})]
def ref(n, p, nt=False):
    """Coefficients and covariance of Stata in the order x, L.y, L.x, w (constant dropped) -> order of our regressors: x, L.y, L.x, w."""
    b, V = S(n + '_e_b').ravel(), S(n + '_e_V').reshape(-1, len(S(n + '_e_b').ravel())); return b[p], V[np.ix_(p, p)]
def one(**k):
    a = dict(Y=u['y1'], S=[u['x']], X=[u['w']], H=0, ylags=1, slags=1); a.update(k); return L.lp(**a)['fits'][0]
def stata():
    for m in ('fe', 'spj'):
        for f, e in (('fe', 'id'), ('tfe', 'twoway')):
            for j, (v, c, kw) in enumerate(V8, 1):
                n = f'l_{m}_{f}_{j}'; b, V = ref(n, [0, 1, 2, 3]); r = one(est=m, eff=e, vce=v, cl=c, **kw); chk(n + ' b', r['b'], b, 1e-7); chk(n + ' V', r['V'], V, 1e-6); q = S(n + '_r').ravel(); chk(n + ' N Ng df', [r['n'], r['N'], r['df']], q, 0)
    for y, h_ in (('level', 'level'), ('diff', 'diff'), ('cmltdiff', 'cdiff'), ('cmltsum', 'csum')):
        r = L.lp(u['y1'], [u['x'], u['w']], [L.lag(u['y1'], 1)], 4, how=h_, ylags=0, slags=0, est='spj')
        for h in (0, 3) + ((4,) if r['stop'] is None else ()): chk(f'transformation {y}, horizon {h}: b', r['fits'][h]['b'], S(f'l_tr_{y}_e_b{h}').ravel(), 1e-7); chk(f'transformation {y}, horizon {h}: V', r['fits'][h]['V'], S(f'l_tr_{y}_e_V{h}'), 1e-6)
def stata2():
    p = [0, 1, 2, 3]
    r = one(est='re'); b, V = ref('l_re', p); chk('random effects b', r['b'][:4], b, 1e-6); chk('random effects cluster V', r['V'][:4, :4], V, 1e-5); q = S('l_re_r').ravel(); chk('sigma_u sigma_e', [r['su'], r['se']], q[1:3], 1e-6)
    b, V = ref('l_re0', p); chk('random effects V', one(est='re', vce='unadjusted')['V'][:4, :4], V, 1e-5); b, V = ref('l_be', p); r = one(est='between', vce='unadjusted', singles=True); chk('between b', r['b'], b, 1e-6); chk('between V', r['V'], V, 1e-5)
    b, V = ref('l_pool', p); r = one(est='pooled'); chk('pooled b', r['b'], b, 1e-7); chk('pooled V', r['V'], V, 1e-6)
    Z = [u['v'], L.lag(u['v'], 1)]
    for n, v in (('l_iv0', 'unadjusted'), ('l_iv1', 'cluster')): b, V = ref(n, p[:3]); r = one(slags=0, Z=Z, vce=v); chk(n + ' b', r['b'], b, 1e-6); chk(n + ' V', r['V'], V, 1e-5)
    for n, s in (('l_ab1', 1), ('l_ab2', 2)): b = S(n + '_e_b').ravel(); V = S(n + '_e_V'); o = [1, 0, 2]; r = L.lp(u['y1'], [u['x']], [u['w']], 0, slags=0, est='gmm', trans='fd', collapse=False, steps=s)['fits'][0]; chk(n + ' b', r['b'], b[o], 1e-6); chk(n + ' V', r['V'], V[np.ix_(o, o)], 1e-5)
def tests():
    q = one(eff='twoway', vce='dk'); chk('Driscoll-Kraay, two-way, reghdfe', q['V'], S('l_dk_e_V')[:4, :4], 1e-9); Z = [u['v'], L.lag(u['v'], 1)]
    for v, f in (('cluster', 'l_ivj_r'), ('unadjusted', 'l_ivs_r')): q = one(slags=0, Z=Z, vce=v); chk('overidentification test, ivreg2 ' + v, [q['J'][0]], S(f).ravel()[:1], 1e-6); chk('first-stage F, ivreg2 ' + v, q['F'] * (1 if v == 'cluster' else (q['n'] - 4) / (q['n'] - q['N'] - 4)), S(f).ravel()[[3 if v == 'cluster' else 2]], .05)
    r = L.lp(B['y1'], [B['x']], [B['w']], 4, how='cdiff'); chk('joint covariance: diagonal', np.sqrt(np.diag(r['VH'])), r['se'][:, 0], 1e-8)
    a, b = L.lp(u['y1'], [u['x']], [u['w']], 1, inter=u['y2'], at=[0., 2.]), L.lp(u['y1'], [u['x'], u['x'] * u['y2']], [u['y2'], u['w']], 1, ylags=1, slags=0); print('    interaction', a['b'].shape, b['b'].shape)
    z = (u['w'] > 0).astype(float); z[~np.isfinite(u['w'])] = np.nan; q = L.lp(u['y1'], [u['x']], [], 0, ylags=0, slags=0, st=z, est='pooled'); m = np.isfinite(u['y1'] + u['x'] + z)
    for j, k in enumerate((0, 1)): e = m & (z == k); chk(f'state {k}: response = regression inside the state', q['b'][0, j], np.polyfit(u['x'][e], u['y1'][e], 1)[0], 1e-8)
def r_():
    f = lambda n, S_, X, **k: (lambda q, r: (chk('lpirfs ' + n + ' irf', q['b'][:, 0], r[0], 1e-6), chk('lpirfs ' + n + ' se', np.where(np.isfinite(r[1]), q['se'][:, 0], 0), np.nan_to_num(r[1]), 1e-3 if n == 'e' else 1e-5)))(L.lp(B['y1'], [S_], X, 4, ylags=0, slags=0, **(dict(how='cdiff') | k)), S('l_r_' + n))
    x, w = B['x'], B['w']; f('a', x, [L.lag(w, 1), L.lag(w, 2)], vce='unadjusted'); f('b', x - L.lag(x, 1), [w], how='level', eff='twoway', small=False); f('c', x, [w], est='re', vce='unadjusted'); f('d', x, [w], est='fd', vce='unadjusted'); f('e', x, [w], est='pooled', cl=('id', 'time'), small=False); f('f', x, [w], vce='dk', L=2, small=False); f('g', x, [w], Z=[B['v']], vce='unadjusted')
    for n, z, k in (('n1', L.state(B['y2'], 2), dict(vce='unadjusted')), ('n2', L.state(B['y2'], 3, 100), dict(small=False))):
        q, r = L.lp(B['y1'], [x], [w], 4, ylags=0, slags=0, how='cdiff', st=z, stmain=False, **k), S('l_r_' + n)
        chk('lpirfs ' + n + ' states irf', q['b'].T, r[[0, 2]], 1e-6); chk('lpirfs ' + n + ' states se', q['se'].T, r[[1, 3]], 1e-5)
if __name__ == '__main__':
    import traceback
    for f in (stata, stata2, tests, r_):
        try: f()
        except Exception: traceback.print_exc(limit=-3)
    sys.exit(bool(report('-v' not in sys.argv)))
