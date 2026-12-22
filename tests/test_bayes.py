from util import *
from engine import core as c, bayes as b
def z(label, py, st, scale, tol, cols=None):
    chk(label, (np.asarray(py) - np.asarray(st).reshape(np.shape(py))) / scale, np.zeros(np.shape(py)), tol)
def run():
    import time
    D29 = bal[bal.t > 30]
    Y, ids, tt, K = c.wide(bal, 'id', 't', ['y1', 'y2'])
    for tag, kw in dict(hf=dict(hd=True), hg=dict(factors=[1, 0], ident='mixed', det=2), hb0=dict(factors=0, ident='long')).items():
        if tag == 'hb0': Y, ids, tt, K = c.wide(D29, 'id', 't', ['y1', 'y2'])
        t = time.time(); r = b.hbayes(Y, ids, tt, 2, draws=20000, burn=3000, thin=4, H=6, seed=5, sigprior='diffuse' if tag == 'hb0' else 'weak', **kw); print(tag, '%.1fs' % (time.time() - t))
        s = np.sqrt(np.diag(S(tag + '_e_V'))); z(tag + ' b (sd)', r['b'][:, 0], S(tag + '_e_b'), s, .1); chk(tag + ' b sd', np.sqrt(np.diag(r['V'])) / s, np.ones(4), .08)
        L = S(tag + '_e_lambda')[0]; z(tag + ' lambda', r['lam'], L, L[1], .15)
        I = S(tag + '_e_irf'); w = np.maximum(I[:, 7], 1e-3); z(tag + ' irf med', r['irf'][:, 3], I[:, 3], w, .15); z(tag + ' irf band', r['irf'][:, 4:6], I[:, 4:6], w[:, None], .25)
        if tag == 'hf':
            sd = S('hf_e_sd_units')[:, 1:]; z('hf units', r['b_units'], S('hf_e_b_units')[:, 1:], sd, .12); chk('hf units sd', r['sd_units'] / sd, np.ones(sd.shape), .1)
            f, g = r['factors'], S('hf_e_factors')[:, 1:]; chk('hf factors corr', [np.corrcoef(f[:, j], g[:, j])[0, 1] for j in (0, 1)], [1, 1], .01)
            chk('hf loadings', r['loadings'], S('hf_e_loadings')[:, 1:], .05); chk('hf hdshare', r['hdshare'], S('hf_e_hdshare'), .03)
            chk('hf cd', r['cd'][:, :8], S('hf_e_cd')[:, :8], .2, cols=[0, 2, 3]); chk('hf roots', r['roots'], S('hf_e_roots')[:, 1], .03)
    d = bal[bal.id <= 3]; Y, ids, tt, K = c.wide(d, 'id', 't', ['y1', 'y2'])
    for tag, kw in dict(s4={}, s4p=dict(sampler='paper', shk=2)).items():
        t = time.time(); r = b.s4(Y, ids, 2, draws=20000, burn=3000, thin=4, H=6, seed=5, **kw); print(tag, '%.1fs' % (time.time() - t))
        for p in ('p_di', 'p_csh', 'p_si'): chk(tag + ' ' + p, r[p], S(f'{tag}_e_{p}'), .05)
        chk(tag + ' A', r['A'], S(tag + '_e_A'), .02); chk(tag + ' Sigma', r['Sigma'], S(tag + '_e_Sigma'), .05); chk(tag + ' DIC', r['dic'], S(tag + '_e_dic'), .003)
        I = S(tag + '_e_irf'); w = np.maximum(I[:, 7], 1e-3)
        z(tag + ' irf med', r['irf'][:, 3], I[:, 3], w, .15); z(tag + ' irf band', r['irf'][:, 4:6], I[:, 4:6], w[:, None], .3)
        if tag == 's4': chk('s4 A sd', r['A_sd'], S('s4_e_A_sd'), .01); chk('s4 pD', r['pd'], S('s4_e_pd'), .05)
if __name__ == '__main__': run(); report('-v' not in sys.argv)
