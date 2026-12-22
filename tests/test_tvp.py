from util import *
from engine import core as c, tvp as v
import time
def z(label, py, st, scale, tol): chk(label, (np.asarray(py) - np.asarray(st).reshape(np.shape(py))) / scale, np.zeros(np.shape(py)), tol)
def cmp(tag, r, what, s1=1):
    for w in what:
        A = S(f'{tag}_e_{w}').copy(); B = np.asarray(r[w], float).copy()
        if w == 'theta': B[:, 0] += 1; k = 2; j = dict(m=0, s=1)
        if w == 'irf': B[:, :2] += 1; k = 3; j = dict(m=3, s=4)
        if w == 'forecast': B[:, 1] += 1; k = 3; j = dict(m=0, s=1); chk(tag + ' fc actual', B[:, 8], A[:, 8])
        chk(f'{tag} {w} key', B[:, :k], A[:, :k]); sd = np.maximum(A[:, k + j['s']], 1e-6)
        if w == 'irf': z(f'{tag} irf med', B[:, 3], A[:, 3], sd, .15); z(f'{tag} irf band', B[:, 4:6], A[:, 4:6], sd[:, None], .3)
        else: z(f'{tag} {w} med', B[:, k + 2], A[:, k + 2], sd, .2); z(f'{tag} {w} band', B[:, k + 3:k + 5], A[:, k + 3:k + 5], sd[:, None], .3)
def run(which=('ix', 'ix2', 'eb', 'ebo', 'tg')):
    d = bal[bal.id <= 3]; Y, ids, tt, K = c.wide(d, 'id', 't', ['y1', 'y2']); W = d.groupby('t')[['w']].mean().to_numpy()
    if 'ix' in which:
        t = time.time(); r = v.index(Y, ids, tt, 2, bprior=(.01, .001), draws=16000, burn=1500, thin=4, H=6, holdout=4, shk=1, chib=True, seed=3); print('ix %.1fs' % (time.time() - t))
        cmp('ix', r, ['theta', 'irf', 'forecast']); h = S('ix_e_hyper'); z('ix hyper', r['hyper'][:, 2], h[:, 2], np.maximum(h[:, 1], 1e-9), .15); chk('ix Omega', r['Omega'], S('ix_e_Omega'), .03)
        chk('ix turning', r['turning'][:, 3:], S('ix_e_turning')[:, 3:], .035); chk('ix accuracy', r['accuracy'][:, 2:], S('ix_e_accuracy')[:, 2:], .08)
        for a, t_ in (('ll_max', 1.5), ('ml_chib', .7), ('schwarz', 1.5)): chk('ix ' + a, r[a] / t_, S('ix_e_' + a) / t_, .02); print(a, r[a], S('ix_e_' + a)[0, 0])
    if 'ix2' in which:
        W3 = d[d.id == 1][['w']].to_numpy()
        t = time.time(); r = v.index(Y, ids, tt, 2, W=W3, sigma2=True, rho=.9, draws=16000, burn=1500, thin=4, H=6, shk=1, seed=3); print('ix2 %.1fs' % (time.time() - t))
        cmp('ix2', r, ['theta']); h = S('ix2_e_hyper'); z('ix2 hyper', r['hyper'][:, 0], h[:, 0], np.maximum(h[:, 1], 1e-9), .2); chk('ix2 Omega', r['Omega'], S('ix2_e_Omega'), .03); print('accept', r['accept'], S('ix2_e_accept')[0, 0])
    if 'eb' in which:
        t = time.time(); r = v.tvp(Y, ids, tt, 2, method='eb', draws=20000, thin=1, H=6, holdout=4, shk=1); print('eb %.1fs' % (time.time() - t))
        a = r['theta'].copy(); a[:, 0] += 1; chk('eb theta', a, S('eb_e_theta')); chk('eb lpd', r['lpd'], S('eb_e_lpd')); chk('eb Sigma', r['SigmaN'], S('eb_e_Sigma_units')); chk('eb H', r['H'], S('eb_e_H'))
        s = S('eb_e_sd_units')[:, 1:]; z('eb units', r['b_units'], S('eb_e_b_units')[:, 1:], s, .08); chk('eb units sd', r['sd_units'] / s, np.ones(s.shape), .06); s = S('eb_e_b_average'); z('eb average', r['b'], s, s[:, [1]], .12)
        cmp('eb', r, ['irf', 'forecast']); chk('eb turning', r['turning'][:, 3:], S('eb_e_turning')[:, 3:], .04)
    if 'ebo' in which:
        t = time.time(); r = v.tvp(Y, ids, tt, 2, method='eb', optimize=True, maxiter=1500, draws=100, burn=0, thin=1, H=2, shk=1); print('ebo %.1fs' % (time.time() - t), r['lpd'], S('ebo_e_lpd')[0, 0], r['converged'], r['hyper'].round(4), S('ebo_e_hyper')[0].round(4))
        chk('ebo lpd (not worse)', min(r['lpd'] - S('ebo_e_lpd')[0, 0], 0), 0, .05)
    if 'tg' in which:
        t = time.time(); r = v.tvp(Y, ids, tt, 2, draws=20000, burn=1500, thin=2, H=6, holdout=4, shk=1, seed=2); print('tg %.1fs' % (time.time() - t))
        s = S('tg_e_sd_units')[:, 1:]; z('tg units', r['b_units'], S('tg_e_b_units')[:, 1:], s, .2); chk('tg units sd', r['sd_units'] / s, np.ones(s.shape), .1); s = S('tg_e_b_average'); z('tg average', r['b'][:, :1], s[:, :1], s[:, [1]], .15)
        cmp('tg', r, ['theta', 'irf', 'forecast']); chk('tg Sigma', r['SigmaN'], S('tg_e_Sigma_units'), .04); chk('tg H', r['H'], S('tg_e_H'), .04)
if __name__ == '__main__': run(sys.argv[1:] or ('ix', 'ix2', 'eb', 'ebo', 'tg')); report()
