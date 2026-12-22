from util import *
from engine import qvar as q
import time
YV = ['y1', 'y2']; TH = (.5, .1)
def Q(d=bal, **k): return q.QVAR(d, 'id', 't', YV, **k)
def irf(tag, m, tol=1e-6, bt=1e-5, dlo=False, **k):
    r = m.irf(theta=TH, H=k.pop('H', 6), **k); chk(tag + ' irf', r['irf'].T, S(tag + '_e_irf'), tol); chk(tag + ' lo', r['lo'].T, S(tag + '_e_irf_lo'), bt)
    if dlo: chk(tag + ' dlo', r['dlo'].T, S(tag + '_e_irf_dlo'), tol); chk(tag + ' units', r['units'].reshape(len(r['units']), -1), S(tag + '_e_irf_unit'), tol)
    return r
def b1():
    chk('lagselect mg', q.lagselect(bal, 'id', 't', YV, 3), S('q_lag_r_bic')); chk('lagselect fe', q.lagselect(bal, 'id', 't', YV, 3, estimator='fe'), S('q_lagfe_r_bic'))
    for e in ('mg', 'cce', 'fe', 'twfe', 'ife'):
        m = Q(lags=2, estimator=e, exog=['w']); t = 'q_' + e
        chk(t + ' b', m.b, S(t + '_e_b')); chk(t + ' V', m.V, S(t + '_e_V'), 1e-5)
        if m.alpha is not None: chk(t + ' alpha', m.alpha, S(t + '_e_alpha'), 1e-5)
        for i in ('coexceed', 'ols'): irf(f'{t}_{i}', m, dlo=True, ident=i)
        chk(t + ' cd', m.test_cd(), S(t + '_cd_r_table')); chk(t + ' cd scores', m.test_cd(True), S(t + '_cds_r_table'), 1e-5)
        s = S(t + '_eq_r_table'); a = m.test_equality(); full = a[:, 1] == a[:, 3]; chk(t + ' eq', a[full, :3], s[full], 1e-4); chk(t + ' eq rank', a[:, 1], s[:, 1]); s = S(t + '_gr_r_table'); a = m.test_granger(); chk(t + ' granger', a[:, 3:6], s, 1e-4)
        if e in ('mg', 'cce'): chk(t + ' hom', m.test_homogeneity(), S(t + '_hom_r_table'), 1e-4)
        F = m.fevd(TH, 6); chk(t + ' fevd', F[0].reshape(-1, 2), S(t + '_e_fevd')); chk(t + ' fevd units', F.reshape(len(F), -1), S(t + '_e_fevd_unit'))
def b2():
    m = Q(form='recursive'); chk('r_mg b', m.b, S('r_mg_e_b')); chk('r_mg V', m.V, S('r_mg_e_V'))
    for i in ('cm', 'cmlr', 'recursive'): irf('r_mg_' + i, m, impulse=1, ident=i, shocksize='unit')
    irf('r_lp', m, H=5, lp=True, shocksize=2); r = m.irf(0, TH, 5, density='kernel'); chk('kernel density', r['irf'].T, S('r_kd_e_irf'))
    h = m.heterog(r, bal.groupby('id')[['x']].mean().to_numpy()); chk('heterog b', h['b'], S('r_het_r_b')); chk('heterog V', h['V'], S('r_het_r_V')); chk('heterog r2', h['r2'], S('r_het_r_r2'))
    f = m.forecast(4, 6, scenario=[[.9, .1]] * 3, density=True, reps=40000); chk('fc', f['fc'].T, S('r_fc_e_fc')); chk('fc lo', f['lo'].T, S('r_fc_e_fc_lo'), 1e-5); chk('fc units', f['units'].reshape(8, -1), S('r_fc_e_fc_unit'))
    P = S('r_fc_e_fc_pct')[1:]; mine = f['pct'].transpose(1, 0, 2).reshape(7, -1)[1:]; sd = (P[:, [4, 11]] - P[:, [2, 9]]).mean(0) / 1.349; chk('fc density (sd)', (mine - P) / np.repeat(sd, 7), 0 * P, .25)
    m = Q(lags=2, estimator='fe', biascorr='spj'); chk('spj b', m.b, S('r_spj_e_b')); chk('spj V', m.V, S('r_spj_e_V'), 1e-5); irf('r_spj', m)
    f = m.forecast(4, 6, theta=(.1, .9), origin=50); chk('spj fc', f['fc'].T, S('r_spjfc_e_fc')); chk('spj fc lo', f['lo'].T, S('r_spjfc_e_fc_lo'), 1e-5); chk('spj fc units', f['units'].reshape(8, -1), S('r_spjfc_e_fc_unit'))
    m = Q(quantiles=(.1, .5), estimator='ife', factors=1, biascorr='spj'); chk('ife spj b', m.b, S('r_ifespj_e_b')); chk('ife spj V', m.V, S('r_ifespj_e_V'), 1e-5)
    m = Q(estimator='fe', vce='cs'); chk('cs b', m.b, S('r_cs_e_b')); chk('cs V', m.V, S('r_cs_e_V')); irf('r_cs_cm', m, ident='cm')
    m = Q(bal[bal.id == 1], form='recursive'); chk('one b', m.b, S('r_one_e_b')); chk('one V', m.V, S('r_one_e_V'), 1e-5)
    for i in q.IDENT: irf('r_one_' + i, m, ident=i)
    m = Q(unb, estimator='twfe'); chk('unb twfe b', m.b, S('r_utw_e_b')); chk('unb twfe V', m.V, S('r_utw_e_V'), 1e-5)
    m = Q(unb, estimator='cce'); chk('unb cce b', m.b, S('r_ucce_e_b')); chk('unb cce V', m.V, S('r_ucce_e_V')); chk('unb cce cd', m.test_cd(), S('r_ucce_r_table'))
def b3():
    m = Q(method='sqvar', knots=1, sqgrid=15); chk('sqvar b', m.b, S('sq_e_b'), 1e-5); chk('sqvar V', m.V, S('sq_e_V'), 1e-5)
    o = bal[bal.id == 1]; m = Q(o, method='sqvar', knots=1, sqgrid=15); chk('sqvar one b', m.b, S('sq1_e_b'), 1e-5); chk('sqvar one V', m.V, S('sq1_e_V'), 1e-4); irf('sq1', m, 1e-5, 1e-4)
    for t, k in dict(by=dict(form='recursive'), byl=dict(loose=True, ownlag=1)).items():
        m = Q(o, quantiles=(.1, .5), method='bayes', draws=22000, burn=2000, **k); s = np.sqrt(np.diag(S(t + '_e_V'))); chk(t + ' b (sd)', (m.b - S(t + '_e_b')[0]) / s, 0 * s, .12); chk(t + ' sd', np.sqrt(np.diag(m.V)) / s, 0 * s + 1, .08)
        if t == 'by':
            r = m.irf(theta=TH, H=6); w = (S('by_e_irf_hi') - S('by_e_irf_lo')) / 4
            for a in ('irf', 'lo', 'hi'): chk('by ' + a + ' (sd)', ((r[a].T - S('by_e_irf' + ('' if a == 'irf' else '_' + a))) / np.maximum(w, 1e-6))[1:], 0 * w[1:], .15)
def b4():
    m = Q(quantiles=(.1, .5), estimator='mdg', reps=20000); chk('mdg b', m.b, S('mdg_e_b')); s = np.sqrt(np.diag(S('mdg_e_V'))); chk('mdg se', np.sqrt(np.diag(m.V)) / s, 0 * s + 1, .05)
    r = m.irf(theta=TH, H=6, reps=20000); chk('mdg irf', r['irf'].T, S('mdg_e_irf')); w = (S('mdg_e_irf_hi') - S('mdg_e_irf_lo')) / 4; chk('mdg lo (se)', (r['lo'].T - S('mdg_e_irf_lo')) / np.maximum(w, 1e-6), 0 * w, .3)
    m = Q(quantiles=(.1, .5), estimator='fe', vce='boot', reps=2000); chk('gpx b', m.b, S('gpx_e_b')); s = np.sqrt(np.diag(S('gpx_e_V'))); chk('gpx se', np.sqrt(np.diag(m.V)) / s, 0 * s + 1, .15)
    Bs = np.array([Q(quantiles=(.1, .5), estimator='twfe', biascorr='spj', seed=i).b for i in range(12)]); chk('twfe spj (z)', (S('twspj_e_b')[0] - Bs.mean(0)) / Bs.std(0, ddof=1), 0 * Bs[0], 3.6)
def n1():
    # same sign rule for the zero residuals in both programs (temporary copy of the Stata package)
    q.TIE = 1e-8   # the rule of the app
    for e in ('mg', 'cce'):
        m = Q(lags=2, estimator=e, exog=['w']); t = 'n_' + e; r = m.irf(theta=TH, H=6)
        for a in ('irf', 'lo', 'dlo'): chk(f'{t} {a}', r[a].T, S(t + '_e_irf' + ('' if a == 'irf' else '_' + a)))
        chk(t + ' units', r['units'].reshape(8, -1), S(t + '_e_irf_unit')); chk(t + ' cd scores', m.test_cd(True), S(t + '_cds_r_table')); chk(t + ' hom', m.test_homogeneity(), S(t + '_hom_r_table'), 1e-5)
        chk(t + ' fevd units', m.fevd(TH, 6).reshape(8, -1), S(t + '_e_fevd_unit'))
    m = Q(lags=2, estimator='ife', factors=0, exog=['w']); chk('n_ife cd scores', m.test_cd(True), S('n_ife_cds_r_table'))
    m = Q(lags=2, estimator='fe', biascorr='spj'); chk('n_spj V', m.V, S('n_spj_e_V'), 1e-5); f = m.forecast(4, 6, theta=(.1, .9), origin=50); chk('n_spj fc lo', f['lo'].T, S('n_spjfc_e_fc_lo'), 1e-5)
    m = Q(bal[bal.id == 1], form='recursive'); chk('n_one V', m.V, S('n_one_e_V'), 1e-5)
    for i in ('cm', 'cmlr'): irf('n_one_' + i, m, ident=i)
    m = Q(unb, estimator='twfe'); chk('n_utw V', m.V, S('n_utw_e_V'), 1e-5)
    m = Q(lags=2, estimator='twfe', exog=['w']); chk('n_tw b', m.b, S('n_tw_e_b')); chk('n_tw V', m.V, S('n_tw_e_V'), 1e-5); chk('n_tw cd scores', m.test_cd(True), S('n_tw_cds_r_table'), 1e-5)
    s = S('n_tw_eq_r_table'); a = m.test_equality(); full = a[:, 1] == a[:, 3]; chk('n_tw eq', a[full, :3], s[full], 1e-4); a = m.test_granger(); chk('n_tw granger', a[:, 3:6], S('n_tw_gr_r_table'), 1e-4)
    m = Q(form='recursive'); f = m.forecast(4, 6, scenario=[[.9, .1]] * 3, density=True, reps=200000, bands=False); P = S('n_fc_e_fc_pct')[1:]
    mine = f['pct'].transpose(1, 0, 2).reshape(7, -1)[1:]; sd = (P[:, [4, 11]] - P[:, [2, 9]]).mean(0) / 1.349; chk('n_fc density (sd)', (mine - P) / np.repeat(sd, 7), 0 * P, .08)
    q.TIE = 0.
if __name__ == '__main__':
    t = time.time()
    q.TIE = 0.   # b1 to b4 repeat the rule of xtpqvar; n1 uses the rule of the app
    for f in sys.argv[1:] or ('b1', 'b2', 'b3', 'b4', 'n1'): globals()[f]()
    report(); print('%.1fs' % (time.time() - t))
