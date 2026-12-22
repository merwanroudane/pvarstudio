from util import *
from engine import core as c
def run():
    W = lambda d, v: c.wide(d, 'id', 't', v)
    k1 = lambda M: np.column_stack([M[:, :3] + [1, 1, 0], M[:, 3:]])   # 0-based -> Stata keys
    Y, ids, tt, K = W(bal, ['y1', 'y2', 'y3']); Y2, _, _, _ = W(bal, ['y1', 'y2'])
    r = c.csd(Y, ids, 3, 2); chk('csd cd', r['cd'], S('csd_r_cd')); chk('csd ic', r['ic'], S('csd_r_ic')[:, 1:]); chk('csd khat', r['khat'], S('csd_r_khat'))
    r = c.lagsel(Y2, ids, 2, 4); chk('lagsel', r['units'], S('lagsel_r_units')[:, 1:])
    r = c.fmvar(Y, ids, tt, 3, method='ols', H=1); chk('factors ic', r['ic'], S('factors_r_ic')[:, 1:]); chk('factors ev', r['evshare'], S('factors_r_evshare'))
    def fm(tag, r):
        chk(tag + ' b', r['b'], S(f'fm_{tag}_e_b')); chk(tag + ' V', r['V'], S(f'fm_{tag}_e_V')); chk(tag + ' irf', k1(r['irf']), S(f'fm_{tag}_e_irf'))
        chk(tag + ' cd', r['cd'], S(f'fm_{tag}_e_cd'), cols=[0, 1, 3, 4, 5, 7])
    for m in ('ols', 'fm', 'ufm', 'aug'):
        r = c.fmvar(Y2, ids, tt, 2, 2, method=m, H=6); fm(m, r)
        chk(m + ' roots', np.column_stack([r['roots'], r['iterations']]), S(f'fm_{m}_e_roots')[:, 1:]); chk(m + ' seu', r['se_units'], S(f'fm_{m}_e_se_units')[:, 1:])
    fm('qs', c.fmvar(Y, ids, tt, 3, 1, 2, 'aug', 2, kern='qs', H=6)); fm('bt', c.fmvar(Y2, ids, tt, 2, 1, 0, 'fm', kern='bartlett', bw=3.5, H=6))
    for p in (1, 2):
        r = c.pool(Y2, ids, 2, p, H=6, cum=[1, 0]); t = f'pool{p}_e_'
        for a, b in dict(b_fe='b_fe', b_mg='b_mg', b_iv='b_iv', V_fe='V_fe', V_mg='V_mg', V_iv='V_iv', cd='cd', hausman='hausman', hausman_df='hausman_df', swamy='swamy', delta='delta', root_mg='rootmg').items():
            chk(f'pool{p} {a}', r[a], S(t + b))
        chk(f'pool{p} irf', k1(r['irf']), S(t + 'irf')); chk(f'pool{p} roots', r['roots'], S(t + 'roots')[:, 1])
    chk('pool robust', c.pool(Y2, ids, 2, 1, True)['V_fe'], S('poolr_e_V_fe'))
    X = bal.groupby('id')['x'].mean().to_numpy()[:, None]
    def sv(tag, r, full=True):
        chk(tag + ' irf', k1(r['irf']), S(f'svar_{tag}_e_irf')); chk(tag + ' fevd', k1(r['fevd']), S(f'svar_{tag}_e_fevd')); chk(tag + ' lam', np.column_stack([r['lags'], r['lam']]), S(f'svar_{tag}_e_lambda')[:, 1:])
    for s in ('long', 'short'):
        r = c.svar(Y2, ids, tt, 2, typ=s, H=6, X=X, At=c.profiles(X))
        sv(s, r); chk(s + ' common', k1(r['irf_common']), S(f'svar_{s}_e_irf_common')); chk(s + ' idio', k1(r['irf_idio']), S(f'svar_{s}_e_irf_idio')); chk(s + ' bar', k1(r['irf_bar']), S(f'svar_{s}_e_irf_bar'))
        chk(s + ' lamsum', r['lamsum'], S(f'svar_{s}_e_lambda_summary')); chk(s + ' eb', r['commonshocks'], S(f'svar_{s}_e_commonshocks')[:, 1:]); chk(s + ' fitted', r['fitted'] + [1, 1, 1, 0, 0, 0, 0], S(f'svar_{s}_e_irf_fitted'))
    r = c.svar(Y, ids, tt, 3, p=2, H=6, cum=[1, 1, 1])
    for a in ('irf', 'fevd'): chk('svar3 ' + a, k1(r[a]), S('svar3_e_' + a))
    for m in ('none', 'panic', 'panicca'):
        r = c.causality(Y, ids, 3, m); chk('caus ' + m, r['table'] + [1, 1, 0, 0, 0, 0, 0, 0], S(f'caus_{m}_r_table')); chk('caus u ' + m, r['units'], S(f'caus_{m}_r_units')[:, 1:]); chk('caus cd ' + m, r['cd'], S(f'caus_{m}_r_cd'))
    chk('caus trend', c.causality(Y2, ids, 2, 'panic', 2, 1, p=2, mle=True)['table'] + [1, 1, 0, 0, 0, 0, 0, 0], S('caus_tr_r_table'))
    Yu, iu, tu, _ = W(unb, ['y1', 'y2'])
    r = c.pool(Yu, iu, 2, H=6)
    for a in ('b_fe', 'b_mg', 'b_iv', 'V_iv', 'cd', 'swamy'): chk('unb pool ' + a, r[a], S('upool_e_' + a))
    chk('unb pool irf', k1(r['irf']), S('upool_e_irf'))
    r = c.svar(Yu, iu, tu, 2, H=6); chk('unb svar irf', k1(r['irf']), S('usvar_e_irf')); chk('unb svar fevd', k1(r['fevd']), S('usvar_e_fevd')); chk('unb lam', np.column_stack([r['lags'], r['lam']]), S('usvar_e_lambda')[:, 1:])
    chk('unb caus', c.causality(Yu, iu, 2, 'none')['table'] + [1, 1, 0, 0, 0, 0, 0, 0], S('ucaus_r_table'))
    P2 = c.wide(bal, 'id', 't', ['z', 'z2'])[0]; P1 = c.wide(bal, 'id', 't', ['z'])[0]
    def px(tag, r, full):
        chk('proxy ' + tag + ' irf', k1(r['irf']), S(f'px_{tag}_e_irf')); chk('proxy ' + tag + ' B', r['B'], S(f'px_{tag}_e_B')); chk('proxy ' + tag + ' Bse', r['B_se'], S(f'px_{tag}_e_B_se'))
        if full:
            chk('proxy b', r['b'], S(f'pb_{tag}_e_b'))
    r = c.proxy(Y, ids, 3, reps=0, H=6); px('ch', r, 1); chk('proxy V', r['V'], S('px_ch_e_V')); chk('proxy fevd', k1(r['fevd'])[:, :4], S('px_ch_e_fevd')[:, :4]); chk('proxy cd', r['cd'], S('px_ch_e_cd')); chk('proxy roots', r['roots'], S('px_ch_e_roots')[:, 1])
    for m in ('nq', 'mr', 'jl', 'lt'):
        r = c.proxy(Y, ids, 3, P2, rot=m, reps=0, H=6); px(m, r, 0); chk('strength ' + m, r['strength'], S(f'px_{m}_e_strength'))
    px('np', c.proxy(Y2, ids, 2, P1, p=2, det=2, dof=0, pool=False, reps=0, H=6), 1)
    # bootstrap: compare standard errors and bands (Monte Carlo tolerance)
    r = c.proxy(Y2, ids, 2, P1, reps=1000, H=6); s = S('px_bs_e_irf'); chk('boot se', r['irf'][:, 6] / s[:, 6], np.ones(len(s)), .15); chk('boot band', (r['irf'][:, 4:6] - s[:, 4:6]) / s[:, [6]], np.zeros((len(s), 2)), .35)
    r = c.proxy(Y2, ids, 2, reps=1000, bias='kilian', breps=1000, H=6); s = S('px_kil_e_irf'); chk('kilian est', (r['irf'][:, 3] - s[:, 3]) / np.maximum(s[:, 6], 1e-6), np.zeros(len(s)), .15); chk('kilian se', r['irf'][s[:, 6] > 1e-6, 6] / s[s[:, 6] > 1e-6, 6], np.ones((s[:, 6] > 1e-6).sum()), .15)
if __name__ == '__main__':
    import time; t = time.time(); run(); report('-v' not in sys.argv); print('%.1fs' % (time.time() - t))
