"""Runs every page with several sets of options on the simulated example, without a browser."""
import sys, os, time, traceback
from streamlit.testing.v1 import AppTest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V3, V2 = ['growth', 'inflation', 'rate'], ['growth', 'inflation']
QC = dict(btn=['btn_res_qvar_irf_main', 'btn_res_qvar_fevd_main', 'btn_res_qvar_fc_main', 'btn_res_qvar_t_main'])
GI = dict(btn=['btn_res_gmm_irf_main'])
MC = dict(draws=200, burn=100, thin=1)
HC = dict(draws=100, burn=100, H=4)
CASES = {
 'csd': [{}, dict(vars=V2, det=2, lags=2)], 'lagsel': [{}, dict(det=0)], 'factors': [{}, dict(factors='Fixed number', factorsk=2)],
 'fmvar': [{}, dict(vars=V3, lags=3, method='aug', factors='Fixed number', factorsk=2, cb='q', sp=True), dict(method='ols', lags=1, det=2), dict(vars=V3, lags=2, method='ufm', kern='qs')],
 'pool': [{}, dict(vars=V3, lags=2, robust=True, cum=['growth'], sp=True)],
 'svar': [{}, dict(vars=V3, ident='short', cov=['openness'], kind='irf_common', split=False, names='Demand, Supply, Policy'), dict(sp=True, cum=V2, lags=1)],
 'proxy': [dict(reps=30), dict(vars=V3, how='proxy', proxies=['growth_news'], reps=20, bias='kilian', breps=50), dict(vars=V3, how='proxy', proxies=['growth_news', 'oil'], reps=0, rot='mr', det=2), dict(reps=20, hall=True, mle=True, sp=True)],
 'causality': [{}, dict(vars=V3, method='panicca'), dict(method='none', lags=2, det=2), dict(factors='Fixed number', factorsk=1)],
 'hpvar': [HC, dict(HC, kind='group', lags=2, G=3, exog=['openness'], level=95), dict(HC, kind='gprior', gvar='openness', U=6, chains=1), dict(HC, kind='jaro', scale=False, stat=['growth']), dict(HC, oos=True, train=90, every=5, ohor=3, chains=1), dict(HC, bnd=True, cnd=True, fex='mean', exog=['oil'])],
 'hbayes': [MC, dict(MC, vars=V3, nf=0, ident='long', hd=False, sp=True), dict(MC, fmode='own', nfs='1 0', ident='mixed', det=2, lags=2, cum=['growth'])],
 's4': [dict(MC, U=4), dict(MC, U=4, di='off', si='on', shk=0, sampler='paper', lags=2)],
 'index': [dict(MC, U=4, fc=4), dict(MC, U=4, vars=V2, pre=['oil', 'rate'], ho=3, sigma2=True, groups='openness', load='all', comp=['common', 'unit']), dict(MC, U=3, tvp=False, chib=True, fc=3, cond=True, shk=0)],
 'tvp': [dict(MC, U=4), dict(method='eb', U=4, ho=3, draws=200, thin=1, lags=2), dict(method='eb', U=3, opt=True, draws=200, thin=1), dict(MC, U=4, fc=0, archon=True, det=0)],
 'gmmsel': [dict(pmax=2, imax=3), dict(conv='pvar', pmax=2, imax=3), dict(est='sys', pmax=2, imax=2, exog=['oil'])],
 'gmm': [dict(GI), dict(GI, conv='pvar', td=True, vars=V3, gmm_irf_bands='boot', gmm_irf_reps=50), dict(GI, conv='panelvar', trans='fd', pred=['rate'], steps='iter', gmm_irf_bands='delta', gmm_irf_cum=True), dict(GI, est='sys', exog=['oil'], gmm_irf_kind='dm', gmm_irf_reps=50),
         dict(GI, est='fe', lags=2, fvce='cluster', gmm_irf_kind='girf', gmm_irf_reps=50), dict(GI, est='hk', fvce='boot', vreps=30, gmm_irf_bands='none'), dict(GI, vce='jack', steps='two', pca=True, gmm_irf_kind='irf', gmm_irf_reps=50)],
 'mlvar': [{}, dict(lags=2, temporal='orthogonal', contemp='unique', cmp=True, ident='girf'), dict(temporal='fixed', contemp='fixed', scale=False), dict(ar=True, sw=True, contemp='orthogonal')],
 'ripvar': [{}, dict(vars=['growth', 'inflation', 'rate'], init='free', tmean=True, ident='unit'), dict(between=False)],
 'lp': [{}, dict(est='spj', shocks=['inflation', 'rate'], how='cdiff', eff='twoway', vce='dk', ctl=['oil'], clags=2, onesd=True), dict(est='iv', iv=['growth_news'], shocks=['rate'], how='csum', sh2=True, c2='time'), dict(est='gmm', H=4), dict(est='re', nl='sign', hs=1), dict(nl='state', zv='rate', hpl=1600.), dict(nl='inter', zv='rate', at='10 50 90', est='pooled', eff='time'), dict(est='fd', fc=['oil'], common=True, vce='robust'), dict(est='between', vce='unadjusted', H=2, slags=0), dict(nl='state', zv='oil', shocks=['rate', 'inflation'], est='spj', sctl=False, H=12)],
 'pspec': [{}, dict(nb=1, dum=True, U=4, lags=2), dict(U=4, diff=False, center=False, scale=False, kmax=3)],
 'rank': [{}, dict(method='JO', nf=1, lagk='SIC'), dict(method='BR', iter=1, type='Case2', shift=[50], lagk='AIC'), dict(method='JO', type='Case4', brk=[45]), dict(method='CAIN', brk=[40])],
 'pvec': [{}, dict(model='vec', rank=1, ident='grt', sr=['0,1'], lr=['0,2', '1,2', '2,2'], band='boot', reps=30, pool='all', type='Case4'), dict(vars=V3, ident='iv', iv=['growth_news'], band='boot', reps=20, bias=True, bi=0),
          dict(ident='dc', icc='group', ick=2, unit=False, band='units', nf=0), dict(ident='cvm', ici=20, U=4, lags=1), dict(ident='none', nf=2, sp=True, cum=True), dict(ident='bq', lagk='AIC', w='openness', mean='par', shift=[40], season=4), dict(ident='iv', iv=['growth_news'], ivc='indiv', s2='MR'),
          dict(model='vec', rank=2, ident='chol', brk=[45], type='Case4', unit=True)],
 'qlag': [{}, dict(vars=V3, est='fe', pmax=2, exog=['oil'])],
 'qvar': [dict(QC, qvar_irf_imp=V2, qvar_irf_cmp='0.1 0.5 0.9', qvar_fc_sc=True, het=True), dict(QC, vars=V3, lags=2, exog=['oil'], form='recursive', qvar_irf_ident='recursive', q='0.05 0.25 0.5 0.75 0.95'), dict(QC, est='fe', vce='cs', qvar_irf_ident='ols'),
          dict(QC, est='fe', vce='boot', breps=20, q='0.1 0.5'), dict(QC, est='fe', spj='spj', lags=2), dict(QC, est='twfe', q='0.1 0.5'), dict(QC, est='ife', fac=1, q='0.1 0.5'), dict(QC, est='cce', het=True), dict(QC, est='mdg', reps=60),
          dict(QC, U=3, method='bayes', draws=400, burn=200, q='0.1 0.5', het=True), dict(QC, U=3, method='sqvar', knots=1, sqgrid=9, qvar_irf_lp=True), dict(QC, U=1, form='recursive', qvar_irf_ident='cm')],
}
def page(name, ses):
    import streamlit as st, sys, os
    from ui import data as D
    from views import coint, gmm, hpvar, lp, mlvar, psvar, qvar, start
    st.session_state.setdefault('ver', 0); st.session_state['pages'] = {}
    if 'panel' not in st.session_state:
        p = D.Panel(D.read('d.csv', open('sample_data/demo_panel.csv', 'rb').read()), 'country', 'quarter')
        U = ses.get('U', 0); p.restrict(list(range(1, U + 1)) if U else list(range(1, 13)), 0, 59 if U else 99)
        st.session_state['panel'] = p; st.session_state['file'] = 'x'
        for k, v in ses.items():
            if k not in ('U', 'btn', 'het'): st.session_state[(k if k.startswith('qvar_') else name + '_' + k) + '_0'] = v
    getattr(next(m for m in (gmm, coint, hpvar, lp, mlvar, qvar, psvar) if hasattr(m, 'page_' + name)), 'page_' + name)()
def one(name, ses):
    t = time.time(); at = AppTest.from_function(page, kwargs=dict(name=name, ses=ses), default_timeout=300).run()
    msgs = []
    def look(w):
        msgs.extend(f'{w}: EXC {e.value[:300]} {" | ".join(e.stack_trace[-3:])[:600]}' for e in at.exception); msgs.extend(f'{w}: ERR {e.value[:300]}' for e in at.error)
    look('open')
    for b in [f'btn_res_{name}_main'] + [b for b in ses.get('btn', []) if not ('_fc_' in b and ses.get('est') in ('cce', 'twfe', 'ife'))] + (['btn_res_qvar_het_main'] if ses.get('het') else []):
        try: at.button(key=b).click().run()
        except KeyError: msgs.append('no button ' + b); continue
        look(b)
        if any(w.value.startswith('The options or the data have changed') for w in at.warning): msgs.append(b + ': stale warning right after the run')
    print(f"{'FAIL' if msgs else 'ok  '} {name:10s} {time.time()-t:5.1f}s tables {len(at.get('html')):2d} figs {len(at.get('plotly_chart')):2d} {({k: v for k, v in ses.items() if k != 'btn'})}")
    for m in msgs: print('     ', m)
    return len(msgs)
if __name__ == '__main__':
    os.chdir(ROOT); sys.path.insert(0, ROOT); bad = 0
    for a in sys.argv[1:] or CASES:
        n, _, i = a.partition(':')
        for s in (CASES[n] if not i else [CASES[n][int(j)] for j in i.split(',')]):
            try: bad += one(n, s)
            except Exception: bad += 1; print('FAIL', n, s); traceback.print_exc(limit=-3)
    print('problems:', bad)
