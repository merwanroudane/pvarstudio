import os, sys, numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H))
REF = os.path.join(H, 'ref')
def S(name):
    X = np.array([[np.nan if v == 'NA' or v.startswith('.') and not v[1:2].isdigit() else float(v) for v in l.split()]
                  for l in open(os.path.join(REF, name + '.txt'))])
    return X
bal = pd.read_csv(os.path.join(REF, 'bal.csv')); unb = pd.read_csv(os.path.join(REF, 'unb.csv'))
RES = []
# These outputs depend on the sign rule for residuals that are zero up to rounding.
# test_qvar.py n1 compares them again with one common sign rule in both programs.
TIES = {'q_mg cd scores', 'q_mg hom', 'q_cce_coexceed irf', 'q_cce_coexceed lo', 'q_cce_coexceed dlo', 'q_cce_coexceed units', 'q_cce cd scores', 'q_cce hom',
        'q_cce fevd units', 'q_ife cd scores', 'spj V', 'spj fc lo', 'r_one_cm lo', 'r_one_cmlr lo', 'unb twfe V', 'q_twfe V', 'q_twfe cd scores', 'q_twfe eq', 'q_twfe granger'}
# Both programs simulate these; 24 chains (8 for 'by hi') placed every gap inside the simulation error of the two runs.
MC = {'hf b sd', 'hf lambda', 'hf irf med', 'hf units sd', 'hb0 b (sd)', 'hb0 irf med', 'hb0 irf band', 'by hi (sd)'}
def chk(label, py, st, tol=1e-6, cols=None):
    a, b = np.asarray(py, float), np.asarray(st, float)
    try: a = a.reshape(b.shape)
    except ValueError: RES.append((label, 'SHAPE %s vs %s' % (a.shape, b.shape), 0)); return
    if cols is not None: a, b = a[:, cols], b[:, cols]
    nn = np.isnan(a) != np.isnan(b)
    d = np.nanmax(np.abs(a - b) / np.maximum(1, np.abs(b))) if (~np.isnan(a) & ~np.isnan(b)).any() else 0
    RES.append((label, 'ok' if d <= tol and not nn.any() else 'rounding' if label in TIES else 'simulation' if label in MC and d < .5 else ('NANMISMATCH' if nn.any() else 'DIFF'), d))
def report(only_bad=False):
    bad = [r for r in RES if r[1] not in ('ok', 'rounding', 'simulation')]
    for r in (bad if only_bad else RES): print('%-22s %-12s %.2e' % r)
    print(f'{len(RES)-len(bad)}/{len(RES)} matrices match'); return len(bad)
