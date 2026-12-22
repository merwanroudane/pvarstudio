"""Builds every export file of two pages and opens them again."""
import io, os, sys, zipfile, time
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.dirname(H)]
import test_app as T
from ui.report import Report
os.chdir(T.ROOT); out = sys.argv[1]; os.makedirs(out, exist_ok=True); got = []
Report.export = lambda self: got.append(self)
for n, s in (('fmvar', {}), ('qvar', dict(btn=['btn_res_qvar_irf_main', 'btn_res_qvar_fc_main'])), ('causality', {})):
    got.clear(); T.one(n, s); R = got[-1]; t = time.time()
    png = R.images('png'); print(n, len(png), 'figures png %.1fs' % (time.time() - t))
    for e, b in dict(xlsx=R.excel(png), docx=R.word(png), tex=R.latex(), html=R.web()).items(): open(f'{out}/{n}.{e}', 'wb').write(b); print('  ', e, len(b))
    X = pd.read_excel(f'{out}/{n}.xlsx', sheet_name=None, header=None); print('   sheets', len(X), 'expected', 1 + sum(i[0] == 'table' for i in R.items) + len(png))
    from docx import Document; D = Document(f'{out}/{n}.docx'); print('   word tables', len(D.tables), 'pictures', len(D.inline_shapes))
    for i, (a, b) in enumerate(png[:3]): open(f'{out}/{n}_{i}.png', 'wb').write(b)
    from PIL import Image; I = Image.open(io.BytesIO(png[0][1])); print('   size cm', I.size[0] / I.info['dpi'][0] * 2.54, I.info['dpi'])
    if n == 'fmvar':
        z = zipfile.ZipFile(io.BytesIO(R.zipped(['svg', 'pdf', 'tiff'], cm=8.5, dpi=600))); print('   zip', len(z.namelist()), z.namelist()[0], z.testzip())
