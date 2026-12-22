"""Drives the running app (port 8601) in a headless browser. Usage: python tests/test_browser.py OUTDIR FILE PAGE..."""
import sys, os, re, time
from playwright.sync_api import sync_playwright
out, src, pages = sys.argv[1], sys.argv[2], sys.argv[3:]; os.makedirs(out, exist_ok=True)
KEY = {b: a for a, b in re.findall(r'"(\w+)": A\(\w+\.page_\w+, "[^"]+", "[^"]+", "(\w+)"', open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'app.py'), encoding='utf8').read())}
STEPS = ['Compute the responses', 'Compute the decomposition', 'Forecast', 'Run the diagnostic tests', 'Explain the differences']
with sync_playwright() as pw:
    b = pw.chromium.launch(channel='msedge'); g = b.new_context(viewport=dict(width=1440, height=1500), accept_downloads=True).new_page(); err = []
    g.on('pageerror', lambda e: err.append(str(e)[:200]))
    def idle():
        g.wait_for_timeout(500)
        for _ in range(900):
            if not g.locator('[data-testid=stStatusWidget]').count() and not g.locator('[data-testid=stProgress]').count(): break
            g.wait_for_timeout(200)
        g.wait_for_timeout(700)
    def bad(w):
        for s in ('stException', 'stAlertContentError'):
            for e in g.locator(f'[data-testid={s}]').all(): print('  PROBLEM', w, e.inner_text()[:300])
        n = g.locator('[data-testid=stMain]').evaluate("m=>[...m.querySelectorAll('button p,a p,label p')].filter(e=>e.offsetParent&&e.scrollWidth>e.clientWidth+2).map(e=>e.innerText)")
        if n: print('  cut text', w, sorted(set(n))[:8])
    g.goto('http://localhost:8601/data'); g.get_by_text('No data at hand?').wait_for(timeout=60000)
    if src == 'example': g.get_by_role('button', name='Load the example').click()
    else: g.locator('input[type=file]').set_input_files(src)
    g.get_by_text('Export the results').wait_for(timeout=60000); idle(); bad('data')
    print(src[-22:], g.locator('.pv-cards').first.inner_text().replace('\n', ' '))
    for p in pages:
        t0 = time.time()
        if p in ('home', 'about', 'data'):
            if p != 'data': g.locator(f'[data-testid=stSidebarNav] a[href$="/{p if p != "home" else ""}"]').first.click(); idle()
        else:
            g.locator(f'[data-testid=stSidebarNav] a[href$="/{p}"]').click(); g.wait_for_url('**/' + p); K = KEY[p]; q = g.locator(f'.st-key-btn_res_{K}_main button'); q.wait_for(timeout=30000); idle()
            q.click()
            try: g.locator(f'.st-key-{K}_export').wait_for(timeout=90000)
            except Exception: print('  NO RESULT', p); bad(p)
            idle()
        bad(p); tabs = g.locator('[data-testid=stMain] [role=tab]'); n = tabs.count()
        for i in range(max(n, 1)):
            if n:
                tabs.nth(i).click(); g.wait_for_timeout(500)
                for s in STEPS if p == 'qvar' else []:
                    q = g.get_by_role('button', name=s)
                    if q.count() and q.first.is_visible(): q.first.click(); idle(); break
                if tabs.nth(i).get_attribute('aria-selected') != 'true': print('  TAB LOST', p, i)
            m = g.locator('[data-testid=stMain]'); h = m.evaluate('e=>e.scrollHeight'); g.set_viewport_size(dict(width=1440, height=min(max(h, 900), 4200))); g.wait_for_timeout(500); bad(f'{p}{i}')
            g.screenshot(path=f'{out}/{p}_{i}.png'); g.set_viewport_size(dict(width=1440, height=1500))
        if n and p in ('fmvar', 'qvar'):
            idle(); g.wait_for_timeout(1500)
            for w in ('Excel', 'LaTeX', 'Web page', 'Word', 'Figures as image files', 'Excel: tables and figures'):
                try:
                    q = g.get_by_role('button', name=re.compile('(^| )' + w + '$')).last; t1 = time.time()
                    if w in ('Excel', 'LaTeX', 'Web page'):
                        with g.expect_download(timeout=30000) as d: q.click()
                    else:
                        ext = {'Word': 'docx', 'Figures as image files': 'zip'}.get(w, 'xlsx'); q.click(); v = g.get_by_role('button', name=re.compile('Save .*' + ext)); v.wait_for(timeout=60000); idle()
                        with g.expect_download(timeout=30000) as d: v.click()
                    d.value.save_as(f'{out}/{p}_{d.value.suggested_filename}'); print('  file', w, d.value.suggested_filename, os.path.getsize(f'{out}/{p}_{d.value.suggested_filename}'), f'{time.time()-t1:.0f}s')
                except Exception as e: print('  DOWNLOAD', w, str(e)[:120]); bad(w)
        print(f'{p}: {n} tabs, {time.time()-t0:.0f}s')
    print('page errors', err[:3]); b.close()
