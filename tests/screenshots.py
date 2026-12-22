"""Takes the pictures of the README from the running app (port 8601). Usage: python tests/screenshots.py [NAME...]"""
import sys, os
from playwright.sync_api import sync_playwright
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs', 'images')
# name: page address, key of the page, tab, button of the tab, element placed at the top (None: top of the page)
SHOTS = {'home': None, 'data': None,
         'gmm': ('gmm', 'gmm', 'responses', 'Compute the responses', 'plot'), 'projections': ('projections', 'lp', None, None, 'plot'),
         'multilevel': ('multilevel', 'mlvar', None, None, 'plot'),
         'quantile': ('qvar', 'qvar', 'responses', 'Compute the responses', 'plot'), 'export': ('fmvar', 'fmvar', None, None, 'export')}
if __name__ == '__main__':
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel='msedge'); g = b.new_context(viewport=dict(width=1360, height=850), device_scale_factor=1.5).new_page()
        def idle():
            g.wait_for_timeout(600)
            for _ in range(600):
                if not g.locator('[data-testid=stStatusWidget]').count() and not g.locator('[data-testid=stProgress]').count(): break
                g.wait_for_timeout(200)
            g.wait_for_timeout(1000)
        def snap(n):
            g.mouse.move(2, 2); g.wait_for_timeout(500); g.screenshot(path=f'{OUT}/{n}.png'); print(n)
        g.goto('http://localhost:8601/'); g.locator('.pv-hero').wait_for(timeout=60000); idle()
        want = sys.argv[1:] or list(SHOTS)
        if 'home' in want: snap('home')
        g.locator('[data-testid=stSidebarNav] a[href$="/data"]').click(); g.get_by_role('button', name='Load the example').click()
        g.get_by_text('Export the results').wait_for(timeout=60000); idle()
        if 'data' in want: snap('data')
        for n in want:
            if not SHOTS[n]: continue
            url, key, tab, step, top = SHOTS[n]
            g.locator(f'[data-testid=stSidebarNav] a[href$="/{url}"]').click(); g.wait_for_url('**/' + url); q = g.locator(f'.st-key-btn_res_{key}_main button'); q.wait_for(timeout=30000); idle(); q.click()
            g.locator(f'.st-key-{key}_export').wait_for(timeout=110000); idle()
            t = g.locator('[data-testid=stMain] [role=tab]')
            print(' ', n, 'tabs:', t.all_inner_texts())
            if tab:
                t.filter(has_text=__import__('re').compile(tab, 2)).first.click(); g.wait_for_timeout(600)
                if step:
                    q = g.get_by_role('button', name=step).first
                    if q.is_visible(): q.click(); idle()
            e = {'plot': '[data-testid=stPlotlyChart]', 'export': f'.st-key-{key}_export'}[top]
            e = next((x for x in g.locator(e).all() if x.is_visible()), None)
            if e: e.evaluate("e=>e.scrollIntoView({block:'start'})"); g.locator('[data-testid=stMain]').evaluate('(e,d)=>e.scrollBy(0,d)', -130)
            if top == 'export': g.get_by_role('button', name='Figures as image files').wait_for(timeout=30000); idle(); e.evaluate("e=>e.scrollIntoView({block:'end'})")
            snap(n)
        b.close()
