#!/usr/bin/env python3
"""Browser-check exact-tab launch markers and the host starting screen.

The native protocol hop is intercepted; no host game or public relay is started.
Native handoff dispatch and failure behavior are covered by test_browser_handoff.
"""
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import argparse
import re
import threading
from urllib.parse import parse_qs,urlsplit

ROOT=Path(__file__).resolve().parents[1]


def run_harness(browser_path=None):
    from playwright.sync_api import sync_playwright
    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith('/static/'):
                self.path=self.path[len('/static'):]
            super().do_GET()
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(Handler,directory=str(ROOT/'frontend')))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    source=(ROOT/'frontend/app.js').read_text()
    external='window.location.href = `whisk://${action}?${query}`;'
    assert source.count(external)==1
    source=source.replace(external,'window.__requestedWhiskURL = `whisk://${action}?${query}`;')
    try:
        with sync_playwright() as p:
            options={'headless':True}
            if browser_path:options['executable_path']=browser_path
            browser=p.chromium.launch(**options)
            try:
                context=browser.new_context()
                context.route('**/static/app.js*',lambda route:route.fulfill(body=source,content_type='application/javascript'))
                page=context.new_page()
                errors=[]
                page.on('pageerror',lambda error:errors.append(str(error)))
                base=f'http://127.0.0.1:{server.server_port}/'
                original=base+'#original-section'
                page.goto(original)
                assert page.locator('#serverSetup').is_visible()
                assert not page.locator('#modePicker').is_visible()
                page.click('#startServerBtn')
                request=urlsplit(page.evaluate('window.__requestedWhiskURL'))
                query=parse_qs(request.query)
                token=query['launch'][0]
                assert request.scheme=='whisk' and request.netloc=='setup'
                assert re.fullmatch('[a-f0-9]{32}',token)
                assert query['browser']==['chrome']
                assert page.url.endswith('#whisk-launch='+token)
                assert len(context.pages)==1
                assert page.locator('#invitationWaiting').is_visible()
                assert 'This tab will show the game choices' in page.locator('#invitationWaitingMessage').inner_text()
                assert not page.locator('#setup').is_visible()
                print('PASS: opening page offers server setup before game choices and reuses the same tab',flush=True)
                page.click('#cancelHostLaunchBtn')
                assert page.url==original
                assert page.locator('#serverSetup').is_visible()
                assert page.locator('#botEngine').count()==0
                page.click('#startServerBtn')
                request=urlsplit(page.evaluate('window.__requestedWhiskURL'))
                second=parse_qs(request.query)['launch'][0]
                assert request.netloc=='setup'
                assert second!=token
                assert len(context.pages)==1
                page.click('#cancelHostLaunchBtn')
                assert page.url==original
                assert not errors,errors
                print('PASS: cancel restores server setup and allows a fresh launch',flush=True)
            finally:
                browser.close()
    finally:
        server.shutdown();server.server_close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--browser-path')
    run_harness(parser.parse_args().browser_path)
