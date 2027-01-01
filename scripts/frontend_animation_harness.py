#!/usr/bin/env python3
"""Browser-check that queued marks stay hidden until their hands arrive."""
import argparse
from pathlib import Path
import subprocess
import sys
from frontend_bot_harness import wait_http_ready

ROOT=Path(__file__).resolve().parents[1]


def run_harness(url,browser_path):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,executable_path=browser_path)
        try:
            context=browser.new_context()
            context.route_web_socket('**/ws',lambda socket:None)
            page=context.new_page()
            page.add_init_script("""(() => {
              const animate = Element.prototype.animate;
              Element.prototype.animate = function(frames, options) {
                const animation = animate.call(this, frames, options);
                if (this.classList.contains('move-hand') && options.easing === 'ease-out') animation.pause();
                return animation;
              };
            })();""")
            errors=[]
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto(url)
            page.wait_for_function('ws && ws.readyState === WebSocket.OPEN')
            page.evaluate("handleMessage({type:'joined',mark:'O'})")
            def state(pieces,turn,mode='demo'):
                page.evaluate('m => handleMessage(m)',dict(type='state',mode=mode,turn=turn,
                    pieces=pieces,players={'O':'Blue','X':'Red'},scores={'O':0,'X':0},
                    pending={'O':False,'X':False},game_over=False,highlight=[],refresh=True))
            first=dict(row=3,col=3,mark='O',age_rank=0)
            second=dict(row=4,col=4,mark='X',age_rank=0)
            state([first,second],3)
            assert page.locator('#board .cell-mark').count()==2
            assert page.locator('.move-hand-layer').count()==0
            print('PASS: rejoining shows existing marks immediately, without replaying old moves',flush=True)
            page.evaluate("window.__handStarts=[]; new MutationObserver(records=>{for(const r of records) for(const n of r.addedNodes) if(n.classList?.contains('move-hand-layer')) __handStarts.push(performance.now());}).observe(document.body,{childList:true})")
            state([],0)
            state([first],1)
            page.wait_for_selector('.move-hand-O')
            page.evaluate("window.__travel = document.querySelector('.move-hand-O').getAnimations()[0]; __travel.pause(); __travel.currentTime=100")
            assert page.locator('.cell[data-row="3"][data-col="3"] .cell-mark').count()==0
            # A repeat snapshot must not reveal a travelling piece.
            state([first],1)
            state([first,second],2)
            assert page.locator('#board .cell-mark').count()==0
            assert page.locator('.cell[data-row="3"][data-col="3"]').is_disabled()
            page.evaluate('__travel.currentTime=449')
            assert page.locator('#board .cell-mark').count()==0
            page.evaluate('__travel.finish()')
            page.wait_for_selector('.cell[data-row="3"][data-col="3"] .cell-mark')

            assert page.locator('.cell[data-row="4"][data-col="4"] .cell-mark').count()==0
            page.wait_for_selector('.move-hand-X')
            assert page.evaluate('__handStarts[1]-__handStarts[0]')>=1995
            page.evaluate("window.__travel = document.querySelector('.move-hand-X').getAnimations()[0]; __travel.pause(); __travel.currentTime=100")
            assert page.locator('.cell[data-row="4"][data-col="4"] .cell-mark').count()==0
            page.evaluate('__travel.finish()')
            page.wait_for_selector('.cell[data-row="4"][data-col="4"] .cell-mark')
            print('PASS: O and queued X remain hidden until hand arrival, and queued Demo hands start at least two seconds apart',flush=True)
            third=dict(row=2,col=2,mark='O',age_rank=0)
            state([first,second,third],3)
            page.wait_for_selector('.move-hand-O')
            page.evaluate("handleMessage({type:'game_options',host:true})")
            assert page.locator('#setup').is_visible()
            assert page.locator('.move-hand-layer').count()==0
            page.wait_for_timeout(1100)
            assert page.locator('#board .cell-mark').count()==0
            page.evaluate("handleMessage({type:'joined',mark:'O'})")
            state([third],1,'local')
            assert page.locator('.cell[data-row="2"][data-col="2"] .cell-mark').inner_text()=='O'
            assert page.locator('.move-hand-layer').count()==0
            print('PASS: changing modes cancels old hands and reveals no stale marks; Local remains immediate',flush=True)
            page.emulate_media(reduced_motion='reduce')
            state([],0)
            state([first],1)
            assert page.locator('.cell[data-row="3"][data-col="3"] .cell-mark').inner_text()=='O'
            assert page.locator('.move-hand-layer').count()==0
            assert not errors,errors
            print('PASS: reduced-motion mode shows marks immediately without a hand',flush=True)
            page.evaluate("demoWins = {O:0,X:0}; handleMessage({type:'game_over',winner:'TIE',message:'Game over. It is a tie!'})")
            assert page.evaluate('demoWins.O === 0 && demoWins.X === 0')
            assert "It's a tie!" in page.locator('#messages').inner_text()
            page.evaluate("handleMessage({type:'game_options',host:true})")
            print('PASS: a tied Demo shows a tie without awarding either player a win',flush=True)
        finally:
            browser.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--browser-path',required=True)
    parser.add_argument('--port',type=int,default=18767)
    args=parser.parse_args()
    # Tests run this file from the application scripts directory.
    process=subprocess.Popen([sys.executable,'-B','-m','uvicorn','backend.app.main:app',
        '--host','127.0.0.1','--port',str(args.port)],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        url=f'http://127.0.0.1:{args.port}'
        wait_http_ready(url)
        run_harness(url,args.browser_path)
    finally:
        process.terminate()
        try:process.wait(timeout=5)
        except subprocess.TimeoutExpired:process.kill();process.wait()
