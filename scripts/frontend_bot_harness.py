#!/usr/bin/env python3
"""Browser checks for color-labelled local, computer, and demo modes.

Requires playwright plus its Chromium browser, or --browser-path to Chrome.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request


def wait_http_ready(url,timeout_s=15):
    deadline=time.monotonic()+timeout_s
    while time.monotonic()<deadline:
        try:
            with urllib.request.urlopen(url,timeout=1) as response:
                if response.status==200:
                    return
        except OSError:
            pass
        time.sleep(.1)
    raise RuntimeError('Local server did not start')


def run_harness(base_url,bot_seed,browser_path=None):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as playwright:
        options={'headless':True}
        if browser_path:
            options['executable_path']=browser_path
        browser=playwright.chromium.launch(**options)
        try:
            context=browser.new_context()
            page=context.new_page()
            errors=[]
            page.on('pageerror',lambda error:errors.append(str(error)))
            page.goto(base_url)
            page.wait_for_function('ws && ws.readyState === WebSocket.OPEN')
            assert page.locator('#nameInput').count()==0
            assert page.locator('#botEngine').count()==0
            page.click('#localBtn')
            page.wait_for_function('myMark === "O" && modeChosen === "local"')
            assert 'Blue' in page.locator('#messages').inner_text()
            page.click('.cell[data-row="0"][data-col="0"]')
            page.wait_for_function('serverPieces.length === 1')
            assert page.locator('.cell[data-row="0"][data-col="0"] .cell-mark').inner_text()=='O'
            assert 'Red' in page.locator('#messages').inner_text()
            assert page.locator('.move-hand-layer').count()==0
            page.click('.cell[data-row="0"][data-col="1"]')
            page.wait_for_function('serverPieces.length === 2')
            assert page.locator('.cell[data-row="0"][data-col="1"] .cell-mark').inner_text()=='X'
            assert not errors,errors
            page.evaluate('window.__originalSocket = ws')
            page.click('#gameOptionsBtn')
            page.wait_for_function('myMark === null && modeChosen === null')
            assert page.locator('#setup').is_visible()
            assert not page.locator('#serverSetup').is_visible()
            assert page.evaluate('ws === window.__originalSocket')
            print('PASS: Local returns to game choices on the same server and socket',flush=True)
            page.click('#humanVsBotBtn')
            page.wait_for_function('myMark === "O" && modeChosen === "human_vs_bot"')
            page.click('.cell[data-row="0"][data-col="0"]')
            page.wait_for_function('serverPieces.some(p => p.mark === "O") && serverPieces.some(p => p.mark === "X")',timeout=20000)
            assert 'Search player' in page.locator('#activeBotPlayer').inner_text()
            assert 'Blue:' in page.locator('#scores').inner_text()
            assert 'Red:' in page.locator('#scores').inner_text()
            page.click('#gameOptionsBtn')
            page.wait_for_function('myMark === null && modeChosen === null')
            assert page.locator('.move-hand-layer').count()==0
            assert page.evaluate('ws === window.__originalSocket')
            print('PASS: Computer returns to options and cancels outstanding move animations',flush=True)
            page.evaluate("""() => {
              window.__demoMoves=[]; window.__demoVisible=[]; const seen=new Set();
              ws.addEventListener('message',e=>{const m=JSON.parse(e.data); if(m.type==='demo_move') __demoMoves.push({...m,at:performance.now()});});
              new MutationObserver(records=>{for(const r of records) for(const n of r.addedNodes) {
                if(!n.classList?.contains('cell-mark')) continue;
                const key=n.textContent+':'+r.target.dataset.row+','+r.target.dataset.col;
                if(!seen.has(key)){seen.add(key); __demoVisible.push({key,at:performance.now()});}
              }}).observe(boardEl,{subtree:true,childList:true});
            }""")
            page.click('#demoBtn')
            page.wait_for_function('modeChosen === "demo"')
            assert page.locator('#activeBotPlayer').is_hidden()
            page.wait_for_function('localNextMark === "X"',timeout=20000)
            assert 'X to move' in page.locator('#messages').inner_text()
            assert 'O wins:' in page.locator('#messages').inner_text()
            assert 'X wins:' in page.locator('#messages').inner_text()
            assert 'Blue wins' not in page.locator('#messages').inner_text()
            assert 'Red wins' not in page.locator('#messages').inner_text()
            page.wait_for_function('localNextMark === "O" && serverPieces.some(p => p.mark === "X")',timeout=20000)
            assert 'O to move' in page.locator('#messages').inner_text()
            assert 'scoring' not in page.locator('#messagesCard').inner_text()
            print('PASS: Demo shows X then O to move, without strategy descriptions',flush=True)
            page.wait_for_function('__demoVisible.length >= 4',timeout=25000)
            moves=page.evaluate('__demoMoves.slice(0,4)')
            visible=page.evaluate('__demoVisible.slice(0,4)')
            assert [m['source'] for m in moves[:2]]==['demo_opening_random']*2
            assert all(m['source'].startswith('search_') for m in moves[2:])
            assert all(b['at']-a['at']>=(2950 if move['mark']=='X' else 1950)
                       for move,a,b in zip(moves[1:],visible,visible[1:])),visible
            print('PASS: random openings then Search, with O at two seconds and X at three seconds (within one animation frame)',flush=True)
            page.click('#gameOptionsBtn')
            page.wait_for_function('myMark === null && modeChosen === null')
            page.wait_for_timeout(1200)
            assert page.evaluate('serverPieces.length === 0 && ws === window.__originalSocket')
            assert page.locator('.move-hand-layer').count()==0
            assert not errors,errors
            context.close()
            print('PASS: Demo returns to options and stays stopped',flush=True)
        finally:
            browser.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--bot-seed',type=int,default=123)
    parser.add_argument('--browser-path')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    env=os.environ.copy()
    env.update(WHISK_BOT_DELAY_MIN_SEC='0',WHISK_BOT_DELAY_MAX_SEC='0',WHISK_SEARCH_TIME_SEC='.05',WHISK_DEMO_DELAY_MIN_SEC='0',WHISK_DEMO_DELAY_MAX_SEC='0')
    process=subprocess.Popen([sys.executable,'-B','-m','uvicorn','backend.app.main:app','--host',args.host,'--port',str(args.port)],cwd=root,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        url=f'http://{args.host}:{args.port}'
        wait_http_ready(url)
        run_harness(url,args.bot_seed,args.browser_path)
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill();process.wait()


if __name__=='__main__':
    main()
