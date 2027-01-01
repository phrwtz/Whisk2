#!/usr/bin/env python3
"""Check invitation first paint and delayed joining with a real browser.

Requires Playwright and Chromium (or --browser-path to an installed Chrome).
WebSocket messages are held by the test; no public relay is opened.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.frontend_bot_harness import wait_http_ready


def run_harness(base_url,browser_path=None):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as playwright:
        options={'headless':True}
        if browser_path:
            options['executable_path']=browser_path
        browser=playwright.chromium.launch(**options)
        try:
            context=browser.new_context()
            page=context.new_page()
            page.route('**/static/app.js*',lambda route:route.abort())
            page.goto(base_url+'/?join=invitation-test')
            assert page.locator('#invitationWaiting').is_visible()
            assert 'Please wait' in page.locator('#invitationWaiting').inner_text()
            assert not page.locator('#setup').is_visible()
            assert not page.locator('#modePicker').is_visible()
            assert not page.locator('#game').is_visible()
            context.close()
            print('PASS: invitation waiting message appears even before the game JavaScript loads',flush=True)

            context=browser.new_context()
            page=context.new_page()
            errors=[]
            sockets=[]
            outgoing=[]
            page.on('pageerror',lambda error:errors.append(str(error)))
            def intercept(socket):
                sockets.append(socket)
                socket.on_message(lambda message:outgoing.append(json.loads(message)))
            context.route_web_socket('**/ws',intercept)
            page.goto(base_url+'/?join=invitation-test')
            page.wait_for_function('ws && ws.readyState === WebSocket.OPEN')
            assert page.locator('#invitationWaiting').is_visible()
            assert not page.locator('#setup').is_visible()
            assert 'Joining O' in page.locator('#status').inner_text()
            socket=sockets[0]
            socket.send(json.dumps({'type':'lobby','mode':'remote','players':{'O':'O','X':None}}))
            page.wait_for_function('launchAutoJoined')
            assert any(m['type']=='join' and m['invite_key']=='invitation-test' for m in outgoing)
            socket.send(json.dumps({'type':'joined','mark':'X'}))
            page.wait_for_function('myMark === "X"')
            assert page.locator('#invitationWaiting').is_visible()
            assert not page.locator('#game').is_visible()
            socket.send(json.dumps({
                'type':'state','turn':0,'mode':'remote','players':{'O':'O','X':'X'},
                'pieces':[],'scores':{'O':0,'X':0},'pending':{'O':False,'X':False},
                'game_over':False,'refresh':False,'highlight':[],
            }))
            page.wait_for_function('!waitingForInvitation')
            assert page.locator('#game').is_visible()
            assert page.locator('#board .cell').count()==64
            assert not page.locator('#invitationWaiting').is_visible()
            assert not page.locator('#setup').is_visible()
            assert 'You are X' in page.locator('#status').inner_text()
            assert page.locator('#scores').inner_text() == 'O: 0\nX: 0'
            assert 'blue' not in page.locator('#messages').inner_text().lower()
            assert 'red' not in page.locator('#messages').inner_text().lower()
            assert not errors,errors
            print('PASS: mode choices stay hidden through the delayed handshake; the ready board replaces the waiting screen',flush=True)

            socket.send(json.dumps({'type':'game_options','host':False}))
            page.wait_for_function('waitingForInvitation && myMark === null')
            assert not page.locator('#setup').is_visible()
            before=sum(m['type']=='join' for m in outgoing)
            socket.send(json.dumps({'type':'lobby','mode':None,'players':{'O':None,'X':None}}))
            page.wait_for_function('lobbyMode === null')
            assert sum(m['type']=='join' for m in outgoing)==before
            socket.send(json.dumps({'type':'lobby','mode':'local','players':{'O':'Blue','X':'Red'}}))
            page.wait_for_function('lobbyMode === "local"')
            assert sum(m['type']=='join' for m in outgoing)==before
            socket.send(json.dumps({'type':'lobby','mode':'remote','players':{'O':'O','X':None}}))
            page.wait_for_function('launchAutoJoined')
            socket.send(json.dumps({'type':'joined','mark':'X'}))
            socket.send(json.dumps({
                'type':'state','turn':0,'mode':'remote','players':{'O':'O','X':'X'},
                'pieces':[],'scores':{'O':0,'X':0},'pending':{'O':False,'X':False},
                'game_over':False,'refresh':False,'highlight':[],
            }))
            page.wait_for_function('!waitingForInvitation')
            assert page.locator('#game').is_visible()
            print('PASS: invited player waits during mode selection and Local, then rejoins the next Remote game',flush=True)

            page.route('**/static/app.js*',lambda route:route.abort())
            page.reload()
            assert '?' not in page.url
            assert page.locator('#invitationWaiting').is_visible()
            assert not page.locator('#setup').is_visible()
            context.close()
            print('PASS: refreshing red’s cleaned invitation URL also starts on the waiting screen',flush=True)

            context=browser.new_context()
            page=context.new_page()
            sockets=[]
            context.route_web_socket('**/ws',lambda socket:sockets.append(socket))
            page.goto(base_url+'/?join=expired-test')
            page.wait_for_function('ws && ws.readyState === WebSocket.OPEN')
            sockets[0].send(json.dumps({'type':'error','message':'This invitation is no longer valid.'}))
            page.wait_for_function('document.querySelector("#invitationWaitingMessage").textContent.includes("Unable to join")')
            assert not page.locator('#setup').is_visible()
            context.close()
            print('PASS: join errors explain the problem without showing unrelated mode buttons',flush=True)

            context=browser.new_context()
            page=context.new_page()
            context.route_web_socket('**/ws',lambda socket:None)
            page.goto(base_url)
            assert page.locator('#setup').is_visible()
            assert page.locator('#modePicker').is_visible()
            assert not page.locator('#invitationWaiting').is_visible()
            context.close()
            print('PASS: ordinary visits still show the normal mode picker',flush=True)
        finally:
            browser.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=18766)
    parser.add_argument('--browser-path')
    args=parser.parse_args()
    process=subprocess.Popen([sys.executable,'-B','-m','uvicorn','backend.app.main:app','--host','127.0.0.1','--port',str(args.port)],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        url=f'http://127.0.0.1:{args.port}'
        wait_http_ready(url)
        run_harness(url,args.browser_path)
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill();process.wait()


if __name__=='__main__':
    main()
