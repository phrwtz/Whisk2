#!/usr/bin/env python3
"""Start a temporary public game and check O/X play over HTTPS and WSS.
Requires an internet connection and OpenSSH; stops its server and relay on exit.
"""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import urlsplit,parse_qs
import urllib.request

import websockets

root=Path(__file__).resolve().parents[1]
proc=subprocess.Popen([str(root/'.venv/bin/python'),'-B',str(root/'scripts/run_local.py'),'--setup','--no-browser','--port','0'],cwd='/tmp',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
try:
    lines=[]
    host_url=None
    for _ in range(40):
        line=proc.stdout.readline()
        if not line:
            raise RuntimeError('Host startup failed: '+''.join(lines))
        lines.append(line)
        if line.startswith('Whisk local address:'):
            host_url=line.split(': ',1)[1].strip()
        if 'Application startup complete.' in line:
            break
    assert host_url,lines
    assert not any('Internet invitation ready.' in line for line in lines)
    local=urlsplit(host_url)
    host_key=parse_qs(local.query)['host'][0]
    origin=f'http://{local.netloc}'
    print('PASS: setup server starts before mode selection, without an HTTPS tunnel',flush=True)

    async def receive(ws,kind,predicate=lambda m:True):
        for _ in range(30):
            m=json.loads(await asyncio.wait_for(ws.recv(),50))
            if m['type']==kind and predicate(m):
                return m
        raise AssertionError(kind)

    async def play():
        # An uninvited browser cannot claim the first/blue seat.
        async with websockets.connect(f'ws://{local.netloc}/ws') as uninvited:
            await receive(uninvited,'lobby')
            await uninvited.send(json.dumps({'type':'join','mode':'remote','invite_key':'wrong'}))
            err=await receive(uninvited,'error')
            assert 'O must start' in err['message']
        async with websockets.connect(f'ws://{local.netloc}/ws') as blue:
            await receive(blue,'lobby')
            await blue.send(json.dumps({'type':'join','mode':'remote','host_key':host_key}))
            joined=await receive(blue,'joined')
            assert joined['mark']=='O'
            invitation=urlsplit(joined['invitation'])
            assert invitation.scheme=='https' and invitation.hostname.endswith(('.trycloudflare.com','.lhr.life','.localhost.run'))
            guest_key=parse_qs(invitation.query)['join'][0]
            state=await receive(blue,'state')
            assert state['players']['O']=='O'
            print('PASS: O seat protected and public invitation generated',flush=True)
            public=f'https://{invitation.netloc}'
            for i in range(20):
                try:
                    def get_page():
                        return urllib.request.urlopen(public+'/',timeout=4).read().decode()
                    page=await asyncio.to_thread(get_page)
                    assert 'window.WHISK_RUNTIME' in page
                    break
                except Exception as exc:
                    if i in (0,4,14,24):
                        print(type(exc).__name__,str(exc)[:200],flush=True)
                    if i in (4,14,24):
                        print('Waiting for the public tunnel to become reachable…',flush=True)
                    await asyncio.sleep(1)
            else:
                raise AssertionError('Public HTTPS invitation was not reachable')
            print('PASS: game HTML reachable through public HTTPS',flush=True)
            async with websockets.connect(f'wss://{invitation.netloc}/ws',open_timeout=20) as red:
                await receive(red,'lobby')
                await red.send(json.dumps({'type':'join','mode':'remote','invite_key':guest_key}))
                assert (await receive(red,'joined'))['mark']=='X'
                state=await receive(red,'state')
                assert state['players']=={'O':'O','X':'X'}
                await receive(blue,'state',lambda m:m['players']['X']=='X')
                await blue.send(json.dumps({'type':'move','row':0,'col':0}))
                preview=await receive(blue,'state',lambda m:m['pending']['O'])
                assert len(preview['pieces'])==1 and preview['pieces'][0]['mark']=='O'
                await receive(red,'pending_flags',lambda m:m['pending']['O'])
                # Ask for a fresh snapshot to verify blue's pending square is hidden.
                await red.send(json.dumps({'type':'lobby'}))
                await receive(red,'lobby')
                await red.send(json.dumps({'type':'move','row':1,'col':1}))
                blue_state=await receive(blue,'state',lambda m:m['turn']==1)
                red_state=await receive(red,'state',lambda m:m['turn']==1)
                assert blue_state['pieces']==red_state['pieces']
                assert {p['mark'] for p in red_state['pieces']}=={'O','X'}
                assert blue_state['pending']=={'O':False,'X':False}
                print('PASS: X joined over public WSS; both browsers received the same committed board',flush=True)
                await red.send(json.dumps({'type':'set_mode','mode':'local'}))
                assert (await receive(red,'error'))['message']=='Only O can set mode.'
                print('PASS: X cannot take control of the host mode',flush=True)
    asyncio.run(play())
finally:
    proc.terminate()
    try:
        proc.wait(timeout=12)
    except subprocess.TimeoutExpired:
        proc.kill();proc.wait()
