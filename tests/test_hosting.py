from pathlib import Path
import sys
from urllib.parse import parse_qs,urlsplit

from fastapi.testclient import TestClient
import pytest

from backend.app.hosting import hosting
from backend.app.main import app,manager
from backend.app.tunnel import SshTunnel


def receive(ws,kind,predicate=lambda msg:True):
    for _ in range(30):
        message=ws.receive_json()
        if message['type']==kind and predicate(message):
            return message
    raise AssertionError(kind)


@pytest.fixture
def hosted():
    saved=hosting.__dict__.copy()
    hosting.configure('https://whisk-test.trycloudflare.com')
    manager.reset()
    try:
        yield TestClient(app)
    finally:
        manager.reset()
        hosting.__dict__.update(saved)


def test_host_owns_blue_and_invitation_joins_red(hosted):
    with hosted.websocket_connect('/ws') as stranger:
        receive(stranger,'lobby')
        stranger.send_json({'type':'join','mode':'remote','invite_key':hosting.guest_key})
        assert 'O must start' in receive(stranger,'error')['message']
        assert manager.players=={}
    with hosted.websocket_connect('/ws') as blue:
        receive(blue,'lobby')
        blue.send_json({'type':'join','mode':'remote','host_key':hosting.host_key,'name':'Ignored'})
        joined=receive(blue,'joined')
        assert joined['mark']=='O'
        assert parse_qs(urlsplit(joined['invitation']).query)['join']==[hosting.guest_key]
        assert hosting.host_key not in joined['invitation']
        assert receive(blue,'state')['players']['O']=='O'
        with hosted.websocket_connect('/ws') as red:
            receive(red,'lobby')
            red.send_json({'type':'join','mode':'remote','invite_key':'wrong'})
            receive(red,'error')
            assert list(manager.players)==['O']
            red.send_json({'type':'join','mode':'remote','invite_key':hosting.guest_key})
            assert receive(red,'joined')['mark']=='X'
            assert receive(red,'state')['players']=={'O':'O','X':'X'}
            receive(blue,'state',lambda m:m['players']['X']=='X')
            blue.send_json({'type':'move','row':0,'col':0})
            assert receive(blue,'state',lambda m:m['pending']['O'])['pieces'][0]['mark']=='O'
            assert len(manager.state.pieces['O'])==0
            receive(red,'pending_flags',lambda m:m['pending']['O'])
            red.send_json({'type':'move','row':1,'col':1})
            a=receive(blue,'state',lambda m:m['turn']==1)
            b=receive(red,'state',lambda m:m['turn']==1)
            assert a['pieces']==b['pieces']
            assert len(a['pieces'])==2
            assert a['pending']=={'O':False,'X':False}


def test_local_shared_screen_is_immediate_and_uses_colors(hosted):
    with hosted.websocket_connect('/ws') as shared:
        receive(shared,'lobby')
        shared.send_json({'type':'join','mode':'local','host_key':hosting.host_key})
        assert receive(shared,'joined')['mark']=='O'
        state=receive(shared,'state')
        assert state['players']=={'O':'Blue','X':'Red'}
        assert state['local_next_mark']=='O'
        shared.send_json({'type':'move','row':2,'col':2})
        state=receive(shared,'state',lambda m:m['turn']==1)
        assert state['pending']=={'O':False,'X':False}
        assert state['pieces'][0]['mark']=='O'
        assert state['local_next_mark']=='X'
        shared.send_json({'type':'move','row':3,'col':3})
        state=receive(shared,'state',lambda m:m['turn']==2)
        assert [p['mark'] for p in state['pieces']]==['O','X']
        assert state['local_next_mark']=='O'


def test_runtime_marker_is_local_only_and_no_names_are_requested(hosted):
    page=hosted.get('/').text
    assert 'window.WHISK_RUNTIME = {"local": true, "remote": true}' in page
    assert hosting.host_key not in page and hosting.guest_key not in page
    assert 'id="nameInput"' not in page
    assert 'Remote (two computers)' in page
    source=Path('frontend/index.html').read_text()
    assert 'window.WHISK_RUNTIME =' not in source
    assert './static/app.js' in source


def test_tunnel_stops_child_and_removes_temporary_config(tmp_path):
    script=tmp_path/'fake-tunnel'
    script.write_text(f'#!{sys.executable}\nimport signal\nprint("https://test.app.lhr.life",flush=True)\nprint("Registered tunnel connection",flush=True)\nsignal.pause()\n')
    script.chmod(0o755)
    tunnel=SshTunnel(script,1234)
    try:
        assert tunnel.start(timeout=3)=='https://test.app.lhr.life'
        directory=Path(tunnel.directory.name)
        assert directory.exists()
    finally:
        tunnel.stop()
    assert tunnel.process.poll() is not None
    assert not directory.exists()


def test_ssh_relay_ignores_administration_urls(tmp_path):
    from backend.app.tunnel import SshTunnel
    script=tmp_path/'fake-ssh'
    script.write_text(f'#!{sys.executable}\nimport signal\nprint("Manage your key at https://admin.localhost.run",flush=True)\nprint("https://abc123.lhr.life tunneled with tls termination",flush=True)\nsignal.pause()\n')
    script.chmod(0o755)
    tunnel=SshTunnel(script,1234)
    try:
        assert tunnel.start(timeout=3)=='https://abc123.lhr.life'
    finally:
        tunnel.stop()


def test_hosted_game_survives_red_browser_refresh(hosted):
    with hosted.websocket_connect('/ws') as blue:
        receive(blue,'lobby')
        blue.send_json({'type':'join','mode':'remote','host_key':hosting.host_key})
        receive(blue,'joined');receive(blue,'state')
        with hosted.websocket_connect('/ws') as red:
            receive(red,'lobby')
            red.send_json({'type':'join','mode':'remote','invite_key':hosting.guest_key})
            receive(red,'joined');receive(red,'state')
            receive(blue,'state',lambda m:m['players']['X']=='X')
            blue.send_json({'type':'move','row':0,'col':0})
            receive(blue,'state',lambda m:m['pending']['O'])
            red.send_json({'type':'move','row':1,'col':1})
            before=receive(blue,'state',lambda m:m['turn']==1)
            receive(red,'state',lambda m:m['turn']==1)
        receive(blue,'state',lambda m:m['players']['X'] is None)
        with hosted.websocket_connect('/ws') as rejoined:
            receive(rejoined,'lobby')
            rejoined.send_json({'type':'join','mode':'remote','invite_key':hosting.guest_key})
            assert receive(rejoined,'joined')['mark']=='X'
            after=receive(rejoined,'state')
            assert after['turn']==1
            assert after['pieces']==before['pieces']
            assert after['scores']==before['scores']


def test_server_setup_defers_relay_until_authorized_remote_selection(hosted):
    hosting.configure('')
    starts=[]
    def start():
        starts.append(True)
        return 'https://test.lhr.life'
    hosting.public_starter=start
    assert starts == []
    with hosted.websocket_connect('/ws') as stranger:
        receive(stranger,'lobby')
        stranger.send_json({'type':'join','mode':'remote','invite_key':hosting.guest_key})
        receive(stranger,'error')
        assert starts == []
    with hosted.websocket_connect('/ws') as local:
        receive(local,'lobby')
        local.send_json({'type':'join','mode':'local','host_key':hosting.host_key})
        receive(local,'joined');receive(local,'state')
        assert starts == []
    with hosted.websocket_connect('/ws') as host:
        receive(host,'lobby')
        host.send_json({'type':'join','mode':'remote','host_key':hosting.host_key})
        assert receive(host,'joined')['invitation'].startswith('https://test.lhr.life/?join=')
        assert receive(host,'state')['players']['O']=='O'
        assert starts == [True]
        with hosted.websocket_connect('/ws') as guest:
            receive(guest,'lobby')
            guest.send_json({'type':'join','mode':'remote','invite_key':hosting.guest_key})
            receive(guest,'joined')
            assert receive(guest,'state')['players']=={'O':'O','X':'X'}
        assert starts == [True]


def test_failed_relay_leaves_mode_choices_available_and_can_retry(hosted):
    hosting.configure('')
    def fail():
        raise RuntimeError('relay unavailable')
    hosting.public_starter=fail
    with hosted.websocket_connect('/ws') as host:
        receive(host,'lobby')
        host.send_json({'type':'join','mode':'remote','host_key':hosting.host_key})
        assert 'Local, Computer, and Demo' in receive(host,'error')['message']
        assert manager.players=={} and manager.mode is None
        assert hosting.address==''
        host.send_json({'type':'join','mode':'local','host_key':hosting.host_key})
        receive(host,'joined')
        assert receive(host,'state')['mode']=='local'
        hosting.public_starter=lambda:'https://retry.lhr.life'
        host.send_json({'type':'set_mode','mode':'remote'})
        assert receive(host,'invitation')['url'].startswith('https://retry.lhr.life/')
        assert receive(host,'state')['players']['O']=='O'


def test_host_can_return_to_options_and_reuse_server_and_invitation(hosted):
    host_key, guest_key, invitation = hosting.host_key, hosting.guest_key, hosting.invitation
    with hosted.websocket_connect('/ws') as host, hosted.websocket_connect('/ws') as guest:
        receive(host,'lobby');receive(guest,'lobby')
        host.send_json({'type':'join','mode':'remote','host_key':host_key})
        receive(host,'joined');receive(host,'state')
        guest.send_json({'type':'join','mode':'remote','invite_key':guest_key})
        receive(guest,'joined');receive(guest,'state')
        guest.send_json({'type':'game_options'})
        assert receive(guest,'error')['message']=='Only the host can return to game options.'
        host.send_json({'type':'move','row':0,'col':0})
        receive(host,'state',lambda s:s['pending']['O'])
        host.send_json({'type':'game_options'})
        assert receive(host,'game_options')['host'] is True
        assert receive(guest,'game_options')['host'] is False
        assert receive(host,'lobby')['mode'] is None
        assert manager.players=={} and manager.state.pending['O'] is None
        guest.send_json({'type':'move','row':1,'col':1})
        assert receive(guest,'error')['message']=='You must join first.'
        for mode in ('local','human_vs_bot','demo'):
            host.send_json({'type':'join','mode':mode,'host_key':host_key})
            receive(host,'joined');receive(host,'state')
            task=manager.bot_move_task
            host.send_json({'type':'game_options'})
            receive(host,'game_options');receive(host,'lobby')
            assert manager.bot_move_task is None
            if task is not None: assert task.done()
            assert manager.mode is None and manager.state.turn==0
        host.send_json({'type':'join','mode':'remote','host_key':host_key})
        assert receive(host,'joined')['invitation']==invitation
        assert receive(guest,'lobby',lambda s:s['mode']=='remote')['players']['O']=='O'
        guest.send_json({'type':'join','mode':'remote','invite_key':guest_key})
        receive(guest,'joined')
        assert receive(guest,'state')['pieces']==[]
        assert hosting.host_key==host_key and hosting.guest_key==guest_key
