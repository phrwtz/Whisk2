from fastapi.testclient import TestClient
import pytest

from backend.app.main import app, manager
from backend.app.agents.search_adapter import SearchSession
from backend.app.agents.human_adapter import HumanVsAgentSession


def receive(ws, kind, predicate=lambda msg: True):
    for _ in range(30):
        msg = ws.receive_json()
        if msg.get('type') == kind and predicate(msg):
            return msg
    raise AssertionError(f'Expected {kind}')


@pytest.mark.parametrize('engine', ['search','legacy'])
def test_host_selects_engine_and_new_game_keeps_it(engine,monkeypatch):
    monkeypatch.setenv('WHISK_BOT_CHECKPOINT','/missing-checkpoint')
    monkeypatch.setenv('WHISK_BOT_DELAY_MIN_SEC','0')
    monkeypatch.setenv('WHISK_BOT_DELAY_MAX_SEC','0')
    monkeypatch.setenv('WHISK_SEARCH_TIME_SEC','.05')
    manager.reset()
    try:
        with TestClient(app) as client, client.websocket_connect('/ws') as ws:
            ws.send_json({'type':'join','name':'Tester','mode':'human_vs_bot','bot_engine':engine})
            receive(ws,'joined')
            state=receive(ws,'state')
            assert state['bot_engine'] == engine
            assert type(manager.bot_session) is (SearchSession if engine == 'search' else HumanVsAgentSession)
            ws.send_json({'type':'move','row':0,'col':0})
            state=receive(ws,'state',lambda msg: msg['turn']==1)
            assert state['pending'] == {'O':False,'X':False}
            ws.send_json({'type':'new_game'})
            state=receive(ws,'state',lambda msg: msg['turn']==0)
            assert state['bot_engine'] == engine
            assert manager.bot_engine == engine
    finally:
        manager.reset()


def test_invalid_engine_is_rejected_before_join():
    manager.reset()
    try:
        with TestClient(app) as client, client.websocket_connect('/ws') as ws:
            ws.send_json({'type':'join','name':'Tester','mode':'human_vs_bot','bot_engine':'unknown'})
            error=receive(ws,'error')
            assert 'engine' in error['message']
            assert not manager.players
    finally:
        manager.reset()
