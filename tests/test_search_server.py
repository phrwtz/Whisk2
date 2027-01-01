from fastapi.testclient import TestClient
from backend.app.main import app,manager
from backend.app.agents.search_adapter import SearchSession


def receive(ws,kind,predicate=lambda msg:True):
    for _ in range(30):
        msg=ws.receive_json()
        if msg.get('type')==kind and predicate(msg):return msg
    raise AssertionError(f'Expected {kind}')


def test_computer_game_and_new_game_always_use_search(monkeypatch):
    monkeypatch.setenv('WHISK_BOT_DELAY_MIN_SEC','0')
    monkeypatch.setenv('WHISK_BOT_DELAY_MAX_SEC','0')
    monkeypatch.setenv('WHISK_SEARCH_TIME_SEC','.05')
    manager.reset()
    try:
        with TestClient(app) as client,client.websocket_connect('/ws') as ws:
            ws.send_json({'type':'join','mode':'human_vs_bot'})
            receive(ws,'joined');receive(ws,'state')
            assert type(manager.bot_session) is SearchSession
            ws.send_json({'type':'move','row':0,'col':0})
            state=receive(ws,'state',lambda msg:msg['turn']==1)
            assert state['pending']=={'O':False,'X':False}
            ws.send_json({'type':'new_game'})
            receive(ws,'state',lambda msg:msg['turn']==0)
            assert type(manager.bot_session) is SearchSession
    finally:manager.reset()
