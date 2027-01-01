from types import SimpleNamespace
import pytest
from scripts import browser_handoff
from scripts.launch_request import launch_arguments

TOKEN='a'*32


def test_launch_request_keeps_tab_identity_and_game_mode():
    args=launch_arguments(f'whisk://remote?launch={TOKEN}&browser=chrome')
    assert args[1:]==['--mode','remote','--public','--return-tab',TOKEN,'--return-browser','chrome']
    args=launch_arguments(f'whisk://computer/?launch={TOKEN}&browser=safari')
    assert args[1:]==['--mode','human_vs_bot','--return-tab',TOKEN,'--return-browser','safari']
    assert launch_arguments('whisk://setup')[1:] == ['--setup']
    assert '--return-tab' not in launch_arguments('whisk://local')


@pytest.mark.parametrize('url',[
    'https://remote', 'whisk://remote/other', 'whisk://remote?command=anything',
    'whisk://remote?launch=bad', f'whisk://remote?launch={TOKEN}&browser=unknown',
    f'whisk://remote?launch={TOKEN}&launch={TOKEN}', 'whisk://remote?browser=chrome',
])
def test_launch_request_rejects_unrecognized_inputs(url):
    with pytest.raises(ValueError):launch_arguments(url)


def test_handoff_only_scripts_requested_running_browser(monkeypatch):
    monkeypatch.setattr(browser_handoff.sys,'platform','darwin')
    monkeypatch.setattr(browser_handoff,'running_applications',lambda:{'com.google.Chrome','com.apple.Safari'})
    calls=[]
    def run(args,**kwargs):
        calls.append((args,kwargs))
        return SimpleNamespace(returncode=0,stdout='navigated\n',stderr='')
    monkeypatch.setattr(browser_handoff.subprocess,'run',run)
    url='http://127.0.0.1:8000/?mode=remote&host=example'
    assert browser_handoff.return_to_browser(url,TOKEN,'chrome')
    assert len(calls)==1
    assert calls[0][0][-2:]==[url,TOKEN]
    assert 'ends with launchMarker' in calls[0][1]['input']
    assert 'set URL of candidateTab to targetURL' in calls[0][1]['input']
    assert 'com.apple.Safari' not in calls[0][1]['input']
    assert url not in calls[0][1]['input']


def test_no_second_tab_is_opened_if_original_tab_is_missing(monkeypatch):
    monkeypatch.setattr(browser_handoff,'return_to_browser',lambda *args:False)
    monkeypatch.setattr(browser_handoff.webbrowser,'open',lambda *args:pytest.fail('unexpected extra tab'))
    assert browser_handoff.show_game('http://127.0.0.1:8000/',TOKEN,'chrome') is False


def test_successful_handoff_does_not_open_a_new_tab(monkeypatch):
    monkeypatch.setattr(browser_handoff,'return_to_browser',lambda *args:True)
    monkeypatch.setattr(browser_handoff.webbrowser,'open',lambda *args:pytest.fail('unexpected extra tab'))
    assert browser_handoff.show_game('http://127.0.0.1:8000/',TOKEN,'chrome') is True


def test_manual_launcher_can_still_open_its_game(monkeypatch):
    opened=[]
    monkeypatch.setattr(browser_handoff.webbrowser,'open',lambda url:opened.append(url))
    assert browser_handoff.show_game('http://127.0.0.1:8000/')
    assert opened==['http://127.0.0.1:8000/']


def test_browser_handoff_rejects_nonlocal_destinations(monkeypatch):
    monkeypatch.setattr(browser_handoff.sys,'platform','darwin')
    with pytest.raises(ValueError):
        browser_handoff.return_to_browser('https://example.com/',TOKEN,'chrome')
