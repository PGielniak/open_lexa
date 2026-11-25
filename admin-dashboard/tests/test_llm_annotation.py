import base64
import json
from fastapi.testclient import TestClient
from open_lexa.store import DirStore
from open_lexa_admin.app import create_app

AUTH = {'Authorization': 'Basic ' + base64.b64encode(b'admin:correct-horse-battery').decode()}


def test_llm_settings_published_and_old_endpoints_removed(tmp_path):
    archive = tmp_path / 'archive'
    app = create_app(db_path=str(tmp_path / 'labels.sqlite3'), store=DirStore(archive),
                     username='admin', password='correct-horse-battery', background=False)
    with TestClient(app) as client:
        assert client.post('/annotate', headers=AUTH).status_code == 404
        assert client.get('/dictionary', headers=AUTH).status_code == 404
        response = client.post('/settings/llm', headers=AUTH, follow_redirects=False, data={
            'url': 'https://llm.example/v1', 'model': 'my-model', 'api_key': 'secret',
            'receiver_mode': 'always'})
        assert response.status_code == 303
        assert 'value="secret"' not in client.get('/settings', headers=AUTH).text
        app.state.worker.export()
        payload = json.loads((archive / '_config' / 'llm.json').read_text())
        assert payload['mode'] == 'always' and payload['api_key'] == 'secret'
        client.post('/settings/llm', headers=AUTH, data={'receiver_mode': 'off'})
        app.state.worker.export()
        assert 'api_key' not in json.loads((archive / '_config' / 'llm.json').read_text())


def test_llm_decider_settings_published_and_validated(tmp_path):
    archive = tmp_path / 'archive'
    app = create_app(db_path=str(tmp_path / 'labels.sqlite3'), store=DirStore(archive),
                     username='admin', password='correct-horse-battery', background=False)
    with TestClient(app) as client:
        rejected = client.post('/settings/llm', headers=AUTH, follow_redirects=False, data={
            'url': 'http://open-lexa-llm.open-lexa.svc:8000/v1', 'model': 'gemma4:e2b',
            'api_key': 'secret', 'receiver_mode': 'always', 'decider': 'decisions'})
        assert 'error=' in rejected.headers['location']
        client.post('/settings/llm', headers=AUTH, data={
            'url': 'https://api.openai.com/v1', 'model': 'gpt-4o-mini', 'api_key': 'secret',
            'receiver_mode': 'always', 'decider': 'shadow', 'decision_threshold': '0.75'})
        app.state.worker.export()
        payload = json.loads((archive / '_config' / 'llm.json').read_text())
        assert payload['decider'] == 'shadow' and payload['decision_model'] == 'gpt-6-luna'
        assert payload['decision_threshold'] == '0.75'
        assert 'value="shadow" checked' in client.get('/settings', headers=AUTH).text
        assert payload['fast_path'] == 'on'  # default
        client.post('/settings/llm', headers=AUTH, data={
            'url': 'https://api.openai.com/v1', 'model': 'gpt-4o-mini', 'api_key': 'secret',
            'receiver_mode': 'always', 'decider': 'shadow', 'fast_path': 'off'})
        app.state.worker.export()
        payload = json.loads((archive / '_config' / 'llm.json').read_text())
        assert payload['fast_path'] == 'off'
        assert 'name="fast_path" value="off" checked' in client.get('/settings', headers=AUTH).text


def test_connection_test_checks_decisions_endpoint():
    from types import SimpleNamespace as NS
    from open_lexa_admin.llm import ConnectionTest

    posted = []
    client = NS(chat=NS(completions=NS(create=lambda **_: NS(choices=[1]))),
                post=lambda path, **kw: posted.append(path) or {'answers': [
                    {'type': 'choice', 'name': 'tool', 'choice': 'volume_down', 'confidence': 0.9},
                    {'type': 'predicate', 'name': 'command', 'probability': 0.95}]})
    tester = ConnectionTest({'url': 'https://api.openai.com/v1', 'model': 'm', 'api_key': 'k',
                             'decider': 'decisions'}, client=client)
    assert 'Decisions gpt-6-luna odpowiada' in tester.test() and posted == ['/decisions']
