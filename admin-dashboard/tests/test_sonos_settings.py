import base64
import json

from fastapi.testclient import TestClient

from open_lexa.store import DirStore
from open_lexa_admin import db
from open_lexa_admin.app import create_app
from open_lexa.handlers.sonos.handler import SonosHandler


AUTH = {'Authorization': 'Basic ' + base64.b64encode(b'admin:correct-horse-battery').decode()}


def test_sonos_config_and_authenticated_controls(tmp_path, monkeypatch):
    called = []

    class Speaker:
        def __init__(self, ip, timeout):
            called.append(('connect', ip))

        def get_volume(self):
            return 20

        def set_volume(self, value):
            called.append(('volume', value))

        def play_favorite(self, name):
            called.append(('favorite', name))
            return name or 'Default'

        def info(self):
            return {'name': 'Living room', 'state': 'PLAYING', 'volume': 20}

    monkeypatch.setattr(SonosHandler, 'speaker_factory', Speaker)
    archive = tmp_path / 'archive'
    app = create_app(db_path=str(tmp_path / 'labels.sqlite3'), store=DirStore(archive),
                     username='admin', password='correct-horse-battery', background=False)
    with TestClient(app) as client:
        assert client.post('/settings/sonos-control', data={'action': 'play'}).status_code == 401
        assert client.post('/settings/handlers/unknown', headers=AUTH).status_code == 404
        response = client.post('/settings/sonos', headers=AUTH, follow_redirects=False, data={
            'enabled': '1', 'speaker_ip': '192.168.1.22', 'default_favorite': 'Chill',
            'default_radio': 'RMF FM', 'radio_stations': 'RMF FM, Radio 357',
            'volume_step': '5', 'volume_max': '40', 'spotify_client_id': 'client',
            'spotify_client_secret': 'top-secret', 'spotify_market': 'PL'})
        assert response.status_code == 303
        assert 'top-secret' not in client.get('/settings', headers=AUTH).text
        result = client.post('/settings/sonos-control', headers=AUTH,
                             data={'action': 'favorite', 'favorite': 'Chill'}).json()
        assert result['ok'] and result['status'] == 'handled'
        result = client.post('/settings/sonos-control', headers=AUTH,
                             data={'action': 'volume_up'}).json()
        assert result['ok'] and ('volume', 25) in called
        assert client.post('/settings/sonos-control', headers=AUTH,
                           data={'action': 'unknown'}).status_code == 400
        app.state.worker.export()
        published = json.loads((archive / '_config' / 'handlers.json').read_text())
        assert published['sonos']['speaker_ip'] == '192.168.1.22'
        assert published['sonos']['default_radio'] == 'RMF FM'
        assert published['sonos']['radio_stations'] == 'RMF FM, Radio 357'
        assert published['sonos']['spotify']['client_secret'] == 'top-secret'
        client.post('/settings/sonos', headers=AUTH, data={
            'enabled': '1', 'speaker_ip': '192.168.1.22',
            'default_favorite': '', 'default_radio': '', 'spotify_client_id': ''})
        conn = db.connect(app.state.worker.db_path)
        changed = db.get_setting(conn, 'handlers')['sonos']
        assert changed['default_favorite'] == ''
        assert changed['default_radio'] == ''
        assert changed['radio_stations'] == 'RMF FM, Radio 357'
        assert changed['spotify']['client_id'] == ''
        assert changed['spotify']['client_secret'] == 'top-secret'
        conn.close()
        # Unplugging in the generic plugin list keeps its configuration.
        client.post('/settings/handlers/sonos', headers=AUTH, data={})
        assert not client.post('/settings/sonos-control', headers=AUTH,
                               data={'action': 'play'}).json()['ok']
        conn = db.connect(app.state.worker.db_path)
        assert db.get_setting(conn, 'handlers')['sonos']['speaker_ip'] == '192.168.1.22'
        conn.close()


def test_sonos_announcement_settings_round_trip(tmp_path):
    archive = tmp_path / 'archive'
    app = create_app(db_path=str(tmp_path / 'labels.sqlite3'), store=DirStore(archive),
                     username='admin', password='correct-horse-battery', background=False)
    base = {'enabled': '1', 'speaker_ip': '192.168.1.22'}
    with TestClient(app) as client:
        page = client.get('/settings', headers=AUTH).text
        assert 'Okej, uruchamiam Spotify.' in page and 'phrase_not_understood' in page
        response = client.post('/settings/sonos', headers=AUTH, follow_redirects=False, data={
            **base, 'announce_present': '1', 'announce_enabled': '1', 'announce_base_url': ''})
        assert 'error=' in response.headers['location']
        client.post('/settings/sonos', headers=AUTH, data={
            **base, 'announce_present': '1', 'announce_enabled': '1',
            'announce_base_url': 'http://192.168.1.10:8081/', 'announce_voice': 'shimmer',
            'phrase_play_spotify': '  Jasne,  włączam Spotify ', 'phrase_pause': ''})
        app.state.worker.export()
        announce = json.loads((archive / '_config' / 'handlers.json').read_text())['sonos']['announce']
        assert announce['enabled'] is True
        assert announce['base_url'] == 'http://192.168.1.10:8081'
        assert announce['voice'] == 'shimmer' and announce['model'] == 'gpt-4o-mini-tts'
        assert announce['phrases']['play_spotify'] == 'Jasne, włączam Spotify'
        assert announce['phrases']['pause'] == ''
        assert announce['phrases']['not_understood'] == 'Sorry, nie zrozumiałam.'
        assert len(announce['phrases']) == 16  # 14 Sonos tools + not_understood + failed
        # Sonos switched off: the disabled fieldset submits nothing, settings survive.
        client.post('/settings/sonos', headers=AUTH, data={})
        conn = db.connect(app.state.worker.db_path)
        kept = db.get_setting(conn, 'handlers')['sonos']['announce']
        conn.close()
        assert kept['enabled'] is True and kept['phrases']['play_spotify'] == 'Jasne, włączam Spotify'
        assert 'Jasne, włączam Spotify' in client.get('/settings', headers=AUTH).text
