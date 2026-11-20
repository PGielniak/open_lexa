import pytest


@pytest.fixture(autouse=True)
def _no_sonos_background_threads(monkeypatch):
    """No warm-up or stream watcher threads reaching SoCo/TuneIn from tests."""
    from open_lexa.handlers.sonos.handler import SonosHandler
    from open_lexa.handlers.sonos.sonos import SonosSpeaker

    monkeypatch.setattr(SonosHandler, 'warm_cache', False)
    monkeypatch.setattr(SonosSpeaker, 'watch_stream_start', False)
