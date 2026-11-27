from prometheus_client import CollectorRegistry, generate_latest

from open_lexa.device import (FORGET_SECONDS, ONLINE_SECONDS, TELEMETRY, Devices, Telemetry,
                              parse_telemetry, telemetry_packet)

TOKEN = bytes(range(16))
SAMPLE = Telemetry(device='192.168.88.25', uptime_s=3600, rssi_dbm=-61, channel=6, reset_reason=4,
                   heap_free=118344, heap_min_free=90000, psram_free=7863900, audio_stack_free=14432,
                   wakes=12, uploads_ok=9, uploads_failed=1, no_speech=2, capture_errors=0,
                   wifi_disconnects=3, last_upload_ms=420)


def test_packet_size_matches_firmware_layout():
    # App.cpp builds a 76-byte datagram; keep both sides in sync.
    assert TELEMETRY.size == 76


def test_roundtrip_and_rejects_foreign_or_malformed_packets():
    data = telemetry_packet(TOKEN, SAMPLE)
    assert parse_telemetry(data, TOKEN) == SAMPLE
    assert parse_telemetry(data, bytes(16)) is None           # wrong token
    assert parse_telemetry(data[:-1], TOKEN) is None          # truncated
    assert parse_telemetry(data + b'x', TOKEN) is None        # oversized
    assert parse_telemetry(b'OLX1' + data[4:], TOKEN) is None  # recording magic
    assert parse_telemetry(data[:20] + b'\x02' + data[21:], TOKEN) is None  # unknown version


def scrape(devices):
    registry = CollectorRegistry()
    registry.register(devices)
    return generate_latest(registry).decode()


def test_metrics_reflect_latest_packet_and_go_down_then_disappear():
    now = [1000.0]
    devices = Devices(clock=lambda: now[0])
    devices.update(SAMPLE)
    text = scrape(devices)
    assert 'open_lexa_device_up{device="192.168.88.25"} 1.0' in text
    assert 'open_lexa_device_wifi_rssi_dbm{device="192.168.88.25"} -61.0' in text
    assert 'open_lexa_device_info{device="192.168.88.25",reset_reason="panic"} 1.0' in text
    assert 'open_lexa_device_uploads_total{device="192.168.88.25",result="failed"} 1.0' in text
    assert 'open_lexa_device_wakes_total{device="192.168.88.25"} 12.0' in text
    assert 'open_lexa_device_last_upload_seconds{device="192.168.88.25"} 0.42' in text

    now[0] += ONLINE_SECONDS + 1
    assert 'open_lexa_device_up{device="192.168.88.25"} 0.0' in scrape(devices)

    now[0] += FORGET_SECONDS
    assert '192.168.88.25' not in scrape(devices)
