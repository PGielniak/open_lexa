"""Device telemetry: periodic ``OLT1`` UDP status packets from the ESP32.

The firmware sends one datagram every 30 s on the recording port (see
docs/UDP.md). It is fire-and-forget: no ACK, nothing is archived. The latest
packet per device is exposed as ``open_lexa_device_*`` Prometheus metrics.

The ``device`` label is the IPv4 address the device reports for itself; the
UDP peer address is not used because ServiceLB/MetalLB SNAT hides it.
"""
from __future__ import annotations

from dataclasses import dataclass
import hmac
import ipaddress
import struct
import threading
import time

from prometheus_client import REGISTRY
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily

MAGIC = b'OLT1'
VERSION = 1
# magic, token, version, uptime_s, rssi_dbm, channel, reset_reason,
# heap_free, heap_min_free, psram_free, audio_stack_free,
# wakes, uploads_ok, uploads_failed, no_speech, capture_errors,
# wifi_disconnects, last_upload_ms, device IPv4
TELEMETRY = struct.Struct('!4s16sBIbBB' + 'I' * 11 + '4s')
ONLINE_SECONDS = 90   # three missed 30 s packets
FORGET_SECONDS = 3600  # stop exposing a device that is gone

# esp_reset_reason_t (ESP-IDF 5.x)
RESET_REASONS = {
    0: 'unknown', 1: 'poweron', 2: 'ext', 3: 'sw', 4: 'panic', 5: 'int_wdt',
    6: 'task_wdt', 7: 'wdt', 8: 'deepsleep', 9: 'brownout', 10: 'sdio',
    11: 'usb', 12: 'jtag', 13: 'efuse', 14: 'pwr_glitch', 15: 'cpu_lockup',
}


@dataclass(frozen=True)
class Telemetry:
    device: str
    uptime_s: int
    rssi_dbm: int
    channel: int
    reset_reason: int
    heap_free: int
    heap_min_free: int
    psram_free: int
    audio_stack_free: int
    wakes: int
    uploads_ok: int
    uploads_failed: int
    no_speech: int
    capture_errors: int
    wifi_disconnects: int
    last_upload_ms: int


def telemetry_packet(token: bytes, t: Telemetry) -> bytes:
    """Encode like the firmware does (used by tests and tools)."""
    return TELEMETRY.pack(MAGIC, token, VERSION, t.uptime_s, t.rssi_dbm, t.channel,
                          t.reset_reason, t.heap_free, t.heap_min_free, t.psram_free,
                          t.audio_stack_free, t.wakes, t.uploads_ok, t.uploads_failed,
                          t.no_speech, t.capture_errors, t.wifi_disconnects,
                          t.last_upload_ms, ipaddress.IPv4Address(t.device).packed)


def parse_telemetry(data: bytes, token: bytes) -> Telemetry | None:
    """Return the decoded packet, or None for anything malformed or foreign."""
    if len(data) != TELEMETRY.size:
        return None
    (magic, packet_token, version, uptime_s, rssi_dbm, channel, reset_reason, heap_free,
     heap_min_free, psram_free, audio_stack_free, wakes, uploads_ok, uploads_failed,
     no_speech, capture_errors, wifi_disconnects, last_upload_ms, ip) = TELEMETRY.unpack(data)
    if magic != MAGIC or version != VERSION or not hmac.compare_digest(packet_token, token):
        return None
    return Telemetry(str(ipaddress.IPv4Address(ip)), uptime_s, rssi_dbm, channel, reset_reason,
                     heap_free, heap_min_free, psram_free, audio_stack_free, wakes, uploads_ok,
                     uploads_failed, no_speech, capture_errors, wifi_disconnects, last_upload_ms)


class Devices:
    """Latest telemetry per device, exposed as a Prometheus collector."""

    def __init__(self, clock=time.time):
        self._clock = clock
        self._lock = threading.Lock()
        self._latest: dict[str, tuple[float, Telemetry]] = {}

    def update(self, t: Telemetry) -> None:
        with self._lock:
            self._latest[t.device] = (self._clock(), t)

    def collect(self):
        now = self._clock()
        with self._lock:
            for device in [d for d, (seen, _) in self._latest.items() if now - seen > FORGET_SECONDS]:
                del self._latest[device]
            latest = sorted(self._latest.items())

        def gauge(name, doc, unit_labels=('device',)):
            return GaugeMetricFamily(name, doc, labels=list(unit_labels))

        up = gauge('open_lexa_device_up', f'1 if telemetry arrived in the last {ONLINE_SECONDS} s')
        seen = gauge('open_lexa_device_last_seen_timestamp_seconds', 'Unix time of the last telemetry packet')
        info = gauge('open_lexa_device_info', 'Reset reason of the current boot',
                     ('device', 'reset_reason'))
        gauges = {
            'uptime_s': gauge('open_lexa_device_uptime_seconds', 'Seconds since device boot'),
            'rssi_dbm': gauge('open_lexa_device_wifi_rssi_dbm', 'Wi-Fi signal strength'),
            'channel': gauge('open_lexa_device_wifi_channel', 'Wi-Fi channel'),
            'heap_free': gauge('open_lexa_device_heap_free_bytes', 'Free internal RAM'),
            'heap_min_free': gauge('open_lexa_device_heap_min_free_bytes', 'Lowest free internal RAM since boot'),
            'psram_free': gauge('open_lexa_device_psram_free_bytes', 'Free PSRAM'),
            'audio_stack_free': gauge('open_lexa_device_audio_stack_free_bytes',
                                      'Audio task stack high-water mark (free bytes)'),
            'last_upload_ms': gauge('open_lexa_device_last_upload_seconds',
                                    'Duration of the last recording upload', ),
        }
        counters = {
            'wakes': CounterMetricFamily('open_lexa_device_wakes', 'Wake word or serial triggers since boot',
                                         labels=['device']),
            'no_speech': CounterMetricFamily('open_lexa_device_no_speech',
                                             'Triggers dropped because no speech followed', labels=['device']),
            'capture_errors': CounterMetricFamily('open_lexa_device_capture_errors',
                                                  'Recordings discarded on audio read timeout', labels=['device']),
            'wifi_disconnects': CounterMetricFamily('open_lexa_device_wifi_disconnects',
                                                    'Wi-Fi disconnect events since boot', labels=['device']),
        }
        uploads = CounterMetricFamily('open_lexa_device_uploads', 'Recording uploads since boot',
                                      labels=['device', 'result'])
        for device, (when, t) in latest:
            up.add_metric([device], 1 if now - when <= ONLINE_SECONDS else 0)
            seen.add_metric([device], when)
            info.add_metric([device, RESET_REASONS.get(t.reset_reason, str(t.reset_reason))], 1)
            for field, family in gauges.items():
                value = getattr(t, field)
                family.add_metric([device], value / 1000 if field == 'last_upload_ms' else value)
            for field, family in counters.items():
                family.add_metric([device], getattr(t, field))
            uploads.add_metric([device, 'ok'], t.uploads_ok)
            uploads.add_metric([device, 'failed'], t.uploads_failed)
        yield from (up, seen, info, *gauges.values(), *counters.values(), uploads)


DEVICES = Devices()
REGISTRY.register(DEVICES)
