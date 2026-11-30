"""Bounded, Qt-free presentation of per-camera frame queues."""
from dataclasses import dataclass
from pathlib import Path
import math
import time

from squeakview.common import run_context
from squeakview.common.run_layout import artifact_path
from .run_presentation import _last_complete_csv_row


@dataclass(frozen=True)
class QueueGauge:
    key: str
    label: str
    current: int | None = None
    capacity: int | None = None
    state: str = 'unavailable'
    detail: str = ''
    warning_at: int | None = None

    @property
    def text(self):
        if self.state == 'disabled':
            return 'Off'
        value = str(self.current) if self.current is not None else '—'
        capacity = str(self.capacity) if self.capacity is not None else '—'
        text = f'{value} in flight' if self.key == 'encoder' else f'{value} / {capacity}'
        if self.state in {'stale', 'stopped'}:
            text += f' · {self.state}'
        return text


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _count(value):
    try:
        if isinstance(value, bool) or value is None:
            return None
        parsed = int(value)
        return parsed if parsed >= 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _fresh(timestamp, now):
    try:
        age = now - float(timestamp)
        return math.isfinite(age) and -1 <= age <= 4
    except (TypeError, ValueError, OverflowError):
        return False


def scan_queues(run_path: Path, *, display_sample=None, active=True, now=None):
    """Return one row per camera. Missing samples never become an empty queue."""
    now = time.monotonic() if now is None else now
    status = run_context.read_live_snapshot(artifact_path(run_path, 'run_status.json'))
    capture = _mapping(status.get('capture'))
    recording = _mapping(status.get('recording'))
    inference = _mapping(status.get('inference'))
    services = _mapping(status.get('live_services'))
    camera_count = min(16, max(1, _count(capture.get('num_cameras')) or 1))
    live_enabled = bool(services.get('inference_requested', inference.get('enabled', True)) or
                        services.get('preview_requested', inference.get('preview_enabled', True)))
    preview_enabled = bool(services.get('preview_requested', inference.get('preview_enabled', True)))
    live = run_context.read_live_snapshot(artifact_path(run_path, 'diagnostics/live_status.json'))
    live_queues = live.get('queues') if isinstance(live.get('queues'), list) else []
    live_fresh = _fresh(live.get('heartbeat_monotonic'), now) and live.get('state') == 'running'
    display_sample = _mapping(display_sample)
    rows = []
    for index in range(camera_count):
        suffix = '' if index == 0 else f'_cam{index}'
        camera = _last_complete_csv_row(artifact_path(run_path, f'diagnostics/camera{suffix}.csv'))
        record = _last_complete_csv_row(artifact_path(run_path, f'diagnostics/recording{suffix}.csv'))
        runtime = run_context.read_live_snapshot(artifact_path(run_path, f'diagnostics/camera_runtime{suffix}.json'))
        devices = runtime.get('cameras')
        devices = devices if isinstance(devices, list) else []
        device = devices[0] if devices and isinstance(devices[0], dict) else {}
        samples = live_queues[index] if index < len(live_queues) and isinstance(live_queues[index], dict) else {}

        def gauge(key, label, current, capacity, fresh, detail, enabled=True, warning=None):
            current, capacity = _count(current), _count(capacity)
            state = ('disabled' if not enabled else 'stopped' if not active else
                     'unavailable' if current is None else 'live' if fresh else 'stale')
            return QueueGauge(key, label, current, capacity, state, detail, warning)

        def csv_fresh(row):
            try:
                return _fresh(float(row.get('host_monotonic_ns', 'nan')) / 1e9, now)
            except (TypeError, ValueError, OverflowError):
                return False

        row = [
            gauge('camera', 'Camera', camera.get('stream_output_buffers'),
                  device.get('configured_stream_buffer_count', recording.get('source_transport_buffer_count')),
                  csv_fresh(camera), 'Filled camera transport buffers waiting to be delivered / configured buffers.'),
            gauge('record', 'Record backlog', record.get('waiting_for_record_admission'),
                  recording.get('record_queue_capacity_frames'), csv_fresh(record),
                  'Frames awaiting encoder admission / recording queue capacity. Includes frames in transfer; '
                  'can briefly exceed queue occupancy. Recording stops at its safety threshold before capacity.',
                  warning=_count(recording.get('backpressure_warning_frames'))),
        ]
        for key, label, enabled, detail in (
            ('handoff', 'Live handoff', live_enabled, 'Unread slots / handoff capacity. A full buffer replaces the oldest unlocked frame.'),
            ('live_input', 'Live input', live_enabled, 'Frames queued before conversion and inference / capacity. Old pending frames may be replaced.'),
            ('preview', 'Preview out', preview_enabled, 'Frames waiting for preview delivery / capacity. Preview may shed frames.'),
        ):
            sample = _mapping(samples.get(key))
            row.append(gauge(key, label, sample.get('current'), sample.get('capacity'), live_fresh,
                             detail, enabled=enabled))
        # The embedded renderer currently displays camera 0 only.
        row.append(gauge('display', 'Display', display_sample.get('current') if index == 0 else None,
                         display_sample.get('capacity') if index == 0 else None,
                         _fresh(display_sample.get('received_monotonic'), now),
                         'Frames waiting in the GUI renderer / capacity. Camera 1 is the embedded preview.',
                         enabled=preview_enabled and index == 0))
        row.append(gauge('encoder', 'Encoder', record.get('encoder_in_flight'), None, csv_fresh(record),
                         'Frames admitted to the encoder but not yet emitted. No fixed queue capacity.'))
        rows.append(tuple(row))
    return tuple(rows)
