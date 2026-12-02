"""Best-effort, low-rate history for the optional live processing branch."""
from __future__ import annotations

import json
from pathlib import Path
import queue
import threading
import time

from squeakview.common.diagnostics.memory_pressure import MemoryPressureSampler

MAX_NATIVE_SNAPSHOT_BYTES = 65536


def _reject_nonfinite(value):
    raise ValueError(f"non-finite native metric: {value}")


class LivePerformanceRecorder:
    """Sample native counters and memory pressure without blocking on disk I/O."""

    def __init__(self, directory: Path, cameras: int):
        self.path = Path(directory) / 'live_performance.jsonl'
        self.cameras = cameras
        self.memory = MemoryPressureSampler()
        self.error = None
        self.dropped = 0
        self._pending = queue.Queue(maxsize=4)
        self._thread = threading.Thread(target=self._write, name='live-performance-history', daemon=True)
        self._started = False
        self._closed = False
        try:
            self._thread.start()
            self._started = True
        except Exception as exc:
            self.error = f'history unavailable: {type(exc).__name__}: {exc}'

    def sample(self, pipeline, state):
        streams = []
        for stream in range(self.cameras):
            sample = {'schema_version': 1, 'stream_id': stream, 'available': False,
                      'error': 'pipeline not initialized'}
            if pipeline is not None:
                try:
                    raw = pipeline[f'live_metrics{stream}'].get('metrics-json')
                    if not isinstance(raw, str) or len(raw.encode('utf-8')) > MAX_NATIVE_SNAPSHOT_BYTES:
                        raise ValueError('invalid or oversized native metrics snapshot')
                    parsed = json.loads(raw, parse_constant=_reject_nonfinite)
                    if not isinstance(parsed, dict) or parsed.get('schema_version') != 1 or parsed.get('stream_id') != stream:
                        raise ValueError('native metrics identity/schema mismatch')
                    sample = parsed
                except Exception as exc:
                    sample['error'] = f'native metrics unavailable: {type(exc).__name__}: {exc}'
            streams.append(sample)
        try:
            memory = self.memory.sample()
        except Exception as exc:
            memory = {'error': f'memory metrics unavailable: {type(exc).__name__}: {exc}'}
        return {'schema_version': 1, 'host_monotonic_ns': time.monotonic_ns(),
                'host_unix_ns': time.time_ns(), 'state': state, 'streams': streams,
                'memory': memory, 'history_dropped': self.dropped, 'history_error': self.error}

    def record(self, snapshot):
        if not self._started or self._closed or self.error is not None:
            return
        try:
            self._pending.put_nowait(snapshot)
        except queue.Full:
            self.dropped += 1

    def _write(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open('x', buffering=65536) as handle:
                while True:
                    snapshot = self._pending.get()
                    if snapshot is None:
                        break
                    handle.write(json.dumps(snapshot, separators=(',', ':'), allow_nan=False) + '\n')
                    # Once-per-second history is visible while recording too.
                    handle.flush()
        except Exception as exc:
            self.error = f'history unavailable: {type(exc).__name__}: {exc}'

    def close(self):
        if self._closed:
            return
        self._closed = True
        if not self._started:
            return
        # History is diagnostic: a stalled disk must never hold up capture exit.
        try:
            self._pending.put_nowait(None)
        except queue.Full:
            try:
                self._pending.get_nowait()
                self.dropped += 1
            except queue.Empty:
                pass
            try:
                self._pending.put_nowait(None)
            except queue.Full:
                return
        self._thread.join(timeout=1)
        if self._thread.is_alive():
            self.error = 'history writer did not finish within one second'
