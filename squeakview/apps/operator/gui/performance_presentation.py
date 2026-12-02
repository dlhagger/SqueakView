"""Present bounded live snapshots without reading the performance history."""
from dataclasses import dataclass
import math
import os
from pathlib import Path
import time

from squeakview.common import run_context
from squeakview.common.run_layout import artifact_path
from .queue_presentation import _mapping, _count, _fresh
from .run_presentation import _last_complete_csv_row


@dataclass(frozen=True)
class PerformanceValue:
    label: str
    text: str
    state: str = 'unavailable'
    detail: str = ''
    warning: bool = False


@dataclass(frozen=True)
class PerformanceGroup:
    title: str
    values: tuple[PerformanceValue, ...]


@dataclass(frozen=True)
class PerformancePresentation:
    summary: str
    groups: tuple[PerformanceGroup, ...]


def _number(value):
    try:
        if value is None or isinstance(value, bool):
            return None
        number = float(value)
        return number if math.isfinite(number) and number >= 0 else None
    except (ValueError, TypeError, OverflowError):
        return None


def _state(available, timestamp, now, active):
    if not available:
        return 'unavailable'
    if not active:
        return 'stopped'
    return 'live' if _fresh(timestamp, now) else 'stale'


def _shown(number, suffix='', digits=1):
    return '—' if number is None else f'{number:.{digits}f}{suffix}'


def scan_performance(run_path: Path, *, active=True, now=None):
    now = time.monotonic() if now is None else now
    status = run_context.read_live_snapshot(artifact_path(run_path, 'run_status.json'))
    live = run_context.read_live_snapshot(artifact_path(run_path, 'diagnostics/live_status.json'))
    performance = _mapping(live.get('performance'))
    streams = performance.get('streams')
    streams = streams if isinstance(streams, list) else []
    by_id = {s['stream_id']: s for s in streams if isinstance(s, dict)
             and type(s.get('stream_id')) is int and 0 <= s['stream_id'] < 16}
    count = min(16, max(1, _count(_mapping(status.get('capture')).get('num_cameras')) or 1))
    enabled = bool(_mapping(status.get('live_services')).get('inference_requested',
                   _mapping(status.get('inference')).get('enabled', True)) or
                   _mapping(status.get('live_services')).get('preview_requested',
                   _mapping(status.get('inference')).get('preview_enabled', True)))
    timestamp_ns = _number(performance.get('host_monotonic_ns'))
    timestamp = timestamp_ns / 1e9 if timestamp_ns is not None else None
    # A completed worker must not continue to appear live during capture.
    if live.get('state') != 'running' and active:
        timestamp = None
    summaries, groups = [], []
    for index in range(count):
        stream = _mapping(by_id.get(index))
        available = stream.get('available') is True
        state = _state(available, timestamp, now, active) if enabled else 'disabled'
        queue = _mapping(stream.get('queue')) if available else {}
        peak, capacity = _count(queue.get('max_observed_buffers')), _count(queue.get('capacity'))
        overruns = _count(queue.get('overrun_events'))
        peak_text = f'{peak if peak is not None else "—"} / {capacity if capacity is not None else "—"}'
        overrun_text = str(overruns) if overruns is not None else '—'
        suffix = '' if state == 'live' else f' · {state}'
        summaries.append(f'Cam {index + 1}: peak {peak_text} · overruns {overrun_text}{suffix}'
                         if enabled else f'Cam {index + 1}: live processing off')
        values = [PerformanceValue('Live input peak', peak_text, state,
                      'Observed peak buffers / capacity since this worker started. '
                      'Sampled occupancy can miss brief peaks.'),
                  PerformanceValue('Queue overruns', overrun_text, state,
                      'Cumulative queue saturation events, not a count of lost frames.', bool(overruns))]
        for key, label in (('queue_wait', 'Queue wait'), ('conversion', 'Conversion'),
                           ('mux_wait', 'Mux wait'), ('ingress_to_mux', 'Input → mux'),
                           ('inference_and_pose', 'Inference + pose'),
                           ('tracking_and_observation', 'Tracking + observation')):
            data = _mapping(_mapping(stream.get('latency')).get(key)) if available else {}
            samples = _count(data.get('samples'))
            total, maximum = _number(data.get('sum_ns')), _number(data.get('max_ns'))
            mean_ms = total / samples / 1e6 if samples and total is not None else None
            max_ms = maximum / 1e6 if samples and maximum is not None else None
            values.append(PerformanceValue(label,
                f'{_shown(mean_ms)} / {_shown(max_ms)} ms',
                state if mean_ms is not None else 'disabled' if not enabled else 'unavailable',
                'Cumulative mean / maximum since worker startup, including shutdown. '
                'Includes scheduling, callbacks and backpressure; not exclusive GPU time. '
                'Stages overlap and should not be added to estimate frame rate.'))
        counters = _mapping(stream.get('counters')) if available else {}
        skipped = _count(counters.get('probe_skipped'))
        values.append(PerformanceValue('Timing probes skipped', str(skipped) if skipped is not None else '—',
                      state, 'Diagnostic readings skipped to avoid blocking processing. '
                      'These are not dropped frames or missing capture timestamps.'))
        groups.append(PerformanceGroup(f'Camera {index + 1} · stage timings: mean / max', tuple(values)))

    memory = _mapping(performance.get('memory'))
    memory_ns = _number(memory.get('host_monotonic_ns'))
    memory_time = memory_ns / 1e9 if memory_ns is not None and live.get('state') == 'running' else None
    vmstat = _mapping(memory.get('vmstat'))
    page_mib = os.sysconf('SC_PAGE_SIZE') / 1024 ** 2
    values = []
    system = _last_complete_csv_row(artifact_path(run_path, 'diagnostics/system.csv'))
    used, total = _number(system.get('swap_used_mb')), _number(system.get('swap_total_mb'))
    system_ns = _number(system.get('host_monotonic_ns'))
    values.append(PerformanceValue('Swap used / total', f'{_shown(used, digits=0)} / {_shown(total, digits=0)} MiB',
        _state(used is not None and total is not None, system_ns / 1e9 if system_ns is not None else None, now, active),
        'System-wide swap usage. Occupied swap alone does not establish current memory pressure.'))
    for key, label in (('pswpin_pages_per_s', 'Swap in'), ('pswpout_pages_per_s', 'Swap out')):
        rate = _number(vmstat.get(key))
        values.append(PerformanceValue(label, _shown(rate * page_mib if rate is not None else None, ' MiB/s', 2),
            _state(rate is not None, memory_time, now, active),
            'System-wide activity over the latest sample interval; converted using the host page size.'))
    for section, label in (('vmstat', 'System memory reads from storage'),
                           ('process', 'Live worker memory reads from storage')):
        rate = _number(_mapping(memory.get(section)).get('pgmajfault_per_s' if section == 'vmstat' else 'majflt_per_s'))
        values.append(PerformanceValue(label, _shown(rate, ' /s'), _state(rate is not None, memory_time, now, active),
            'Major page faults per second: memory pages that required storage reads. '
            'These can involve files as well as swap. This is normal memory management, '
            'not a hardware error or a count of lost frames.'))
    psi = _mapping(_mapping(memory.get('memory_psi')).get('some'))
    pressure = _number(psi.get('stall_pct'))
    values.append(PerformanceValue('Memory pressure', _shown(pressure, '%'),
        _state(pressure is not None, memory_time, now, active),
        'System-wide PSI some-stall percentage during the latest interval. '
        '— means the kernel or sample did not provide this measurement.'))
    groups.append(PerformanceGroup('System memory · latest sample', tuple(values)))
    return PerformancePresentation('   ·   '.join(summaries), tuple(groups))
