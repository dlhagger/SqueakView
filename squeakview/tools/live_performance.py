"""Summarize optional live-stage timing, queue saturation and memory pressure."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

from squeakview.common.run_layout import artifact_path, open_artifact

MAX_LINE_BYTES = 1 << 20


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _p95_ms(latency):
    samples = latency.get('samples', 0)
    bounds, counts = latency.get('histogram_upper_bounds_ns', []), latency.get('histogram_counts', [])
    if not samples or len(counts) not in {len(bounds), len(bounds) + 1}:
        return None
    total = 0
    for index, count in enumerate(counts):
        total += count
        if total >= samples * .95:
            return bounds[index] / 1e6 if index < len(bounds) else None
    return None


def analyze(run_dir: Path):
    path = artifact_path(Path(run_dir), 'diagnostics/live_performance.jsonl')
    report = {'schema_version': 1, 'run_dir': str(run_dir), 'samples': 0,
              'streams': {}, 'memory_peaks': {}, 'memory_availability': {}, 'native_errors': {}, 'events': [], 'history_dropped': 0,
              'history_errors': [], 'partial_tail': False,
              'notes': [
                  'Overruns are queue saturation events, not an exact count of discarded frames.',
                  'Stage timings include scheduling and backpressure; they do not prove exclusive GPU execution time.',
                  'Queue peak is observed, not a continuous occupancy trace; cumulative overruns retain brief saturation.',
                  'Swap rates and PSI are system-wide; process major faults belong to the live worker.',
                  'Major faults can involve file-backed data as well as swap.',
                  'Stage count differences while active can include in-flight frames; use final counters and inference_coverage for loss accounting.',
                  'P95 is a histogram upper bound; missing measurements are unavailable, not zero.',
                  'Cumulative timings and memory peaks include startup/shutdown; event state identifies the sampled phase.',
                  'Saturation events are localized to a sampling interval, not an exact instant.',
                  'Correlation gaps are measurement gaps (possibly several per frame), not dropped-frame counts.',
                  'Use inference_coverage alongside this report for steady-state frame-loss accounting.',
              ]}
    previous_overruns = {}
    previous_native = {}
    try:
        handle = open_artifact(path, 'rt')
    except FileNotFoundError:
        report['unavailable'] = 'This run has no live-performance history; earlier runs cannot be measured retroactively.'
        return report
    with handle:
        while True:
            line = handle.readline(MAX_LINE_BYTES + 1)
            if not line:
                break
            if len(line.encode('utf-8')) > MAX_LINE_BYTES:
                raise ValueError('oversized live-performance history row')
            if not line.endswith('\n'):
                report['partial_tail'] = True
                break
            sample = json.loads(line)
            if not isinstance(sample, dict) or sample.get('schema_version') != 1:
                raise ValueError('invalid live-performance history schema')
            report['samples'] += 1
            report['history_dropped'] = max(report['history_dropped'], sample.get('history_dropped', 0))
            if sample.get('history_error') and sample['history_error'] not in report['history_errors']:
                report['history_errors'].append(sample['history_error'])
            memory = sample.get('memory') or {}
            vm = memory.get('vmstat') or {}
            psi = memory.get('memory_psi') or {}
            process = memory.get('process') or {}
            report['memory_availability'] = {key: (memory.get(key) or {}).get('status', 'unavailable')
                                             for key in ('vmstat', 'memory_psi', 'process')}
            values = {k: vm.get(k) for k in ('pswpin_pages_per_s', 'pswpout_pages_per_s', 'pgmajfault_per_s')}
            values.update(memory_some_stall_pct=(psi.get('some') or {}).get('stall_pct'),
                          memory_full_stall_pct=(psi.get('full') or {}).get('stall_pct'),
                          live_process_majflt_per_s=process.get('majflt_per_s'))
            for key, value in values.items():
                if _number(value):
                    report['memory_peaks'][key] = max(report['memory_peaks'].get(key, value), value)
            for stream in sample.get('streams') or []:
                index = str(stream.get('stream_id'))
                # Preserve the last available cumulative snapshot, including after NULL.
                if stream.get('available'):
                    report['native_errors'].pop(index, None)
                    summary = dict(stream)
                    summary['last_sample_host_unix_ns'] = sample.get('host_unix_ns')
                    summary['latency_summary_ms'] = {}
                    for stage, latency in stream.get('latency', {}).items():
                        count = latency.get('samples', 0)
                        summary['latency_summary_ms'][stage] = {
                            'samples': count,
                            'mean': latency.get('sum_ns', 0) / count / 1e6 if count else None,
                            'max': latency.get('max_ns', 0) / 1e6 if count else None,
                            'p95_upper_bound': _p95_ms(latency),
                        }
                    report['streams'][index] = summary
                    overruns = (stream.get('queue') or {}).get('overrun_events')
                    before = previous_overruns.get(index, 0)
                    if _number(overruns):
                        if overruns > before and len(report['events']) < 100:
                            prior = previous_native.get(index) or {}
                            prior_counts = prior.get('counters') or {}
                            counts = stream.get('counters') or {}
                            deltas = {key: value - prior_counts[key] for key, value in counts.items()
                                      if _number(value) and _number(prior_counts.get(key)) and value >= prior_counts[key]}
                            report['events'].append({'stream_id': stream.get('stream_id'),
                                'interval_start_host_unix_ns': prior.get('host_unix_ns'),
                                'stage_count_deltas': deltas,
                                'host_unix_ns': sample.get('host_unix_ns'),
                                'new_overrun_events': overruns - before, 'state': sample.get('state', 'unknown'),
                                'memory_at_sample': memory})
                        previous_overruns[index] = overruns
                    previous_native[index] = {**stream, "host_unix_ns": sample.get("host_unix_ns")}
                else:
                    report['native_errors'][index] = stream.get('error') or 'native sample unavailable'
                    if index not in report['streams']:
                        report['streams'][index] = stream
    if not report['samples']:
        report['unavailable'] = 'Live-performance history has no complete samples yet.'
    return report


def _fmt(value):
    return f'{value:.2f}' if _number(value) else 'unavailable'


def format_report(report):
    lines = [f"Live performance: {report['run_dir']}"]
    if report.get('unavailable'):
        return '\n'.join([*lines, report['unavailable']])
    lines.append(f"History: {report['samples']} samples; {report['history_dropped']} diagnostic samples dropped")
    for index, stream in report['streams'].items():
        lines.append(f'Camera {int(index) + 1}:')
        if not stream.get('available'):
            lines.append('  Native stage measurements unavailable: ' + str(stream.get('error')))
            continue
        queue = stream.get('queue') or {}
        policy = {0: 'non-leaky', 1: 'drop incoming frames', 2: 'drop oldest queued frames'}.get(queue.get('leaky'), 'unavailable')
        lines.append(f"  Live queue: capacity {queue.get('capacity', 'unavailable')}; policy {policy}; "
                     f"observed peak {queue.get('max_observed_buffers', 'unavailable')}; overruns {queue.get('overrun_events', 'unavailable')}")
        for stage, timing in stream.get('latency_summary_ms', {}).items():
            lines.append(f"  {stage}: mean {_fmt(timing['mean'])} ms; P95 bound {_fmt(timing['p95_upper_bound'])} ms; max {_fmt(timing['max'])} ms ({timing['samples']} samples)")
        counters = stream.get('counters') or {}
        stages = stream.get('stages_available') or {}
        lines.append('  Frames by boundary: ' + ', '.join(
            f"{stage}={counters.get(stage, 'unavailable') if stages.get(stage, True) else 'unavailable'}"
            for stage in ('queue_sink', 'queue_src', 'convert_src', 'mux_src', 'infer_src', 'tracker_src')))
        missing = sum((counters.get('correlation_missing_by_stage') or {}).values())
        lines.append(f"  Correlation gaps: {missing}; unknown PTS: {counters.get('unknown_pts', 'unavailable')}; missing batch metadata: {counters.get('missing_batch_meta', 'unavailable')}")
        lines.append(f"  Measurement probes skipped: {counters.get('probe_skipped', 'unavailable')}; ring evictions: {counters.get('ring_evictions', 'unavailable')}")
    for index, error in report['native_errors'].items():
        lines.append(f'  Camera {int(index) + 1}: latest native sample unavailable ({error}); any shown counters are the last available sample.')
    lines.append('Memory-pressure peaks (not a cause attribution):')
    lines.append('  Sources: ' + ', '.join(f"{key}={value}" for key, value in report['memory_availability'].items()))
    for key in ('pswpin_pages_per_s', 'pswpout_pages_per_s', 'pgmajfault_per_s',
                'memory_some_stall_pct', 'memory_full_stall_pct', 'live_process_majflt_per_s'):
        lines.append(f"  {key}: {_fmt(report['memory_peaks'].get(key))}")
    for event in report['events']:
        timestamp = event.get('host_unix_ns')
        when = datetime.fromtimestamp(timestamp / 1e9).astimezone().isoformat(timespec='seconds') if _number(timestamp) else 'unknown time'
        lines.append(f"  Saturation observed by {when}: camera {event['stream_id'] + 1}, +{event['new_overrun_events']} overrun events ({event['state']})")
    lines.extend(f'Warning: {error}' for error in report['history_errors'])
    if report['partial_tail']:
        lines.append('A partial final history row was skipped (run may still be active).')
    lines.extend(report['notes'])
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--json', action='store_true', help='emit the structured report')
    args = parser.parse_args()
    report = analyze(args.run_dir)
    print(json.dumps(report, indent=2) if args.json else format_report(report))


if __name__ == '__main__':
    main()
