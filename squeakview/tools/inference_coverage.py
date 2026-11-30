"""Read-only accounting of live inference coverage and handoff losses."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from squeakview.common.run_layout import artifact_path, open_artifact


def _json(path):
    if not path.is_file():
        return None
    with open_artifact(path, 'rt') as handle:
        # Diagnostic snapshots are small; do not load an arbitrary artifact.
        text = handle.read(65537)
    if len(text) > 65536:
        raise ValueError(f'diagnostic snapshot too large: {path}')
    return json.loads(text)


def analyze(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    streams = {}
    previous = {}
    samples = []
    path = artifact_path(run_dir, 'inference/frames.csv')
    with open_artifact(path, 'rt') as handle:
        for row in csv.DictReader(handle):
            stream = int(row['stream_id'])
            source = int(row['source_sequence_index'])
            counters = tuple(int(row[name]) if row.get(name) else None for name in (
                'live_publication_sequence', 'live_read_sequence'))
            if source < 0 or any(value is not None and value < 1 for value in counters):
                raise ValueError(f'invalid frame identity on stream {stream}')
            result = streams.setdefault(stream, {
                'mux_frames': 0, 'first_source_sequence': source, 'last_source_sequence': source,
                'mid_run_missing': 0, 'publication_failures': 0, 'mailbox_replacements': 0,
                'reader_to_mux_skips': 0, 'unattributed': 0,
                'read_to_mux_latency_samples': 0, 'read_to_mux_latency_ns_sum': 0,
                'read_to_mux_latency_ns_max': 0,
            })
            if stream in previous:
                before, pub, read = previous[stream]
                delta = source - before
                if delta <= 0:
                    raise ValueError(f'non-increasing source identity on stream {stream}')
                missing = delta - 1
                result['mid_run_missing'] += missing
                attribution = None
                if None not in (pub, read, *counters):
                    published = counters[0] - pub
                    consumed = counters[1] - read
                    if not delta >= published >= consumed >= 1:
                        raise ValueError(f'inconsistent handoff counters on stream {stream}')
                    attribution = dict(publication_failures=delta-published,
                                       mailbox_replacements=published-consumed,
                                       reader_to_mux_skips=consumed-1)
                    for name, value in attribution.items():
                        result[name] += value
                else:
                    result['unattributed'] += missing
                if missing and len(samples) < 100:
                    samples.append(dict(stream_id=stream, after=before, before=source,
                                        missing=missing, attribution=attribution))
            previous[stream] = (source, *counters)
            result['last_source_sequence'] = source
            result['mux_frames'] += 1
            if row.get('live_read_monotonic_ns') and row.get('observer_monotonic_ns'):
                latency = int(row['observer_monotonic_ns']) - int(row['live_read_monotonic_ns'])
                if latency < 0:
                    raise ValueError('negative read-to-mux latency')
                result['read_to_mux_latency_samples'] += 1
                result['read_to_mux_latency_ns_sum'] += latency
                result['read_to_mux_latency_ns_max'] = max(result['read_to_mux_latency_ns_max'], latency)
    recorded = {}
    recorded_previous = {}
    with open_artifact(artifact_path(run_dir, 'frames.csv'), 'rt') as handle:
        for row in csv.DictReader(handle):
            stream = int(row['stream_id'])
            source = int(row['source_sequence_index'])
            if source < 0 or source <= recorded_previous.get(stream, -1):
                raise ValueError(f'non-increasing canonical identity on stream {stream}')
            recorded_previous[stream] = source
            counts = recorded.setdefault(stream, {'total': 0, 'startup': 0, 'shutdown': 0, 'steady': 0})
            counts['total'] += 1
            if stream in streams:
                result = streams[stream]
                phase = ('startup' if source < result['first_source_sequence'] else
                         'shutdown' if source > result['last_source_sequence'] else 'steady')
                counts[phase] += 1
    live_status = _json(artifact_path(run_dir, 'diagnostics/live_status.json'))
    for stream, result in streams.items():
        counts = recorded.get(stream, {})
        expected = counts.get('steady', 0)
        if expected != result['mux_frames'] + result['mid_run_missing']:
            raise ValueError(f'canonical and inference ledgers disagree on stream {stream}')
        result['recorded_frames'] = counts
        result['mid_run_mux_coverage_percent'] = 100 * result['mux_frames'] / expected if expected else None
        result['publisher_snapshot'] = _json(artifact_path(run_dir, f'capture_health_cam{stream}.json'))
        completed = live_status.get('inference_frames_completed') if isinstance(live_status, dict) else None
        result['inference_output_frames'] = (completed[stream] if isinstance(completed, list)
                                             and 0 <= stream < len(completed) else None)
        count = result['read_to_mux_latency_samples']
        result['read_to_mux_latency_mean_ms'] = result['read_to_mux_latency_ns_sum'] / count / 1e6 if count else None
    return {
        'schema_version': 1, 'run_dir': str(run_dir.resolve()), 'streams': streams,
        'recording_streams_without_mux_frames': sorted(set(recorded)-set(streams)),
        'gap_samples': samples,
        'live_status': live_status,
        'notes': [
            'Coverage uses the mux frame ledger, including frames with no detections.',
            'Startup/shutdown are outside the first/last mux-frame window, not a guarantee that the worker was ready throughout.',
            'reader_to_mux_skips includes the inference queue, conversion and mux; it is not an exact queue-overflow counter.',
            'Publisher snapshots are cumulative, may include startup/shutdown, and need not be simultaneous with live status.',
            'Old runs without handoff counters cannot attribute skips retrospectively.',
            'inference_output_frames counts nvinfer output frames, not detections or preview deliveries; snapshots may be partial unless the worker completed.',
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.run_dir), indent=2))


if __name__ == '__main__':
    main()
