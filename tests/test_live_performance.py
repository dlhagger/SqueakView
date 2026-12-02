"""Live diagnostics remain optional, bounded and honest about missing samples."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from squeakview.apps.inference.live_performance import LivePerformanceRecorder
from squeakview.tools.live_performance import analyze, format_report


def native_snapshot(overruns=0):
    return {'schema_version': 1, 'stream_id': 0, 'available': True,
            'queue': {'capacity': 32, 'leaky': 2, 'max_observed_buffers': 32,
                      'overrun_events': overruns},
            'counters': {'probe_skipped': 0, 'ring_evictions': 0},
            'latency': {'queue_wait': {'samples': 10, 'sum_ns': 100000000,
                'max_ns': 20000000, 'histogram_upper_bounds_ns': [1000000, 20000000],
                'histogram_counts': [1, 9, 0]}}}


class LivePerformanceTests(unittest.TestCase):
    def test_history_retains_final_native_snapshot_after_worker_drains(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recorder = LivePerformanceRecorder(root / 'diagnostics', 1)
            element = SimpleNamespace(get=lambda _: json.dumps(native_snapshot(2)))
            pipeline = {'live_metrics0': element}
            for state in ('running', 'completed'):
                snapshot = recorder.sample(pipeline, state)
                recorder.record(snapshot)
            recorder.close()
            self.assertIsNone(recorder.error)
            report = analyze(root)
            self.assertEqual(report['samples'], 2)
            self.assertEqual(report['streams']['0']['queue']['overrun_events'], 2)
            timing = report['streams']['0']['latency_summary_ms']['queue_wait']
            self.assertEqual(timing, {'samples': 10, 'mean': 10, 'max': 20, 'p95_upper_bound': 20})
            self.assertEqual(len(report['events']), 1)
            self.assertIn('overruns 2', format_report(report))
            self.assertIn('not an exact count', format_report(report))

    def test_missing_or_bad_native_measurement_does_not_abort_processing(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = LivePerformanceRecorder(Path(directory), 1)
            try:
                for raw in ('bad', '[]', '{"schema_version":1,"stream_id":0,"value":NaN}',
                            json.dumps({'schema_version': 1, 'stream_id': 3}), 'x' * 65537):
                    sample = recorder.sample({'live_metrics0': SimpleNamespace(get=lambda _, value=raw: value)}, 'running')
                    self.assertFalse(sample['streams'][0]['available'])
                self.assertFalse(recorder.sample(None, 'initializing')['streams'][0]['available'])
            finally:
                recorder.close()

    def test_writer_failure_is_reported_without_breaking_measurement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'live_performance.jsonl').write_text('keep existing history')
            recorder = LivePerformanceRecorder(root, 1)
            recorder._thread.join(timeout=2)
            sample = recorder.sample(None, 'running')
            recorder.record(sample)
            recorder.close()
            self.assertIn('history unavailable', sample['history_error'])
            self.assertEqual((root / 'live_performance.jsonl').read_text(), 'keep existing history')

    def test_report_supports_old_runs_and_concurrently_incomplete_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertIn('no live-performance history', analyze(root)['unavailable'])
            (root / 'diagnostics').mkdir()
            good = {'schema_version': 1, 'host_unix_ns': 1, 'streams': [native_snapshot()],
                    'memory': {'vmstat': {'status': 'available', 'pswpin_pages_per_s': 0},
                               'memory_psi': {'status': 'unavailable'}}}
            (root / 'diagnostics/live_performance.jsonl').write_text(json.dumps(good) + '\n{"partial":')
            report = analyze(root)
            self.assertTrue(report['partial_tail'])
            self.assertEqual(report['memory_peaks']['pswpin_pages_per_s'], 0)
            self.assertNotIn('memory_full_stall_pct', report['memory_peaks'])
            self.assertEqual(report['memory_availability']['memory_psi'], 'unavailable')
