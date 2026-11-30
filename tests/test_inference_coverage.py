"""Distinguish transport losses without inferring work from detection rows."""
import csv
import gzip
from pathlib import Path
import tempfile
import unittest

from squeakview.common.run_layout import initialize_layout
from squeakview.tools.inference_coverage import analyze


class InferenceCoverageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.run = Path(temporary.name)
        initialize_layout(self.run)
        self.inference = self.run / '_metadata/inference/frames.csv'
        self.inference.parent.mkdir()
        with (self.run / 'frames.csv').open('w') as handle:
            writer = csv.writer(handle)
            writer.writerow(['stream_id', 'source_sequence_index'])
            writer.writerows((0, index) for index in range(111))

    def ledger(self, rows, instrumented=True):
        with self.inference.open('w') as handle:
            writer = csv.writer(handle)
            header = ['stream_id', 'source_sequence_index']
            if instrumented:
                header += ['live_publication_sequence', 'live_read_sequence',
                           'live_read_monotonic_ns', 'observer_monotonic_ns']
            writer.writerow(header)
            writer.writerows(([0, *row, 100, 200] if instrumented else [0, row[0]]) for row in rows)

    def test_each_handoff_loss_is_attributed_and_edges_are_excluded(self):
        self.ledger([(100, 90, 40), (102, 91, 41), (105, 94, 42), (108, 97, 45)])
        result = analyze(self.run)['streams'][0]
        self.assertEqual(result['publication_failures'], 1)
        self.assertEqual(result['mailbox_replacements'], 2)
        self.assertEqual(result['reader_to_mux_skips'], 2)
        self.assertEqual(result['mid_run_missing'], 5)
        self.assertEqual(result['recorded_frames'], dict(total=111, startup=100, shutdown=2, steady=9))
        self.assertEqual(result['mux_frames'], 4)
        self.assertEqual(result['read_to_mux_latency_ns_sum'], 400)
        self.assertEqual(result['unattributed'], 0)
        # There is deliberately no detections.csv in this fixture.

    def test_old_run_keeps_skips_unattributed(self):
        self.ledger([(100,), (102,), (108,)], instrumented=False)
        result = analyze(self.run)['streams'][0]
        self.assertEqual(result['mid_run_missing'], 6)
        self.assertEqual(result['unattributed'], 6)
        self.assertEqual(result['publication_failures'], 0)
        self.assertEqual(result['mailbox_replacements'], 0)

    def test_compressed_diagnostic_ledger_is_supported(self):
        self.ledger([(100, 90, 40), (101, 91, 41)])
        compressed = self.inference.with_suffix('.csv.gz')
        with gzip.open(compressed, 'wb') as handle:
            handle.write(self.inference.read_bytes())
        self.inference.unlink()
        self.assertEqual(analyze(self.run)['streams'][0]['mux_frames'], 2)

    def test_inconsistent_handoff_counters_do_not_produce_false_attribution(self):
        self.ledger([(100, 90, 40), (101, 94, 41)])
        with self.assertRaisesRegex(ValueError, 'inconsistent handoff'):
            analyze(self.run)

    def test_duplicate_inference_rows_are_not_counted_as_extra_coverage(self):
        self.ledger([(100,), (100,)], instrumented=False)
        with self.assertRaisesRegex(ValueError, 'non-increasing'):
            analyze(self.run)

    def test_stream_without_inference_is_explicitly_reported(self):
        self.ledger([], instrumented=False)
        result = analyze(self.run)
        self.assertEqual(result['streams'], {})
        self.assertEqual(result['recording_streams_without_mux_frames'], [0])
