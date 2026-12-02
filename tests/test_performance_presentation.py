import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from squeakview.apps.operator.gui.performance_presentation import scan_performance


class PerformancePresentationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / 'diagnostics').mkdir()
        self.status = {'capture': {'num_cameras': 2}, 'inference': {'enabled': True}}
        self.live = {'state': 'running', 'performance': {
            'host_monotonic_ns': 100_000_000_000,
            'streams': [self.stream(1, 7, 2), self.stream(0, 12, 0)],
            'memory': {'host_monotonic_ns': 100_000_000_000,
                       'vmstat': {'pswpin_pages_per_s': 0, 'pswpout_pages_per_s': 256,
                                  'pgmajfault_per_s': 3},
                       'process': {'majflt_per_s': 1}, 'memory_psi': {'status': 'unavailable'}}}}
        (self.root / 'diagnostics/system.csv').write_text(
            'host_monotonic_ns,swap_used_mb,swap_total_mb\n100000000000,128,8192\n')

    def stream(self, index, peak, overruns):
        return {'stream_id': index, 'available': True,
                'queue': {'max_observed_buffers': peak, 'capacity': 32, 'overrun_events': overruns},
                'counters': {'probe_skipped': 0},
                'latency': {'inference_and_pose': {'samples': 10, 'sum_ns': 250_000_000,
                                                 'max_ns': 40_000_000}}}

    def scan(self, **kwargs):
        (self.root / 'run_status.json').write_text(json.dumps(self.status))
        (self.root / 'diagnostics/live_status.json').write_text(json.dumps(self.live))
        return scan_performance(self.root, now=kwargs.pop('now', 101), **kwargs)

    def fields(self, presentation, group):
        return {v.label: v for v in presentation.groups[group].values}

    def test_camera_identity_units_real_zero_and_cumulative_timings(self):
        with patch('os.sysconf', return_value=4096):
            result = self.scan()
        self.assertIn('Cam 1: peak 12 / 32 · overruns 0', result.summary)
        self.assertIn('Cam 2: peak 7 / 32 · overruns 2', result.summary)
        self.assertEqual(self.fields(result, 0)['Inference + pose'].text, '25.0 / 40.0 ms')
        self.assertEqual(self.fields(result, 0)['Timing probes skipped'].text, '0')
        self.assertTrue(self.fields(result, 1)['Queue overruns'].warning)
        memory = self.fields(result, 2)
        self.assertEqual(memory['Swap used / total'].text, '128 / 8192 MiB')
        self.assertEqual(memory['Swap in'].text, '0.00 MiB/s')
        self.assertEqual(memory['Swap out'].text, '1.00 MiB/s')
        self.assertEqual(memory['Memory pressure'].state, 'unavailable')
        self.assertEqual(memory['Memory pressure'].text, '—')

    def test_stale_completed_and_disabled_cannot_appear_live(self):
        result = self.scan(now=110)
        self.assertEqual(self.fields(result, 0)['Live input peak'].state, 'stale')
        self.assertEqual(self.fields(result, 2)['Swap out'].state, 'stale')
        self.live['state'] = 'completed'
        result = self.scan()
        self.assertEqual(self.fields(result, 0)['Live input peak'].state, 'stale')
        result = self.scan(active=False)
        self.assertEqual(self.fields(result, 0)['Live input peak'].state, 'stopped')
        self.assertEqual(self.fields(result, 2)['Swap in'].state, 'stopped')
        self.status['inference'] = {'enabled': False, 'preview_enabled': False}
        result = self.scan()
        self.assertTrue(all(v.state == 'disabled' for v in result.groups[0].values))

    def test_missing_and_invalid_values_are_never_fabricated_zeros(self):
        self.live['performance']['streams'][1]['available'] = False
        self.live['performance']['streams'][0]['latency']['inference_and_pose'] = {
            'samples': 0, 'sum_ns': 0, 'max_ns': 0}
        self.live['performance']['memory']['vmstat']['pswpout_pages_per_s'] = float('nan')
        result = self.scan()
        self.assertEqual(self.fields(result, 0)['Queue overruns'].text, '—')
        self.assertEqual(self.fields(result, 0)['Live input peak'].state, 'unavailable')
        self.assertEqual(self.fields(result, 1)['Inference + pose'].text, '— / — ms')
        self.assertEqual(self.fields(result, 2)['Swap out'].text, '—')

    def test_missing_history_is_not_required_and_partial_system_row_is_ignored(self):
        with (self.root / 'diagnostics/system.csv').open('a') as handle:
            handle.write('101000000000,999')
        result = self.scan()
        self.assertEqual(self.fields(result, 2)['Swap used / total'].text, '128 / 8192 MiB')
        self.live = {}
        result = self.scan()
        self.assertEqual(self.fields(result, 0)['Queue overruns'].state, 'unavailable')
        self.assertEqual(self.fields(result, 2)['Swap in'].state, 'unavailable')

    def test_details_toggle_accessibility_and_camera_changes(self):
        from PySide6 import QtWidgets
        from squeakview.apps.operator.gui.queue_status import QueueStatusPanel
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        panel = QueueStatusPanel()
        panel.set_performance(self.scan())
        panel.resize(1100, 400)
        panel.show()
        app.processEvents()
        self.assertTrue(panel.details_body.isHidden())
        panel.details_toggle.click()
        app.processEvents()
        self.assertFalse(panel.details_body.isHidden())
        self.assertEqual(panel.details_toggle.accessibleName(), 'Hide performance details')
        self.assertLessEqual(panel.minimumSizeHint().width(), 1100)
        self.assertTrue(any('Swap out: 1.00 MiB/s' == cell.accessibleName()
                            for cell in panel._performance_cells))
        self.status['capture']['num_cameras'] = 1
        panel.set_performance(self.scan(active=False))
        self.assertEqual(len(panel._performance_cells), 15)
        panel.close()
        panel.deleteLater()
        app.processEvents()
