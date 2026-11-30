import json
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from squeakview.apps.inference.live_progress import initialize_mailbox, mailbox_occupancy, LIVE_HEADER_CAPACITY
from squeakview.apps.inference.queue_telemetry import sample_live_queues
from squeakview.apps.operator.gui.queue_presentation import scan_queues


class QueueTelemetryTests(unittest.TestCase):
    def test_handoff_counts_unread_retained_slots_and_tolerates_old_reader(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'live'
            with path.open('w+b') as handle:
                initialize_mailbox(handle, 4)
                self.assertEqual(mailbox_occupancy(path), {'current': None, 'capacity': 4})
                handle.seek(32)
                stride = struct.unpack('=Q', handle.read(8))[0]
                # Reader has consumed through 7, retained slots contain 6..9.
                handle.seek(40)
                handle.write(struct.pack('=2Q', 7, 1))
                for slot, sequence in enumerate((6, 7, 8, 9)):
                    handle.seek(LIVE_HEADER_CAPACITY + stride * slot)
                    handle.write(struct.pack('=Q', sequence))
                handle.flush()
                self.assertEqual(mailbox_occupancy(path), {'current': 2, 'capacity': 4})
                handle.seek(16)
                handle.write(struct.pack('=Q', 1))
                handle.flush()
                self.assertIsNone(mailbox_occupancy(path)['current'])
            path.write_bytes(b'bad')
            self.assertIsNone(mailbox_occupancy(path)['current'])
            path.unlink()
            self.assertIsNone(mailbox_occupancy(path)['current'])

    def test_worker_samples_actual_properties_and_contains_missing_element(self):
        config = SimpleNamespace(num_cameras=2, live_mailboxes=(), preview_sockets=('socket',))
        class Element:
            def get(self, name):
                return {'current-level-buffers': 3, 'max-size-buffers': 32}[name]
        pipeline = {'infer_queue0': Element()}
        samples = sample_live_queues(pipeline, config)
        self.assertEqual(samples[0]['live_input']['current'], 3)
        self.assertEqual(samples[0]['live_input']['capacity'], 32)
        self.assertIsNone(samples[0]['preview']['current'])
        self.assertIsNone(samples[1]['live_input']['current'])
        self.assertFalse(samples[1]['preview']['enabled'])

    def test_multicamera_capacity_freshness_disabled_and_encoder_are_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            diagnostics = root / 'diagnostics'
            diagnostics.mkdir()
            (root / 'run_status.json').write_text(json.dumps({
                'capture': {'num_cameras': 2},
                'recording': {'record_queue_capacity_frames': 120, 'source_transport_buffer_count': 64,
                              'backpressure_warning_frames': 30},
                'inference': {'enabled': True, 'preview_enabled': True}}))
            (diagnostics / 'camera.csv').write_text('host_monotonic_ns,stream_output_buffers\n100000000000,2\n')
            (diagnostics / 'camera_runtime.json').write_text(json.dumps({'cameras': [{'configured_stream_buffer_count': 72}]}))
            (diagnostics / 'recording.csv').write_text('host_monotonic_ns,waiting_for_record_admission,encoder_in_flight\n100000000000,5,8\n101000000000,')
            (diagnostics / 'live_status.json').write_text(json.dumps({
                'state': 'running', 'heartbeat_monotonic': 100,
                'queues': [{'handoff': {'current': 1, 'capacity': 4},
                            'live_input': {'current': 2, 'capacity': 32},
                            'preview': {'current': 0, 'capacity': 1}}]}))
            display = {'current': 1, 'capacity': 2, 'received_monotonic': 100}
            rows = scan_queues(root, now=101, display_sample=display)
            first = {g.key: g for g in rows[0]}
            self.assertEqual(first['camera'].text, '2 / 72')
            self.assertEqual(first['record'].text, '5 / 120')
            self.assertEqual(first['handoff'].text, '1 / 4')
            self.assertEqual(first['live_input'].text, '2 / 32')
            self.assertEqual(first['preview'].text, '0 / 1')
            self.assertEqual(first['display'].text, '1 / 2')
            self.assertEqual(first['encoder'].text, '8 in flight')
            self.assertEqual(rows[1][0].text, '— / 64')
            self.assertEqual(rows[1][5].text, 'Off')
            stale = scan_queues(root, now=110, display_sample=display)
            self.assertTrue(all(g.state == 'stale' for g in stale[0]))
            stopped = scan_queues(root, now=101, active=False)
            self.assertEqual(stopped[0][0].state, 'stopped')
            stale = scan_queues(root, now=110, display_sample=display)[0]
            self.assertTrue(all(g.state == 'stale' for g in stale))
            stopped = scan_queues(root, now=110, active=False)[0]
            self.assertTrue(all(g.state == 'stopped' for g in stopped))
            self.assertEqual(rows[1][0].state, 'unavailable')
            self.assertEqual(rows[1][5].state, 'disabled')
            (root / 'run_status.json').write_text(json.dumps({'inference': {'enabled': False, 'preview_enabled': False}}))
            off = scan_queues(root, now=101)[0]
            self.assertTrue(all(g.state == 'disabled' for g in off[2:6]))

    def test_renderer_samples_are_reset_and_old_process_output_is_ignored(self):
        from PySide6 import QtWidgets
        from squeakview.apps.operator.gui.ipc_preview import IpcPreviewController
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        controller = IpcPreviewController(lambda _: None)
        process = mock.Mock()
        process.readAllStandardOutput.return_value = b'{"event":"queue","current":1,"capacity":2}\n'
        controller._process = process
        controller._read_output(process)
        self.assertEqual(controller.queue_sample['current'], 1)
        self.assertIn('received_monotonic', controller.queue_sample)
        controller._process = None
        controller.stop()
        self.assertEqual(controller.queue_sample, {})
        controller._read_output(process)
        self.assertEqual(controller.queue_sample, {})
        controller.deleteLater()
        app.processEvents()


class QueuePanelTests(unittest.TestCase):
    def test_rows_remain_readable_and_accessible_when_camera_count_changes(self):
        from PySide6 import QtWidgets
        from squeakview.apps.operator.gui.queue_status import QueueStatusPanel
        from squeakview.apps.operator.gui.queue_presentation import QueueGauge
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        panel = QueueStatusPanel()
        row = tuple(QueueGauge(key, label, current, capacity, 'live') for key, label, current, capacity in (
            ('camera', 'Camera', 0, 64), ('record', 'Record backlog', 3, 120),
            ('handoff', 'Live handoff', 1, 4), ('live_input', 'Live input', 2, 32),
            ('preview', 'Preview out', 0, 1), ('display', 'Display', 0, 2),
            ('encoder', 'Encoder', 8, None)))
        panel.set_rows((row, row))
        panel.resize(1000, 130)
        panel.show()
        app.processEvents()
        self.assertLessEqual(panel.minimumSizeHint().width(), 1000)
        self.assertEqual(len(panel._cells), 2)
        self.assertEqual(panel._cells[1][1][1].accessibleName(), 'Record backlog: 3 / 120')
        panel.set_rows((row,))
        self.assertEqual(len(panel._cells), 1)
        panel.close()
        panel.deleteLater()
        app.processEvents()
