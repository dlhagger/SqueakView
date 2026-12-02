import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from squeakview.apps.operator.backend.contracts import RunRequest
from squeakview.apps.operator.backend.events import RunPhase, RunStateMachine
from squeakview.apps.operator.backend.manager import OperatorBackend
from squeakview.apps.operator.gui.main_window import MainWindow
from tests.test_supervisor_server import _runtime_context


class NewSessionBackendTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.backend = OperatorBackend(mock.Mock(), runtime_context=_runtime_context(self.root))
        self.run = self.root / 'completed-run'
        self.run.mkdir()
        (self.run / 'measurements').write_bytes(b'saved scientific data')
        self.backend.state.run_dir = self.run

    def test_terminal_run_is_detached_without_rewriting_history_or_configuration(self):
        for phase in (RunPhase.FINALIZED, RunPhase.FAILED):
            self.backend.state.run_dir = self.run
            self.backend._state_machine = RunStateMachine(phase)
            self.backend.launch_cfg = RunRequest(mouse_id='BENCHY', fps=30, run_dir=self.run,
                                                 bottles={'mouse_weight_g': 25})
            before = (self.run / 'measurements').read_bytes()
            self.backend.new_session()
            self.assertEqual(self.backend.current_snapshot.phase, RunPhase.IDLE)
            self.assertIsNone(self.backend.current_snapshot.run_dir)
            self.assertEqual(self.backend.runtime_config.mouse_id, 'BENCHY')
            self.assertEqual(self.backend.runtime_config.fps, 30)
            self.assertEqual(self.backend.runtime_config.bottles, {})
            self.assertIsNone(self.backend.runtime_config.run_dir)
            self.assertEqual((self.run / 'measurements').read_bytes(), before)

    def test_active_or_unconfirmed_capture_cannot_be_detached(self):
        for phase in (RunPhase.STARTING, RunPhase.RECORDING, RunPhase.STOPPING, RunPhase.VALIDATING):
            self.backend._state_machine = RunStateMachine(phase)
            with self.assertRaises(RuntimeError):
                self.backend.new_session()
            self.assertEqual(self.backend.state.run_dir, self.run)
        self.backend._state_machine = RunStateMachine(RunPhase.FAILED)
        self.backend._run_finalized = False
        with self.assertRaises(RuntimeError):
            self.backend.new_session()
        self.backend._run_finalized = True
        self.backend.state.inference = mock.Mock(is_running=mock.Mock(return_value=True))
        with self.assertRaises(RuntimeError):
            self.backend.new_session()
        self.assertEqual(self.backend.state.run_dir, self.run)
        self.backend.state.inference = None
        self.backend.state.serial = mock.Mock()
        with self.assertRaises(RuntimeError):
            self.backend.new_session()

    def test_busy_finalizer_is_not_interrupted(self):
        self.backend._finalize_lock.acquire()
        try:
            with self.assertRaisesRegex(RuntimeError, 'finalization'):
                self.backend.new_session()
            self.assertEqual(self.backend.state.run_dir, self.run)
        finally:
            self.backend._finalize_lock.release()


class NewSessionGuiTests(unittest.TestCase):
    def host(self):
        host = mock.Mock()
        host._recording_active = host._start_in_progress = host._stop_in_progress = False
        host.bottle_panel.has_unsaved_measurements.return_value = True
        host._confirm_measurement_close.return_value = False
        return host

    def test_cancel_and_active_run_do_not_clear_form_or_backend(self):
        host = self.host()
        MainWindow._on_new_session(host)
        host.backend.new_session.assert_not_called()
        host.bottle_panel.clear_for_new_session.assert_not_called()
        host._recording_active = True
        host._confirm_measurement_close.return_value = True
        MainWindow._on_new_session(host)
        host.backend.new_session.assert_not_called()

    def test_backend_rejection_preserves_form(self):
        host = self.host()
        host._confirm_measurement_close.return_value = True
        host.backend.new_session.side_effect = RuntimeError('still finalizing')
        with mock.patch('squeakview.apps.operator.gui.main_window.QtWidgets.QMessageBox.warning'):
            MainWindow._on_new_session(host)
        host.bottle_panel.clear_for_new_session.assert_not_called()

    def test_success_retires_old_polls_and_resets_presentation(self):
        host = self.host()
        host._confirm_measurement_close.return_value = True
        MainWindow._on_new_session(host)
        host.backend.new_session.assert_called_once()
        host._bottle_swap_controller.begin_run.assert_called_once()
        host.bottle_panel.clear_for_new_session.assert_called_once()
        host.dashboard.reset_run_data.assert_called_once()
        host._set_run_state.assert_called_once_with('ready')
        host.queue_panel.reset_session.assert_called_once()
        host.run_elapsed_label.setText.assert_called_once_with('00:00:00')
