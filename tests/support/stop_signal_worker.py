"""Subprocess-only signal regressions; never construct a camera/controller graph."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import tempfile
import threading
from types import SimpleNamespace
from unittest import mock

from squeakview.common.stop_signal import StopSignal


def exercise_flag(signum):
    event = threading.Event()
    flag = StopSignal()
    signal.signal(signum, flag)
    # Re-entering Event.set() or a logging lock here would hang this process.
    with event._cond:
        for _ in range(64):
            signal.raise_signal(signum)
    assert flag.signum == signum
    assert flag.wait(event, 0.01)
    assert not event.is_set(), 'handler must only record intent'
    flag = StopSignal()
    signal.signal(signum, flag)
    original_wait = event.wait
    def interrupted_wait(timeout):
        with event._cond:
            signal.raise_signal(signum)
        return original_wait(0)
    event.wait = interrupted_wait
    assert flag.wait(event, 0.01), 'signal arriving during wait was lost'
    print(json.dumps({'passed': True, 'kind': 'flag'}))


def exercise_capture(signum, timing):
    from squeakview.apps.inference import service_maker_runner as runner
    from squeakview.common import run_context

    native_ended = threading.Event()
    log_lock = threading.Lock()
    logs = []
    telemetry_callbacks = {}
    def telemetry_factory(path, **kwargs):
        telemetry_callbacks.update(kwargs)
        return SimpleNamespace(start=lambda: True, stop=lambda: None,
                               path=path, sample_count=0, last_error=None)
    def emit(message):
        with log_lock:
            logs.append(message)

    with tempfile.TemporaryDirectory() as directory:
        app = runner.ServiceMakerApp(
            runner.InferenceConfig(run_dir=Path(directory), enable_infer=False),
            system_telemetry_factory=telemetry_factory,
        )
        def interrupt_with_locks_held():
            with app._stop_event._cond, log_lock:
                signal.raise_signal(signum)
                signal.raise_signal(signum)
                assert app._stop_signal.requested
                assert telemetry_callbacks['shutdown_requested'](), 'pending signal must mark telemetry shutdown expected'

        class NativePipeline:
            closure_confirmed = False
            def start(self, callback):
                return self
            def stop(self):
                # Another stop while teardown owns Python locks must be harmless.
                interrupt_with_locks_held()
                native_ended.set()
            def wait(self):
                assert native_ended.wait(3), 'normal lifecycle failed to request EOS'
                self.closure_confirmed = True

        def build():
            app.pipeline = NativePipeline()
            if timing == 'startup':
                interrupt_with_locks_held()
            return app.pipeline
        app.build = build
        app._prewarm_cuda = lambda: None
        original_wait = app._stop_event.wait
        interrupted = False
        def event_wait(timeout=None):
            nonlocal interrupted
            if (timing == 'wait' and not interrupted and
                    threading.current_thread() is threading.main_thread()):
                interrupted = True
                interrupt_with_locks_held()
                return original_wait(0)
            return original_wait(timeout)
        app._stop_event.wait = event_wait
        live = SimpleNamespace(prepare=lambda: (), start=lambda: None,
                               request_stop=lambda: None, close=lambda: None)
        with (mock.patch.object(runner, 'ServiceMakerApp', return_value=app),
              mock.patch.object(runner, 'install_crash_diagnostics'),
              mock.patch.object(runner, '_safe_print', side_effect=emit),
              mock.patch('squeakview.apps.inference.optional_live.OptionalLiveSession', return_value=live)):
            code = runner.run(app.config)
        assert code == 0, (code, logs)
        assert app._explicit_stop_requested
        assert app._stop_event.is_set()
        assert not app._force_process_exit
        receipt = json.loads((Path(directory) / 'capture_closure.json').read_text())
        assert receipt['pipeline_drained'] and receipt['explicit_stop']
        status = run_context.read_json(Path(directory) / 'run_status.json')
        assert status['capture_exit_code'] == 0 and not status['capture_close_errors']
        assert any('[SIG]' in message for message in logs), logs
        assert any('capture pipeline stop' in message for message in logs), logs
        if timing == 'wait':
            assert interrupted, 'test did not interrupt the real lifecycle event wait'
        print(json.dumps({'passed': True, 'kind': 'capture', 'timing': timing,
                          'closure_confirmed': True, 'capture_exit_code': code}))


def exercise_offline(signum):
    from squeakview.apps.inference import offline

    app = object.__new__(offline.OfflineInferenceApp)
    app.stop_event = threading.Event()
    app.stop_signal = StopSignal()
    app.exit_code = 0
    app.eos_received = False
    app.audit = SimpleNamespace(count=0)
    app._write_manifest = mock.Mock()
    app.observations = mock.Mock()
    app.ledger = mock.Mock()
    ended = threading.Event()
    pipeline = mock.Mock()
    pipeline.wait.side_effect = lambda: ended.wait(3)
    def stop_pipeline():
        with app.stop_event._cond:
            signal.raise_signal(signum)
        ended.set()
    pipeline.stop.side_effect = stop_pipeline
    app.pipeline = pipeline
    original_wait = app.stop_event.wait
    interrupted = False
    def event_wait(timeout=None):
        nonlocal interrupted
        if not interrupted and threading.current_thread() is threading.main_thread():
            interrupted = True
            with app.stop_event._cond:
                signal.raise_signal(signum)
            return original_wait(0)
        return original_wait(timeout)
    app.stop_event.wait = event_wait
    with mock.patch.object(offline, 'OfflineInferenceApp', return_value=app):
        code = offline._run_worker(offline.OfflineConfig(Path('/unused-fixture-run')))
    assert interrupted, 'test never interrupted the offline lifecycle wait'
    assert code == 1, 'cancelled replay cannot claim complete inference'
    assert app.stop_event.is_set()
    assert not app._force_process_exit
    pipeline.stop.assert_called_once()
    app.observations.close.assert_called_once()
    app.ledger.close.assert_called_once()
    app._write_manifest.assert_called_with('failed', 'offline replay stopped before decoder EOS')
    print(json.dumps({'passed': True, 'kind': 'offline', 'cancelled': True,
                      'drained': True, 'exit_code': code}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=('flag', 'capture', 'offline'))
    parser.add_argument('signum', type=int)
    parser.add_argument('--timing', choices=('startup', 'wait'), default='wait')
    args = parser.parse_args()
    if args.kind == 'flag':
        exercise_flag(args.signum)
    elif args.kind == 'capture':
        exercise_capture(args.signum, args.timing)
    else:
        exercise_offline(args.signum)


if __name__ == '__main__':
    main()
