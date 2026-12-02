"""Exercise real stop signals at the lock boundaries that formerly deadlocked."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import unittest

from squeakview.common.stop_signal import StopSignal

ROOT = Path(__file__).resolve().parents[1]


class StopSignalTests(unittest.TestCase):
    def test_normal_event_still_wakes_the_lifecycle(self):
        event = threading.Event()
        flag = StopSignal()
        self.assertFalse(flag.wait(event, 0))
        event.set()
        self.assertTrue(flag.wait(event, 0))
        self.assertFalse(flag.requested)

    def run_worker(self, kind, signum, timing='wait'):
        process = subprocess.Popen(
            [sys.executable, '-m', 'tests.support.stop_signal_worker', kind,
             str(int(signum)), '--timing', timing],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            start_new_session=True,
        )
        try:
            try:
                stdout, stderr = process.communicate(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                stdout, stderr = process.communicate(timeout=3)
                self.fail(f'{kind} {signum.name} {timing} deadlocked\n{stdout}\n{stderr}')
            self.assertEqual(process.returncode, 0, f'{stdout}\n{stderr}')
            result = json.loads(stdout.strip().splitlines()[-1])
            self.assertTrue(result['passed'])
            return result
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.communicate(timeout=3)

    def test_real_signals_return_while_event_condition_is_held(self):
        for signum in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(signum=signum):
                self.run_worker('flag', signum)

    def test_production_capture_entry_handles_signals_during_startup_and_wait(self):
        for signum in (signal.SIGINT, signal.SIGTERM):
            for timing in ('startup', 'wait'):
                with self.subTest(signum=signum, timing=timing):
                    result = self.run_worker('capture', signum, timing)
                    self.assertTrue(result['closure_confirmed'])
                    self.assertEqual(result['capture_exit_code'], 0)

    def test_production_offline_worker_drains_on_real_cancellation_signal(self):
        for signum in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(signum=signum):
                result = self.run_worker('offline', signum)
                self.assertTrue(result['cancelled'])
                self.assertTrue(result['drained'])
                self.assertEqual(result['exit_code'], 1)
