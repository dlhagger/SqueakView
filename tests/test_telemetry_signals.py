"""Telemetry survives owner stop signals and cannot outlive a crashed owner."""
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import unittest

from squeakview.common.diagnostics.system_telemetry import SystemTelemetryRecorder

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(sys.platform == 'linux', 'Linux process-group and parent-death containment')
class TelemetrySignalTests(unittest.TestCase):
    def test_missing_command_failure_is_reported_after_wrapper_launch(self):
        errors = []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recorder = SystemTelemetryRecorder(
                root / 'system.csv', command=str(root / 'missing-tegrastats'),
                platform_reader=lambda: {}, on_error=errors.append,
            )
            try:
                self.assertTrue(recorder.start())
                recorder._thread.join(timeout=4)
                self.assertFalse(recorder._thread.is_alive())
                self.assertTrue(any('code 125' in error for error in errors), errors)
            finally:
                recorder.stop()

    def launch(self, *arguments):
        process = subprocess.Popen(
            [sys.executable, '-m', 'tests.support.telemetry_signal_worker', *arguments],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, start_new_session=True,
        )
        self.addCleanup(self.cleanup_process, process)
        return process

    @staticmethod
    def cleanup_process(process):
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
        process.communicate(timeout=4)

    def ready(self, process):
        readable, _, _ = select.select([process.stdout], [], [], 6)
        self.assertTrue(readable, 'owner did not announce telemetry child ready')
        line = process.stdout.readline()
        self.assertTrue(line, 'telemetry owner exited before its ready handshake')
        info = json.loads(line)
        self.assertEqual(info['event'], 'ready')
        self.assertEqual(info['owner_pgid'], process.pid)
        self.assertNotEqual(info['child_pgid'], info['owner_pgid'])
        self.assertEqual(info['child_sid'], info['child_pid'])
        self.assertGreaterEqual(info['samples'], 2)
        return info

    def done(self, process):
        stdout, stderr = process.communicate(timeout=8)
        self.assertEqual(process.returncode, 0, stdout + '\n' + stderr)
        result = json.loads(stdout.strip().splitlines()[-1])
        self.assertTrue(result['passed'])
        return result

    def test_group_stop_signals_do_not_interrupt_telemetry_before_owner_flag(self):
        for signum in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(signum=signum):
                process = self.launch('owner', '--mode', 'group-signal')
                self.ready(process)
                os.killpg(process.pid, signum)
                result = self.done(process)
                self.assertEqual(result['signal'], signum)
                self.assertGreaterEqual(result['after'], result['before'] + 3)
                self.assertEqual(result['errors'], [])
                self.assertIsNotNone(result['child_returncode'])

    def test_direct_child_failure_is_still_reported(self):
        process = self.launch('owner', '--mode', 'child-failure')
        info = self.ready(process)
        os.kill(info['child_pid'], signal.SIGKILL)
        result = self.done(process)
        self.assertEqual(result['child_returncode'], -signal.SIGKILL)
        self.assertTrue(any('code -9' in error for error in result['errors']))

    def test_killing_owner_terminates_and_reaps_session_isolated_child(self):
        process = self.launch('owner-death')
        result = self.done(process)
        self.assertEqual(result['owner_returncode'], -signal.SIGKILL)
        self.assertEqual(result['child_signal'], signal.SIGKILL)
        self.assertTrue(result['child_reaped'])
