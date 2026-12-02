"""Real-process telemetry containment checks; no Jetson devices are accessed."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import time

from squeakview.common.diagnostics.system_telemetry import SystemTelemetryRecorder
from squeakview.common.stop_signal import StopSignal


def wait_until(predicate, *, timeout=4.0, description='condition'):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.01)
    raise AssertionError(f'timed out waiting for {description}')


def read_message(process):
    ready, _, _ = select.select([process.stdout], [], [], 5)
    if not ready:
        raise AssertionError('telemetry owner did not announce ready')
    line = process.stdout.readline()
    assert line, 'telemetry owner exited before ready'
    return json.loads(line)


def fake_command(root):
    command = root / 'fake-tegrastats'
    command.write_text(
        '#!' + sys.executable + '\n'
        'import time\n'
        'while True:\n'
        '    print("RAM 10/20MB CPU [10%@1000] GR3D_FREQ 5% gpu@40C", flush=True)\n'
        '    time.sleep(.03)\n'
    )
    command.chmod(command.stat().st_mode | 0o111)
    return command


def owner(root, mode):
    errors = []
    flag = StopSignal()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, flag)
    recorder = SystemTelemetryRecorder(
        root / 'system.csv', command=str(fake_command(root)), platform_reader=dict,
        on_error=errors.append,
        # Intentionally delayed forever: signal isolation must work without
        # the reader seeing the owner's stop flag in the same scheduler turn.
        shutdown_requested=lambda: False,
        terminate_timeout_s=.5, kill_timeout_s=.5,
    )
    try:
        assert recorder.start(), recorder.last_error
        wait_until(lambda: recorder.sample_count >= 2, description='post-exec telemetry samples')
        child = recorder._process
        assert child is not None and child.poll() is None
        info = dict(event='ready', owner_pid=os.getpid(), owner_pgid=os.getpgrp(),
                    child_pid=child.pid, child_pgid=os.getpgid(child.pid),
                    child_sid=os.getsid(child.pid), samples=recorder.sample_count)
        assert info['child_pgid'] != info['owner_pgid'], info
        assert info['child_pgid'] == info['child_sid'] == child.pid, info
        print(json.dumps(info), flush=True)
        if mode == 'owner-death':
            while True:
                time.sleep(.05)
        elif mode == 'child-failure':
            wait_until(lambda: bool(errors), description='genuine child exit error')
            assert any('code -9' in error for error in errors), errors
            assert not flag.requested
            assert child.poll() == -signal.SIGKILL
            recorder.stop()
            print(json.dumps(dict(event='done', passed=True, kind=mode, errors=errors,
                                  child_returncode=child.returncode)), flush=True)
        else:
            wait_until(lambda: flag.requested, description='owner process-group stop signal')
            before = recorder.sample_count
            wait_until(lambda: recorder.sample_count >= before + 3,
                       description='continued telemetry after owner signal')
            assert child.poll() is None, child.returncode
            assert not errors and recorder.last_error is None, errors
            after = recorder.sample_count
            recorder.stop()
            assert child.poll() is not None, 'ordinary stop left telemetry running'
            assert not errors and recorder.last_error is None, errors
            print(json.dumps(dict(event='done', passed=True, kind=mode,
                                  signal=flag.signum, before=before, after=after,
                                  errors=errors, child_returncode=child.returncode)), flush=True)
    finally:
        recorder.stop()


def owner_death(root):
    # Become the orphan's reaper in this isolated fixture process. This lets
    # the test assert actual termination, not merely disappearance or a zombie
    # left for the machine's PID 1, without affecting the main test process.
    libc = ctypes.CDLL(None, use_errno=True)
    assert libc.prctl(36, 1, 0, 0, 0) == 0, ctypes.get_errno()  # PR_SET_CHILD_SUBREAPER
    process = subprocess.Popen(
        [sys.executable, '-m', 'squeakview.apps.operator.backend.parent_death_exec',
         '--expected-parent-pid', str(os.getpid()), '--signal', str(int(signal.SIGKILL)),
         '--', sys.executable, '-m', 'tests.support.telemetry_signal_worker',
         'owner', '--mode', 'owner-death', '--root', str(root)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    child_pid = None
    reaped = False
    try:
        info = read_message(process)
        child_pid = info['child_pid']
        # Ready means the wrapper has exec'd the command and the recorder has
        # consumed real samples, so PDEATHSIG registration is already complete.
        process.kill()
        process.wait(timeout=3)
        status = None
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            result_pid, result_status = os.waitpid(child_pid, os.WNOHANG)
            if result_pid == child_pid:
                reaped = True
                status = result_status
                break
            time.sleep(.01)
        assert reaped, f'telemetry {child_pid} survived owner death'
        assert os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL, status
        print(json.dumps(dict(event='done', passed=True, kind='owner-death',
                              owner_returncode=process.returncode,
                              child_signal=os.WTERMSIG(status), child_reaped=reaped)), flush=True)
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=3)
        if child_pid is not None and not reaped:
            try:
                os.kill(child_pid, signal.SIGKILL)
                os.waitpid(child_pid, 0)
            except ProcessLookupError:
                pass
        process.stdout.close()
        process.stderr.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=('owner', 'owner-death'))
    parser.add_argument('--mode', choices=('group-signal', 'child-failure', 'owner-death'), default='group-signal')
    parser.add_argument('--root', type=Path)
    args = parser.parse_args()
    if args.root is not None:
        owner(args.root, args.mode)
    else:
        with tempfile.TemporaryDirectory(prefix='squeakview-telemetry-signals-') as directory:
            root = Path(directory)
            if args.kind == 'owner-death':
                owner_death(root)
            else:
                owner(root, args.mode)


if __name__ == '__main__':
    main()
