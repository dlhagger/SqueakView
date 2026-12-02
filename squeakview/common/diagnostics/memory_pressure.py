"""Bounded memory-pressure sampling for the optional live worker, never capture.

Swap counters are system-wide pages and pages/second, not bytes. PSI stall_pct
is a system-wide estimate from stall microseconds over the sampled wall-clock
interval; it does not measure the fraction of time this worker was stalled.
Major faults can also reflect file-backed I/O, not exclusively swap activity.
"""
from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Callable

MAX_PROC_BYTES = 64 * 1024
MAX_COUNTER = (1 << 64) - 1
_VM_FIELDS = {'pswpin': 'pswpin_pages', 'pswpout': 'pswpout_pages', 'pgmajfault': 'pgmajfault_total'}


def _read(path: Path) -> tuple[str | None, str]:
    try:
        with path.open('rb') as handle:
            raw = handle.read(MAX_PROC_BYTES + 1)
        if len(raw) > MAX_PROC_BYTES:
            return None, 'malformed'
        return raw.decode('ascii'), 'available'
    except OSError:
        return None, 'unavailable'
    except UnicodeError:
        return None, 'malformed'


def _counter(text: str) -> int | None:
    # Kernel counters are unsigned machine words. Bound conversion too, rather
    # than letting a malformed thousands-of-digits field raise ValueError.
    if len(text) > 20 or not text.isascii() or not text.isdecimal():
        return None
    number = int(text)
    return number if number <= MAX_COUNTER else None


def _status(values) -> str:
    present = sum(value is not None for value in values)
    return 'available' if present == len(values) else 'partial' if present else 'malformed'


def _vmstat(raw: str | None, read_status: str) -> dict:
    result = {'scope': 'system', 'status': read_status,
              **{key: None for key in _VM_FIELDS.values()}}
    if raw is None:
        return result
    seen = set()
    for line in raw.splitlines():
        fields = line.split()
        if fields and fields[0] in _VM_FIELDS:
            name = fields[0]
            result[_VM_FIELDS[name]] = (_counter(fields[1])
                                       if name not in seen and len(fields) == 2 else None)
            seen.add(name)
    result['status'] = _status([result[key] for key in _VM_FIELDS.values()])
    return result


def _psi_row() -> dict:
    return {'avg10_pct': None, 'avg60_pct': None, 'avg300_pct': None, 'total_us': None}


def _psi(raw: str | None, read_status: str) -> dict:
    result = {'scope': 'system', 'status': read_status, 'some': _psi_row(), 'full': _psi_row()}
    if raw is None:
        return result
    seen_rows = set()
    for line in raw.splitlines():
        fields = line.split()
        if not fields or fields[0] not in {'some', 'full'}:
            continue
        name = fields[0]
        if name in seen_rows:
            result[name] = _psi_row()
            continue
        seen_rows.add(name)
        seen_fields = set()
        for item in fields[1:]:
            key, separator, value = item.partition('=')
            target = 'total_us' if key == 'total' else key + '_pct'
            if not separator or target not in result[name]:
                continue
            parsed = None
            if key not in seen_fields:
                if key == 'total':
                    parsed = _counter(value)
                else:
                    try:
                        number = float(value)
                        if math.isfinite(number) and 0 <= number <= 100:
                            parsed = number
                    except ValueError:
                        pass
            result[name][target] = parsed
            seen_fields.add(key)
    result['status'] = _status([value for name in ('some', 'full') for value in result[name].values()])
    return result


def _process_stat(raw: str | None, read_status: str) -> dict:
    result = {'scope': 'process', 'status': read_status, 'pid': None, 'starttime_ticks': None,
              'minflt_total': None, 'majflt_total': None}
    if raw is None:
        return result
    # Linux comm (field 2) may itself contain spaces and closing parentheses.
    # Field 3 starts after the last ')'; splitting the whole line is incorrect.
    opening, closing = raw.find('('), raw.rfind(')')
    if opening < 1 or closing <= opening:
        result['status'] = 'malformed'
        return result
    pid = _counter(raw[:opening].strip())
    fields = raw[closing + 1:].split()
    if pid is None or len(fields) < 20 or len(fields[0]) != 1 or not fields[0].isalpha():
        result['status'] = 'malformed'
        return result
    result.update(pid=pid, starttime_ticks=_counter(fields[19]),
                  minflt_total=_counter(fields[7]), majflt_total=_counter(fields[9]))
    result['status'] = _status([result[key] for key in ('pid', 'starttime_ticks', 'minflt_total', 'majflt_total')])
    return result


def _rate(current, previous, interval_s) -> tuple[float | None, bool]:
    reset = current is not None and previous is not None and current < previous
    if reset or current is None or previous is None or interval_s is None:
        return None, reset
    value = (current - previous) / interval_s
    return (value if math.isfinite(value) else None), False


class MemoryPressureSampler:
    """Sample once per optional-worker status update (normally one second).

    Reads are bounded and no subprocesses are launched. Missing/malformed
    metrics remain None. The first observation, a missing previous metric, a
    counter reset or a non-advancing clock yields no derived rate. A missing
    sample breaks that metric's baseline so its next value cannot masquerade
    as a one-interval delta. Process restarts are detected by PID/starttime.
    """

    def __init__(self, proc_root: Path = Path('/proc'), *,
                 monotonic_ns: Callable[[], int] = time.monotonic_ns,
                 include_process_faults: bool = True) -> None:
        self.proc_root = Path(proc_root)
        self._clock = monotonic_ns
        self.include_process_faults = include_process_faults
        self._previous: dict | None = None

    def sample(self) -> dict:
        timestamp = self._clock()
        if type(timestamp) is not int or not 0 <= timestamp <= MAX_COUNTER:
            timestamp = None
        previous = self._previous or {}
        prior_time = previous.get('host_monotonic_ns')
        interval_s = ((timestamp - prior_time) / 1e9
                      if timestamp is not None and prior_time is not None and timestamp > prior_time else None)
        vmstat = _vmstat(*_read(self.proc_root / 'vmstat'))
        psi = _psi(*_read(self.proc_root / 'pressure/memory'))
        process = (_process_stat(*_read(self.proc_root / 'self/stat'))
                   if self.include_process_faults else None)
        result = {'schema_version': 1, 'host_monotonic_ns': timestamp,
                  'interval_s': interval_s, 'vmstat': vmstat, 'memory_psi': psi, 'process': process}
        old_vm = previous.get('vmstat') or {}
        vmstat['counter_reset'] = False
        for key, rate_key in (('pswpin_pages', 'pswpin_pages_per_s'),
                              ('pswpout_pages', 'pswpout_pages_per_s'),
                              ('pgmajfault_total', 'pgmajfault_per_s')):
            vmstat[rate_key], reset = _rate(vmstat[key], old_vm.get(key), interval_s)
            vmstat['counter_reset'] |= reset
        old_psi = previous.get('memory_psi') or {}
        for name in ('some', 'full'):
            row = psi[name]
            rate, row['counter_reset'] = _rate(row['total_us'], (old_psi.get(name) or {}).get('total_us'), interval_s)
            row['stall_pct'] = None if rate is None else rate / 10_000
        if process is not None:
            old_process = previous.get('process') or {}
            identity = process['pid'], process['starttime_ticks']
            old_identity = old_process.get('pid'), old_process.get('starttime_ticks')
            same_process = None not in identity and identity == old_identity
            process['counter_reset'] = (None not in identity and None not in old_identity and identity != old_identity)
            for key, rate_key in (('minflt_total', 'minflt_per_s'), ('majflt_total', 'majflt_per_s')):
                process[rate_key], reset = _rate(process[key], old_process.get(key),
                                                  interval_s if same_process else None)
                process['counter_reset'] |= reset
        self._previous = result
        return result
