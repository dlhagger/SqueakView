"""Bounded procfs memory-pressure measurements and interval deltas."""
import json
from pathlib import Path
import tempfile
import unittest

from squeakview.common.diagnostics.memory_pressure import MAX_PROC_BYTES, MemoryPressureSampler


def proc_stat(pid=123, comm='pose worker (foo) ) bar', minflt=10, majflt=2, starttime=400):
    # The tail begins at field 3. Faults are fields 10/12 and starttime is 22.
    fields = ['S'] + ['0'] * 19
    fields[7], fields[9], fields[19] = str(minflt), str(majflt), str(starttime)
    return f'{pid} ({comm}) ' + ' '.join(fields) + '\n'


class MemoryPressureTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / 'pressure').mkdir()
        (self.root / 'self').mkdir()
        self.now = 1_000_000_000
        self.sampler = MemoryPressureSampler(self.root, monotonic_ns=lambda: self.now)

    def files(self, *, pswpin=10, pswpout=20, major=30,
              some_total=100_000, full_total=50_000, stat=None):
        (self.root / 'vmstat').write_text(f'nr_free_pages 1\npswpin {pswpin}\npswpout {pswpout}\npgmajfault {major}\n')
        (self.root / 'pressure/memory').write_text(
            f'some avg10=1.25 avg60=2.50 avg300=3.75 total={some_total}\n'
            f'full avg10=0.25 avg60=0.50 avg300=0.75 total={full_total}\n')
        (self.root / 'self/stat').write_text(proc_stat() if stat is None else stat)

    def test_first_sample_retains_counters_and_marks_all_rates_unknown(self):
        self.files()
        sample = self.sampler.sample()
        self.assertEqual(sample['host_monotonic_ns'], self.now)
        self.assertIsNone(sample['interval_s'])
        self.assertEqual(sample['vmstat']['pswpin_pages'], 10)
        self.assertIsNone(sample['vmstat']['pswpin_pages_per_s'])
        self.assertEqual(sample['memory_psi']['some']['avg60_pct'], 2.5)
        self.assertIsNone(sample['memory_psi']['some']['stall_pct'])
        self.assertEqual(sample['process']['minflt_total'], 10)
        self.assertIsNone(sample['process']['minflt_per_s'])
        self.assertEqual(sample['process']['pid'], 123)
        self.assertEqual(sample['process']['starttime_ticks'], 400)
        json.dumps(sample, allow_nan=False)

    def test_pages_fault_rates_and_system_psi_stall_use_interval(self):
        self.files()
        self.sampler.sample()
        self.now += 2_000_000_000
        self.files(pswpin=14, pswpout=26, major=40, some_total=300_000,
                   full_total=100_000, stat=proc_stat(minflt=18, majflt=4))
        sample = self.sampler.sample()
        self.assertEqual(sample['interval_s'], 2)
        self.assertEqual(sample['vmstat']['pswpin_pages_per_s'], 2)
        self.assertEqual(sample['vmstat']['pswpout_pages_per_s'], 3)
        self.assertEqual(sample['vmstat']['pgmajfault_per_s'], 5)
        self.assertEqual(sample['memory_psi']['some']['stall_pct'], 10)
        self.assertEqual(sample['memory_psi']['full']['stall_pct'], 2.5)
        self.assertEqual(sample['process']['minflt_per_s'], 4)
        self.assertEqual(sample['process']['majflt_per_s'], 1)
        self.assertEqual(sample['memory_psi']['scope'], 'system')
        self.assertEqual(sample['process']['scope'], 'process')

    def test_valid_zero_is_distinct_from_unknown(self):
        self.files(pswpin=0, pswpout=0, major=0, some_total=0, full_total=0,
                   stat=proc_stat(minflt=0, majflt=0))
        self.sampler.sample()
        self.now += 1_000_000_000
        sample = self.sampler.sample()
        self.assertEqual(sample['vmstat']['pswpin_pages_per_s'], 0)
        self.assertEqual(sample['memory_psi']['full']['stall_pct'], 0)
        self.assertEqual(sample['process']['majflt_per_s'], 0)

    def test_counter_reset_and_process_restart_rebaseline_without_negative_rates(self):
        self.files()
        self.sampler.sample()
        self.now += 1_000_000_000
        self.files(pswpin=1, pswpout=1, major=1, some_total=1, full_total=1,
                   stat=proc_stat(pid=456, starttime=999, minflt=100, majflt=100))
        sample = self.sampler.sample()
        self.assertTrue(sample['vmstat']['counter_reset'])
        self.assertIsNone(sample['vmstat']['pswpin_pages_per_s'])
        self.assertTrue(sample['memory_psi']['some']['counter_reset'])
        self.assertIsNone(sample['memory_psi']['some']['stall_pct'])
        self.assertTrue(sample['process']['counter_reset'])
        self.assertIsNone(sample['process']['minflt_per_s'])
        self.now += 1_000_000_000
        self.files(pswpin=3, pswpout=3, major=3, some_total=101, full_total=101,
                   stat=proc_stat(pid=456, starttime=999, minflt=101, majflt=101))
        sample = self.sampler.sample()
        self.assertEqual(sample['vmstat']['pswpin_pages_per_s'], 2)
        self.assertEqual(sample['process']['minflt_per_s'], 1)

    def test_same_pid_new_starttime_is_a_process_restart(self):
        self.files()
        self.sampler.sample()
        self.now += 1_000_000_000
        self.files(stat=proc_stat(starttime=401, minflt=100, majflt=100))
        sample = self.sampler.sample()['process']
        self.assertTrue(sample['counter_reset'])
        self.assertIsNone(sample['minflt_per_s'])

    def test_process_fault_counter_decrease_also_breaks_its_rate(self):
        self.files()
        self.sampler.sample()
        self.now += 1_000_000_000
        self.files(stat=proc_stat(minflt=1, majflt=1))
        sample = self.sampler.sample()['process']
        self.assertTrue(sample['counter_reset'])
        self.assertIsNone(sample['minflt_per_s'])
        self.assertIsNone(sample['majflt_per_s'])

    def test_unknown_process_identity_preserves_counts_but_not_rates(self):
        self.files()
        self.sampler.sample()
        self.now += 1_000_000_000
        self.files(stat=proc_stat(minflt=20, majflt=4, starttime='invalid'))
        sample = self.sampler.sample()['process']
        self.assertEqual(sample['minflt_total'], 20)
        self.assertEqual(sample['status'], 'partial')
        self.assertIsNone(sample['minflt_per_s'])
        self.assertIsNone(sample['majflt_per_s'])

    def test_missing_and_malformed_metrics_are_never_zero_and_break_baselines(self):
        self.files()
        self.sampler.sample()
        self.now += 1_000_000_000
        (self.root / 'vmstat').unlink()
        (self.root / 'pressure/memory').write_text('some avg10=nan avg60=-1 avg300=inf total=bad\n')
        (self.root / 'self/stat').write_text('invalid process stat')
        sample = self.sampler.sample()
        self.assertEqual(sample['vmstat']['status'], 'unavailable')
        self.assertIsNone(sample['vmstat']['pswpin_pages'])
        self.assertIsNone(sample['vmstat']['pswpin_pages_per_s'])
        self.assertIsNone(sample['memory_psi']['some']['avg10_pct'])
        self.assertIsNone(sample['memory_psi']['full']['total_us'])
        self.assertIsNone(sample['process']['minflt_total'])
        self.now += 1_000_000_000
        self.files(pswpin=100)
        sample = self.sampler.sample()
        self.assertIsNone(sample['vmstat']['pswpin_pages_per_s'])
        self.assertIsNone(sample['process']['minflt_per_s'])

    def test_partial_malformed_and_duplicate_vmstat_fields(self):
        self.files()
        (self.root / 'vmstat').write_text('pswpin 4\npswpin 5\npswpout -1\npgmajfault 0\n')
        sample = self.sampler.sample()['vmstat']
        self.assertEqual(sample['status'], 'partial')
        self.assertIsNone(sample['pswpin_pages'])
        self.assertIsNone(sample['pswpout_pages'])
        self.assertEqual(sample['pgmajfault_total'], 0)

    def test_oversized_numeric_values_do_not_escape_the_sampler(self):
        self.files()
        (self.root / 'vmstat').write_text('pswpin ' + '9' * 5000 + '\npswpout 1\npgmajfault 0\n')
        (self.root / 'pressure/memory').write_text('some avg10=0 avg60=0 avg300=0 total=' + '9' * 5000 + '\n')
        sample = self.sampler.sample()
        self.assertIsNone(sample['vmstat']['pswpin_pages'])
        self.assertIsNone(sample['memory_psi']['some']['total_us'])
        json.dumps(sample, allow_nan=False)

    def test_proc_reads_are_bounded_and_process_sampling_can_be_disabled(self):
        self.files()
        (self.root / 'vmstat').write_bytes(b'x' * (MAX_PROC_BYTES + 1))
        sample = self.sampler.sample()
        self.assertEqual(sample['vmstat']['status'], 'malformed')
        self.assertIsNone(sample['vmstat']['pswpin_pages'])
        sampler = MemoryPressureSampler(self.root, monotonic_ns=lambda: self.now,
                                        include_process_faults=False)
        self.assertIsNone(sampler.sample()['process'])

    def test_non_advancing_clock_produces_no_interval_or_rate(self):
        self.files()
        self.sampler.sample()
        for now in (self.now, self.now - 1_000):
            self.now = now
            sample = self.sampler.sample()
            self.assertIsNone(sample['interval_s'])
            self.assertIsNone(sample['vmstat']['pswpin_pages_per_s'])

    def test_missing_psi_and_process_files_are_explicitly_unavailable(self):
        sample = self.sampler.sample()
        self.assertEqual(sample['memory_psi']['status'], 'unavailable')
        self.assertIsNone(sample['memory_psi']['some']['avg10_pct'])
        self.assertIsNone(sample['memory_psi']['full']['stall_pct'])
        self.assertEqual(sample['process']['status'], 'unavailable')
        self.assertIsNone(sample['process']['majflt_per_s'])
