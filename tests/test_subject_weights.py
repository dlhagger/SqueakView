import csv
from datetime import datetime
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from squeakview.common import run_context
from squeakview.common.run_layout import artifact_path, initialize_layout
from squeakview.common.run_outputs import write_weigh_in
from squeakview.common.subject_weights import (
    METADATA_KEY, SubjectWeightStore, new_measurement, validate_measurement,
)
from squeakview.apps.operator.backend.manager import OperatorBackend
from tests.test_supervisor_server import _runtime_context


class SubjectWeightStoreTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = SubjectWeightStore(self.root / 'profiles')

    def test_subjects_projects_restarts_and_same_value_new_weighing(self):
        a = new_measurement('A', 26.4)
        a['measured_at'] = '2026-11-25T09:00:00-05:00'
        self.store.remember(a)
        b = new_measurement('B', 30)
        self.store.remember(b)
        reloaded = SubjectWeightStore(self.root / 'profiles').latest('A')
        self.assertEqual(reloaded['weight_g'], 26.4)
        self.assertEqual(reloaded['measured_at'], a['measured_at'])
        self.assertEqual(reloaded['measurement_id'], a['measurement_id'])
        self.assertTrue(reloaded['carried_forward'])
        self.store.remember(reloaded)
        self.assertEqual(len(self.store._read('A')), 1)
        new = new_measurement('A', 26.4)
        self.store.remember(new)
        self.assertEqual(self.store.latest('A')['measurement_id'], new['measurement_id'])
        self.assertEqual(self.store.latest('B')['weight_g'], 30)
        self.assertIsNone(SubjectWeightStore(self.root / 'other-project').latest('A'))
        self.assertIsNone(self.store.latest('C'))

    def test_invalid_provenance_and_corrupt_history_are_rejected(self):
        record = new_measurement('A', 26)
        for overrides in ({'weight_g': -2}, {'measured_at': 'yesterday'},
                          {'measured_at': '2026-12-02'}, {'carried_forward': 'true'}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                validate_measurement({**record, **overrides})
        with self.assertRaises(ValueError):
            validate_measurement(record, subject_id='B')
        self.store.remember(record)
        with self.assertRaises(ValueError):
            self.store.remember({**record, 'weight_g': 27})
        path = self.store._path('A')
        path.write_text('{broken')
        with self.assertRaises(ValueError):
            self.store.latest('A')
        with self.assertRaises(ValueError):
            self.store.remember(record)
        self.assertEqual(path.read_text(), '{broken')


class SubjectWeightPersistenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.context = _runtime_context(self.root)
        self.backend = OperatorBackend(mock.Mock(), runtime_context=self.context)

    def run_directory(self, name, subject='A', compact=True):
        root = self.context.project.paths.runs / name
        root.mkdir(parents=True)
        initialize_layout(root, compact_metadata=compact)
        run_context.write_status(root, 'created', mouse_id=subject)
        return root

    def test_carry_and_repeated_saves_preserve_identity_date_and_prior_run(self):
        first = self.run_directory('first')
        record = new_measurement('A', 26.4)
        record['measured_at'] = '2026-11-25T09:00:00-05:00'
        self.backend._write_bottle_measurements(first, {'mouse_weight_g': 26.4, METADATA_KEY: record})
        store = SubjectWeightStore(self.context.project.paths.profiles)
        carried = store.latest('A')
        old_bytes = (first / 'weigh_in.csv').read_bytes()
        second = self.run_directory('second')
        self.backend._write_bottle_measurements(second, {'mouse_weight_g': 26.4, METADATA_KEY: carried})
        self.backend._write_bottle_measurements(second, {'mouse_weight_g': 26.4})
        summary = run_context.bottle_setup(second)
        self.assertEqual(summary[METADATA_KEY]['measurement_id'], record['measurement_id'])
        self.assertEqual(summary[METADATA_KEY]['measured_at'], record['measured_at'])
        self.assertEqual(summary[METADATA_KEY]['source_run'], 'first')
        self.assertTrue(summary[METADATA_KEY]['carried_forward'])
        self.assertEqual(len(store._read('A')), 1)
        with (second / 'weigh_in.csv').open() as handle:
            rows = [row for row in csv.DictReader(handle) if row['measurement_type'] == 'mouse']
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['event'], 'weight_carried_forward')
        self.assertNotEqual(rows[0]['entered_at_iso'][:10], '2026-11-25')
        self.backend._write_bottle_measurements(second, {'mouse_weight_g': None})
        self.assertIsNone(run_context.bottle_setup(second)['mouse_weight_g'])
        self.assertNotIn(METADATA_KEY, run_context.bottle_setup(second))
        self.assertEqual(store.latest('A')['weight_g'], 26.4)
        self.assertEqual((first / 'weigh_in.csv').read_bytes(), old_bytes)

    def test_same_weight_new_measurement_is_a_new_journal_entry(self):
        root = self.run_directory('same-value')
        first = new_measurement('A', 26)
        self.backend._write_bottle_measurements(root, {'mouse_weight_g': 26, METADATA_KEY: first})
        second = new_measurement('A', 26)
        self.backend._write_bottle_measurements(root, {'mouse_weight_g': 26, METADATA_KEY: second})
        with (root / 'weigh_in.csv').open() as handle:
            rows = [r for r in csv.DictReader(handle) if r['measurement_type'] == 'mouse']
        self.assertEqual(len(rows), 2)
        self.assertEqual(run_context.bottle_setup(root)[METADATA_KEY]['measurement_id'], second['measurement_id'])

    def test_cross_subject_and_legacy_unknown_dates_are_not_relabelled(self):
        root = self.run_directory('legacy')
        write_weigh_in(root, {'mouse_weight_g': 26})
        self.backend._write_bottle_measurements(root, {'mouse_weight_g': 26})
        self.assertNotIn(METADATA_KEY, run_context.bottle_setup(root))
        with self.assertRaises(ValueError):
            self.backend._write_bottle_measurements(root, {'mouse_weight_g': 26,
                METADATA_KEY: new_measurement('B', 26)})

    def test_older_metadata_layout_retains_provenance_and_unknown_dates(self):
        root = self.run_directory('older-layout', compact=False)
        run_context.write_bottle_artifacts(root, {'mouse_weight_g': 26})
        self.backend._write_bottle_measurements(root, {'mouse_weight_g': 26})
        self.assertNotIn(METADATA_KEY, run_context.bottle_setup(root))
        record = new_measurement('A', 26)
        self.backend._write_bottle_measurements(root, {'mouse_weight_g': 26, METADATA_KEY: record})
        self.assertEqual(run_context.bottle_setup(root)[METADATA_KEY]['measurement_id'], record['measurement_id'])

    def test_bottle_swap_summary_refresh_keeps_original_weighing(self):
        from squeakview.apps.operator.backend.bottle_swap import BottleSwapService
        root = self.run_directory('bottle-swap')
        record = new_measurement('A', 26)
        self.backend._write_bottle_measurements(root, {'mouse_weight_g': 26, METADATA_KEY: record})
        self.backend._bottle_swap = BottleSwapService(root, run_context.normalize_bottle_measurements({}))
        self.backend._persist_bottle_swap_summary()
        retained = run_context.bottle_setup(root)[METADATA_KEY]
        self.assertEqual(retained['measurement_id'], record['measurement_id'])
        self.assertEqual(retained['measured_at'], record['measured_at'])


class SubjectWeightFormTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6 import QtWidgets
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_prefill_subject_switch_reweigh_and_disabled_recording(self):
        from squeakview.apps.operator.gui.bottle_measurements import BottleMeasurementPanel
        panel = BottleMeasurementPanel()
        self.addCleanup(panel.deleteLater)
        record = new_measurement('A', 26.4)
        record['measured_at'] = '2026-11-25T09:00:00-05:00'
        panel.set_subject_weight('A', record)
        self.assertEqual(panel.mouse_weight_edit.text(), '26.4')
        self.assertIn('Nov 25, 2026', panel.weight_source_label.text())
        self.assertIn('carried forward', panel.weight_source_label.text())
        self.assertEqual(panel.collect_payload(include_final=False, strict=True)[METADATA_KEY]['measurement_id'], record['measurement_id'])
        panel.set_run_state('ready')
        panel.reweigh_button.click()
        entered = panel.collect_payload(include_final=False, strict=True)[METADATA_KEY]
        self.assertNotEqual(entered['measurement_id'], record['measurement_id'])
        self.assertFalse(entered['carried_forward'])
        panel.set_run_state('recording')
        self.assertFalse(panel.reweigh_button.isEnabled())
        panel.set_subject_weight('B', None)
        self.assertEqual(panel.mouse_weight_edit.text(), '')
        self.assertNotIn(METADATA_KEY, panel.collect_payload(include_final=False, strict=True))
        panel.set_run_state('ready')
        panel.mouse_weight_edit.setText('30')
        self.assertEqual(panel.collect_payload(include_final=False, strict=True)[METADATA_KEY]['subject_id'], 'B')
        precise = new_measurement('B', 26.123456)
        panel.set_subject_weight('B', precise)
        payload = panel.collect_payload(include_final=False, strict=True)
        self.assertEqual(payload['mouse_weight_g'], 26.123456)
        self.assertEqual(payload[METADATA_KEY]['measurement_id'], precise['measurement_id'])
