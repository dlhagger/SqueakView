"""Per-project subject weight history and explicit measurement provenance."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
import fcntl
import hashlib
from pathlib import Path
import uuid

from .bounded_input import read_json_object
from .measurements import weight_value

METADATA_KEY = 'mouse_weight_measurement'
MAX_HISTORY_BYTES = 1024 * 1024
MAX_MEASUREMENTS = 4096


def weight_fields(values):
    return {key: values[key] for key in ('mouse_weight_g', METADATA_KEY) if key in values}


def validate_measurement(value, *, weight=None, subject_id=None):
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError('Animal weight provenance must be an object.')
    record = dict(value)
    required = {'measurement_id', 'subject_id', 'weight_g', 'measured_at', 'source_run', 'carried_forward'}
    if set(record) != required:
        raise ValueError('Animal weight provenance has invalid fields.')
    for key in ('measurement_id', 'subject_id', 'measured_at'):
        if not isinstance(record[key], str) or not record[key].strip() or len(record[key]) > 256:
            raise ValueError(f'Animal weight {key} is invalid.')
    try:
        uuid.UUID(record['measurement_id'])
        measured = datetime.fromisoformat(record['measured_at'])
        if measured.utcoffset() is None:
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError('Animal weight measurement ID/date is invalid.') from None
    if type(record['carried_forward']) is not bool:
        raise ValueError('Animal weight carried-forward flag must be boolean.')
    if record['source_run'] is not None and (not isinstance(record['source_run'], str)
                                             or len(record['source_run']) > 1024):
        raise ValueError('Animal weight source run is invalid.')
    record['weight_g'] = weight_value(record['weight_g'], 'Animal weight', positive=True)
    if record['weight_g'] is None or (weight is not None and record['weight_g'] != weight):
        raise ValueError('Animal weight provenance does not match the entered weight.')
    if subject_id is not None and record['subject_id'] != subject_id:
        raise ValueError('Animal weight provenance belongs to a different subject.')
    return record


def new_measurement(subject_id, weight):
    return validate_measurement(dict(measurement_id=str(uuid.uuid4()), subject_id=subject_id,
        weight_g=weight, measured_at=datetime.now().astimezone().isoformat(),
        source_run=None, carried_forward=False))


class SubjectWeightStore:
    def __init__(self, profiles_root):
        self.directory = Path(profiles_root) / 'weights'

    def _path(self, subject_id):
        if not isinstance(subject_id, str) or not subject_id.strip() or len(subject_id) > 256:
            raise ValueError('A valid subject is required to remember animal weight.')
        return self.directory / (hashlib.sha256(subject_id.encode()).hexdigest() + '.json')

    def _read(self, subject_id):
        path = self._path(subject_id)
        if not path.exists():
            return []
        data = read_json_object(path, max_bytes=MAX_HISTORY_BYTES, label='subject weight history')
        records = data.get('measurements')
        if (data.get('schema_version') != 1 or data.get('subject_id') != subject_id
                or not isinstance(records, list) or len(records) > MAX_MEASUREMENTS):
            raise ValueError('Subject weight history is invalid.')
        if any(not isinstance(record, Mapping) for record in records):
            raise ValueError('Subject weight history contains an invalid measurement.')
        return [validate_measurement(record, subject_id=subject_id) for record in records]

    def latest(self, subject_id):
        records = self._read(subject_id)
        if not records:
            return None
        latest = max(records, key=lambda record: datetime.fromisoformat(record['measured_at']))
        return {**latest, 'carried_forward': True}

    def remember(self, measurement):
        import json
        from .run_context import atomic_write_json
        record = validate_measurement(measurement)
        if record is None:
            raise ValueError('A weight measurement is required.')
        record['carried_forward'] = False
        subject = record['subject_id']
        path = self._path(subject)
        self.directory.mkdir(parents=True, exist_ok=True)
        with path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            records = self._read(subject)
            for previous in records:
                if previous['measurement_id'] == record['measurement_id']:
                    if previous != record:
                        raise ValueError('Existing weight measurement cannot be rewritten.')
                    return
            if len(records) >= MAX_MEASUREMENTS:
                raise ValueError('Subject weight history is full; archive it before adding measurements.')
            records.append(record)
            payload = dict(schema_version=1, subject_id=subject, measurements=records)
            if len(json.dumps(payload, indent=2).encode()) > MAX_HISTORY_BYTES:
                raise ValueError('Subject weight history exceeds its storage limit.')
            atomic_write_json(path, payload)
