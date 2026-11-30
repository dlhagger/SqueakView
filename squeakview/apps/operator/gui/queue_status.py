"""Compact per-camera queue strip for the recording header."""
from PySide6 import QtCore, QtWidgets
from .queue_presentation import QueueGauge


class QueueStatusPanel(QtWidgets.QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('queueStatus')
        self.setStyleSheet('''
            QFrame#queueStatus {background: #14192a; border: 1px solid #303751; border-radius: 8px;}
            QLabel {background: transparent; border: none; font-size: 11px;}
        ''')
        self.grid = QtWidgets.QGridLayout(self)
        self.grid.setContentsMargins(12, 7, 12, 7)
        self.grid.setHorizontalSpacing(18)
        self.grid.setVerticalSpacing(5)
        self._cells = []
        self.set_rows(((QueueGauge('camera', 'Camera'), QueueGauge('record', 'Record backlog'),
                        QueueGauge('handoff', 'Live handoff'), QueueGauge('live_input', 'Live input'),
                        QueueGauge('preview', 'Preview out'), QueueGauge('display', 'Display'),
                        QueueGauge('encoder', 'Encoder')),))

    def set_rows(self, rows):
        if len(self._cells) != len(rows):
            while self.grid.count():
                self.grid.takeAt(0).widget().deleteLater()
            self._cells = []
            for index, row in enumerate(rows):
                title = QtWidgets.QLabel(f'Cam {index + 1}')
                title.setStyleSheet('color: #aeb7cc; font-weight: 600;')
                self.grid.addWidget(title, index * 2, 0, 2, 1)
                cells = []
                for column, gauge in enumerate(row, 1):
                    label = QtWidgets.QLabel(gauge.label)
                    label.setStyleSheet('color: #aeb7cc;')
                    value = QtWidgets.QLabel()
                    value.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
                    self.grid.addWidget(label, index * 2, column)
                    self.grid.addWidget(value, index * 2 + 1, column)
                    self.grid.setColumnStretch(column, 1)
                    cells.append((label, value))
                self._cells.append(cells)
        for cells, row in zip(self._cells, rows):
            for (label, value), gauge in zip(cells, row):
                label.setText(gauge.label)
                value.setText(gauge.text)
                warning = (gauge.state == 'live' and gauge.warning_at is not None and
                           gauge.current is not None and gauge.current >= gauge.warning_at)
                color = '#f3c56a' if warning or gauge.state == 'stale' else '#8490a9' if gauge.state != 'live' else '#dce5f7'
                value.setStyleSheet(f'color: {color}; font-size: 12px; font-weight: 600;')
                tip = gauge.detail + '\nSampled once per second; brief peaks may occur between samples.'
                if gauge.state == 'unavailable':
                    tip += '\nWaiting for a measurement; — does not mean zero.'
                label.setToolTip(tip)
                value.setToolTip(tip)
                value.setAccessibleName(f'{gauge.label}: {gauge.text}')
