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
            QToolButton {color: #c9d7f5; background: transparent; border: none;
                         padding: 3px 6px; font-size: 12px; font-weight: 600;}
            QToolButton:hover, QToolButton:checked {background: #242e46; border-radius: 4px;}
        ''')
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 7, 12, 7)
        layout.setSpacing(7)
        self.grid = QtWidgets.QGridLayout()
        layout.addLayout(self.grid)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(18)
        self.grid.setVerticalSpacing(5)
        self._cells = []
        toolbar = QtWidgets.QHBoxLayout()
        self.details_toggle = QtWidgets.QToolButton()
        self.details_toggle.setText('Performance details')
        self.details_toggle.setCheckable(True)
        self.details_toggle.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.details_toggle.setArrowType(QtCore.Qt.ArrowType.RightArrow)
        self.details_toggle.setAccessibleName('Show performance details')
        toolbar.addWidget(self.details_toggle)
        self.performance_summary = QtWidgets.QLabel('Waiting for performance measurements')
        self.performance_summary.setWordWrap(True)
        self.performance_summary.setStyleSheet('color: #aeb7cc;')
        toolbar.addWidget(self.performance_summary, 1)
        layout.addLayout(toolbar)
        self.details_body = QtWidgets.QWidget()
        self.details_grid = QtWidgets.QGridLayout(self.details_body)
        self.details_grid.setContentsMargins(0, 2, 0, 2)
        self.details_grid.setHorizontalSpacing(18)
        self.details_grid.setVerticalSpacing(7)
        self._performance_cells = []
        self._performance_shape = None
        self.details_body.hide()
        layout.addWidget(self.details_body)
        self.details_toggle.toggled.connect(self._toggle_details)
        self.set_rows(((QueueGauge('camera', 'Camera'), QueueGauge('record', 'Record backlog'),
                        QueueGauge('handoff', 'Live handoff'), QueueGauge('live_input', 'Live input'),
                        QueueGauge('preview', 'Preview out'), QueueGauge('display', 'Display'),
                        QueueGauge('encoder', 'Encoder')),))

    def _toggle_details(self, expanded):
        self.details_body.setVisible(expanded)
        self.details_toggle.setArrowType(QtCore.Qt.ArrowType.DownArrow if expanded
                                         else QtCore.Qt.ArrowType.RightArrow)
        self.details_toggle.setAccessibleName('Hide performance details' if expanded
                                              else 'Show performance details')

    def reset_session(self):
        from .performance_presentation import PerformancePresentation
        keys = (('camera', 'Camera'), ('record', 'Record backlog'), ('handoff', 'Live handoff'),
                ('live_input', 'Live input'), ('preview', 'Preview out'),
                ('display', 'Display'), ('encoder', 'Encoder'))
        self.set_rows((tuple(QueueGauge(key, label) for key, label in keys),))
        self.set_performance(PerformancePresentation('Waiting for performance measurements', ()))

    def set_performance(self, presentation):
        self.performance_summary.setText(presentation.summary)
        self.performance_summary.setToolTip(
            'Live input queue peaks and cumulative saturation events. '
            'Overruns are not an exact count of discarded frames. '
            'Open Performance details for stage timings and swap activity.')
        shape = tuple((group.title, tuple(value.label for value in group.values))
                      for group in presentation.groups)
        if shape != self._performance_shape:
            while self.details_grid.count():
                self.details_grid.takeAt(0).widget().deleteLater()
            self._performance_cells = []
            self._performance_shape = shape
            row = 0
            for group in presentation.groups:
                title = QtWidgets.QLabel(group.title)
                title.setStyleSheet('color: #dce5f7; font-weight: 600;')
                self.details_grid.addWidget(title, row, 0, 1, 3)
                row += 1
                for index, value in enumerate(group.values):
                    cell = QtWidgets.QLabel()
                    cell.setWordWrap(True)
                    cell.setTextFormat(QtCore.Qt.TextFormat.PlainText)
                    cell.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
                    self.details_grid.addWidget(cell, row + index // 3, index % 3)
                    self._performance_cells.append(cell)
                row += (len(group.values) + 2) // 3
            for column in range(3):
                self.details_grid.setColumnStretch(column, 1)
        values = (value for group in presentation.groups for value in group.values)
        for cell, value in zip(self._performance_cells, values):
            suffix = f' · {value.state}' if value.state in {'stale', 'stopped'} else ''
            text = 'Off' if value.state == 'disabled' else value.text + suffix
            cell.setText(f'{value.label}: {text}')
            cell.setToolTip(value.detail)
            cell.setAccessibleName(cell.text())
            color = ('#f3c56a' if value.warning or value.state == 'stale' else
                     '#dce5f7' if value.state == 'live' else '#8490a9')
            cell.setStyleSheet(f'color: {color}; font-size: 12px;')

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
