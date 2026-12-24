"""Step 1: participants, files, sampling rate, trial structure."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout,
                               QHeaderView, QInputDialog, QLineEdit, QMessageBox, QPushButton, QSpinBox,
                               QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)
from PySide6.QtCore import Qt

from ... import settings as settings_io
from ...io.loaders import MAX_TASK_CATEGORIES, Participant, TrialSpec, classify_tasks, list_variables
from ..plots import plot_trial_preview
from ..widgets import PlotWidget, group
from ..workers import start_worker

FILE_FILTER = "Data files (*.csv *.tsv *.txt *.mat *.npy *.npz)"
TRIAL_MODES = [("Single continuous recording", "single"), ("Number of equal trials", "n_trials"),
               ("Trial length (samples)", "trial_length"), ("Trial-ID column (index, 0-based)", "id_column"),
               ("3-D array [time x channels x trials]", "3d")]


class DataPage(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        root = QVBoxLayout(self)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Participant", "Time-series file", "Task file", "Trials", "Channels",
                                              "Samples/trial"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.itemSelectionChanged.connect(self.preview)
        self.table.itemChanged.connect(self._renamed)

        btns = QHBoxLayout()
        for text, fn in [("Add time-series files…", self.add_emg), ("Add task files…", self.add_task),
                         ("Set task file for selected…", self.set_task_selected),
                         ("Remove selected", self.remove), ("Clear", self.clear),
                         ("Load demo cohort", self.load_demo)]:
            b = QPushButton(text)
            b.clicked.connect(fn)
            btns.addWidget(b)
        btns.addStretch()

        g, form = group("Acquisition and trial structure")
        self.fs = QDoubleSpinBox()
        self.fs.setRange(1, 100000)
        self.fs.setValue(1000)
        self.fs.setSuffix(" Hz")
        self.trial_mode = QComboBox()
        for t, v in TRIAL_MODES:
            self.trial_mode.addItem(t, v)
        self.trial_value = QSpinBox()
        self.trial_value.setRange(0, 10_000_000)
        self.trial_value.setValue(1)
        self.task_cols = QLineEdit()
        self.task_cols.setPlaceholderText("all  (or e.g. 0,2 to use the 1st and 3rd task columns)")
        form.addRow("Sampling rate", self.fs)
        form.addRow("Trial structure", self.trial_mode)
        form.addRow("Value", self.trial_value)
        form.addRow("Task columns", self.task_cols)
        self.load_btn = QPushButton("Load and validate all files")
        self.load_btn.setDefault(True)
        self.load_btn.clicked.connect(self.load_all)
        form.addRow(self.load_btn)

        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.addLayout(btns)
        tl.addWidget(self.table)
        self.plot = PlotWidget(height=4)
        left = QWidget()                      # settings card beside the preview
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(g)
        ll.addStretch()
        bottom = QSplitter(Qt.Horizontal)
        bottom.addWidget(left)
        bottom.addWidget(self.plot)
        bottom.setStretchFactor(1, 1)
        bottom.setSizes([430, 800])
        split = QSplitter(Qt.Vertical)
        split.addWidget(top)
        split.addWidget(bottom)
        split.setSizes([260, 520])
        root.addWidget(split)

    # ------------------------------------------------------------------
    def _pick_variable(self, path):
        names = list_variables(path)
        if len(names) > 1:
            name, ok = QInputDialog.getItem(self, "Choose variable", f"{Path(path).name} contains several arrays:",
                                            names, 0, False)
            return name if ok else names[0]
        return names[0] if names else None

    def _refresh(self):
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.state.participants))
        for r, p in enumerate(self.state.participants):
            vals = [p.name, Path(p.emg_path).name + (f" [{p.emg_var}]" if p.emg_var else ""),
                    (Path(p.task_path).name + (f" [{p.task_var}]" if p.task_var else "")) if p.task_path else "—",
                    str(len(p.emg_trials)) if p.emg_trials else "",
                    str(p.emg_trials[0].shape[1]) if p.emg_trials else "",
                    (str(len(p.emg_trials[0])) if p.emg_trials and len({len(t) for t in p.emg_trials}) == 1
                     else ("varies" if p.emg_trials else ""))]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if c != 0:
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(r, c, it)
        self.table.blockSignals(False)
        self.table.resizeColumnsToContents()

    def _renamed(self, item):
        if item.column() == 0 and item.row() < len(self.state.participants):
            self.state.participants[item.row()].name = item.text()

    def add_emg(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Time-series files", "", FILE_FILTER)
        for path in sorted(paths):
            var = self._pick_variable(path) if Path(path).suffix.lower() in (".mat", ".npz") else None
            self.state.participants.append(Participant(Path(path).stem, path, emg_var=var))
        self._refresh()

    def add_task(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Task-parameter files (assigned in order)", "", FILE_FILTER)
        targets = [p for p in self.state.participants if not p.task_path] or self.state.participants
        for p, path in zip(targets, sorted(paths)):
            p.task_path = path
            p.task_var = self._pick_variable(path) if Path(path).suffix.lower() in (".mat", ".npz") else None
        self._refresh()

    def set_task_selected(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        if not rows:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Task-parameter file", "", FILE_FILTER)
        if path:
            var = self._pick_variable(path) if Path(path).suffix.lower() in (".mat", ".npz") else None
            for r in rows:
                self.state.participants[r].task_path, self.state.participants[r].task_var = path, var
            self._refresh()

    def remove(self):
        for r in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            del self.state.participants[r]
        self._refresh()

    def clear(self):
        self.state.participants.clear()
        self._refresh()

    def load_demo(self):
        from ...synthetic import write_demo_files
        folder = Path(tempfile.gettempdir()) / "nit_demo"
        paths, clin, trial_len, groups = write_demo_files(folder, n_participants=12, n_muscles=6,
                                                          n_trials=20, n_samples=400)
        self.state.participants.clear()
        for ep, tp in paths:
            self.state.participants.append(Participant(ep.stem.replace("_emg", ""), str(ep), str(tp)))
        self.fs.setValue(1000)
        self.trial_mode.setCurrentIndex(2)
        self.trial_value.setValue(trial_len)
        self.state.demo_clinical = str(clin)
        self.window().log(f"Demo cohort written to {folder} (12 participants, 6 channels, 20 trials, "
                          f"2 hidden groups; clinical measure: {clin.name}).")
        self.load_all()

    # ------------------------------------------------------------------
    def _spec(self):
        mode = self.trial_mode.currentData()
        return TrialSpec("single" if mode == "3d" else mode, self.trial_value.value())

    def _task_columns(self):
        txt = self.task_cols.text().strip().lower()
        return None if txt in ("", "all") else [int(c) for c in txt.replace(";", ",").split(",") if c.strip()]

    def current_settings(self):
        try:
            cols = self._task_columns()
        except ValueError:
            cols = None
        mode = self.trial_mode.currentData()
        return settings_io.data_section(self.state.participants, self.fs.value(), mode,
                                        None if mode in ("single", "3d") else self.trial_value.value(), cols)

    def apply_settings(self, d, participants=False):
        """Set the acquisition widgets from a settings ``data`` section; optionally replace the file list."""
        self.fs.setValue(float(d.get("sampling_rate_hz", self.fs.value())))
        i = self.trial_mode.findData(d.get("trial_structure"))
        if i >= 0:
            self.trial_mode.setCurrentIndex(i)
        if d.get("trial_value") is not None:
            self.trial_value.setValue(int(d["trial_value"]))
        cols = d.get("task_columns")
        self.task_cols.setText("" if cols is None else ",".join(str(c) for c in cols))
        if participants:
            self.state.participants.clear()
            for e in d.get("participants") or []:
                self.state.participants.append(Participant(e["name"], e["time_series_file"], e.get("task_file"),
                                                           emg_var=e.get("time_series_variable"),
                                                           task_var=e.get("task_variable")))
            self.state.feature_sets = None
            self.state.pipeline = None
            self._refresh()

    def load_all(self):
        if not self.state.participants:
            QMessageBox.information(self, "No files", "Add at least one participant first.")
            return
        spec = self._spec()
        try:
            cols = self._task_columns()
        except ValueError:
            QMessageBox.warning(self, "Invalid task columns", "Task columns must be 'all' or comma-separated "
                                "0-based column indices, e.g. 0,2.")
            return
        self.state.data_settings = self.current_settings()
        for p in self.state.participants:
            p.trial_spec = spec
            p.task_columns = cols
        self.state.fs = self.fs.value()

        def job(parts, progress=None, log=None, cancel=None):
            for i, p in enumerate(parts):
                if cancel():
                    raise InterruptedError
                progress(f"Loading {p.name}", i / len(parts))
                p.load()
                log(f"{p.name}: {len(p.emg_trials)} trial(s), {p.emg_trials[0].shape[1]} channel(s)"
                    + (f", {len(p.task_names)} task parameter(s)" if p.task_trials else ", no task file"))
            cats = classify_tasks(parts)
            names = next((p.task_names for p in parts if p.task_names), None) or []
            for c, u in enumerate(cats):
                nm = names[c] if c < len(names) else f"Task{c + 1}"
                if u is None:
                    log(f"Task parameter '{nm}': continuous (not 2-{MAX_TASK_CATEGORIES} distinct values); CMI uses gccmi_ccc")
                else:
                    log(f"Task parameter '{nm}': discrete, {len(u)} categories, recoded 0-{len(u) - 1} "
                        f"({', '.join(f'{x:g}' for x in u)}); CMI uses gccmi_ccd")
            chans = {tuple(p.channel_names) for p in parts}
            if len(chans) > 1:
                log("Warning: participants have different channel names/counts.")
            return parts

        start_worker(self, job, self._loaded, self.state.participants)

    def _loaded(self, parts):
        self.state.feature_sets = None
        self.state.pipeline = None
        self._refresh()
        if parts:
            self.table.blockSignals(True)
            self.table.selectRow(0)
            self.table.blockSignals(False)
        self.window().data_loaded()     # first, so a failed preview never leaves the data half-registered
        if parts:
            self.preview()          # always draw: selectRow emits nothing if row 0 was already selected

    def preview(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        if not rows:
            return
        p = self.state.participants[rows[0]]
        if not p.emg_trials:
            return
        try:
            self.plot.draw(plot_trial_preview, p.emg_trials[0], p.channel_names,
                           p.task_trials[0] if p.task_trials else None, p.task_names, self.fs.value(),
                           title=f"{p.name}: trial 1 of {len(p.emg_trials)}")
        except Exception as e:  # noqa: BLE001
            self.window().log(f"Preview of {p.name} could not be drawn: {e}")
