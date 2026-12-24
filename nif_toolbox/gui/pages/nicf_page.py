"""Step 5: Clustering (Network-Information Cluster Framework, NICF)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout,
                               QHeaderView, QLabel, QMessageBox, QPushButton, QRadioButton, QSpinBox,
                               QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from ... import settings as settings_io
from ...export import export_nicf
from ...io.loaders import COMBINE, best_id_column, excel_sheets, load_array, match_values, read_table
from ...nicf.run import SELECTION_FIELDS, NICFConfig, check_null_size, run_nicf
from ...nicf.mrmr import check_discrete_target
from ...nicf.shape import available_axes, default_rows, shape_features
from ..plots import (HIGHLIGHT, plot_cluster_comparison, plot_comembership, plot_dendrogram,
                     plot_feature_relevance)
from ..widgets import PlotWidget, group, note, scrollable
from .. import theme
from ..workers import start_worker


def pd_numeric(col):
    import pandas as pd
    return pd.to_numeric(col, errors="coerce")

FILE_FILTER = "Data files (*.csv *.tsv *.txt *.mat *.npy *.npz)"
CLINICAL_FILTER = "Tables (*.csv *.tsv *.txt *.xlsx *.xlsm *.mat *.npy *.npz);;Excel (*.xlsx *.xlsm);;All files (*)"
ID_HINTS = ("participant", "subject", "patient", "code", "id", "name")


class NICFPage(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.ext_F = None
        self._sel_key = None               # inputs of the feature selection of the shown results
        self.ext_names = None
        self.clinical = None              # values in participant order (None until usable)
        self.clinical_table = None        # the whole table read from the clinical file
        self.clinical_sheet = None
        self.feature_path = None
        self.clinical_path = None
        self._advanced = {}       # settings without a control on this page (kept from a loaded file)
        self._run_settings = None

        w = QWidget()
        cl = QVBoxLayout(w)
        g, lay = group("Features", QVBoxLayout)
        self.src_pid = QRadioButton("Activation coefficients from the functional network analysis")
        self.src_file = QRadioButton("Feature file (participants x features)")
        self.src_pid.setChecked(True)
        bg = QButtonGroup(self)
        bg.addButton(self.src_pid)
        bg.addButton(self.src_file)
        lay.addWidget(self.src_pid)
        self.rows_widget = QWidget()
        rl = QHBoxLayout(self.rows_widget)
        rl.setContentsMargins(22, 0, 0, 0)
        rl.addWidget(QLabel("Rows:"))
        self.rows_layout = QHBoxLayout()
        rl.addLayout(self.rows_layout)
        rl.addStretch(1)
        lay.addWidget(self.rows_widget)
        self.row_boxes = {}               # dimension -> QCheckBox
        self._pending_rows = None         # rows from loaded settings, applied when the networks are known
        self._shape_cache = None
        self.src_pid.toggled.connect(self.rows_widget.setEnabled)
        row = QHBoxLayout()
        row.addWidget(self.src_file)
        b = QPushButton("Browse…")
        b.clicked.connect(self.load_features)
        row.addWidget(b)
        lay.addLayout(row)
        self.feat_label = note("")
        lay.addWidget(self.feat_label)
        cl.addWidget(g)

        g, f = group("Clinical measure (required; distinct from the task parameters)")
        row = QHBoxLayout()
        self.clin_btn = QPushButton("Load clinical file…")
        self.clin_btn.clicked.connect(lambda: self.load_clinical())
        row.addWidget(self.clin_btn)
        self.clin_file = QLabel("")
        row.addWidget(self.clin_file, 1)
        f.addRow(row)
        self.clin_sheet = QComboBox()
        self.clin_sheet.currentIndexChanged.connect(self._sheet_changed)
        self.sheet_label = QLabel("Sheet:")
        f.addRow(self.sheet_label, self.clin_sheet)
        self.clin_col = QComboBox()
        self.clin_col.currentIndexChanged.connect(self._clin_col_changed)
        f.addRow("Variable:", self.clin_col)
        self.match_id = QCheckBox("Match rows to participants by ID column:")
        self.id_col = QComboBox()
        self.id_col.setEnabled(False)
        self.match_id.toggled.connect(self.id_col.setEnabled)
        self.match_id.toggled.connect(self._clin_col_changed)
        self.id_col.currentIndexChanged.connect(self._clin_col_changed)
        f.addRow(self.match_id, self.id_col)
        self.combine = QComboBox()
        for k, label in COMBINE.items():
            self.combine.addItem(label, k)
        self.combine.currentIndexChanged.connect(self._clin_col_changed)
        self.combine_label = QLabel("Several rows per participant:")
        f.addRow(self.combine_label, self.combine)
        self.match_id.toggled.connect(self.combine.setEnabled)
        self.match_id.toggled.connect(self.combine_label.setEnabled)
        self.combine.setEnabled(False)
        self.combine_label.setEnabled(False)
        for wdg in (self.sheet_label, self.clin_sheet):
            wdg.setVisible(False)
        self.discrete = QCheckBox("Clinical measure is discrete")
        f.addRow(self.discrete)
        f.addRow(note("Discrete variables with greater than two categories must be dummy coded into separate "
                      "variables."))
        self.clin_label = note("No clinical measure loaded.")
        f.addRow(self.clin_label)
        cl.addWidget(g)

        g, f = group("mRMR feature selection")
        self.pcut = QDoubleSpinBox()
        self.pcut.setRange(0.5, 0.999)      # N-point null: smallest p-value is 1/(N+1), checked on Run
        self.pcut.setDecimals(3)
        self.pcut.setValue(0.95)
        f.addRow("Null quantile for pairwise PID atoms", self.pcut)
        self.nperm = QSpinBox()
        self.nperm.setRange(10, 100000)
        self.nperm.setSingleStep(100)
        self.nperm.setValue(100)
        f.addRow("Permutations for the null", self.nperm)
        cl.addWidget(g)

        g, f = group("Kernel network and clustering")
        self.standard = QCheckBox("z-score features before the kernel")
        self.mode = QComboBox()
        self.mode.addItem("Recursive: divide across all levels", True)
        self.mode.addItem("First level only", False)
        self.depth = QSpinBox()
        self.depth.setRange(1, 50)
        self.depth.setValue(8)
        self.minsize = QSpinBox()
        self.minsize.setRange(2, 1000)
        self.minsize.setValue(3)
        f.addRow(self.standard)
        f.addRow("Divisive clustering", self.mode)
        self.depth_lab, self.minsize_lab = QLabel("Maximum depth"), QLabel("Minimum cluster size to divide")
        f.addRow(self.depth_lab, self.depth)
        f.addRow(self.minsize_lab, self.minsize)
        self.mode.currentIndexChanged.connect(self._update_mode)
        self._update_mode()
        cl.addWidget(g)

        row = QHBoxLayout()
        self.run_btn = QPushButton("Run clustering")
        self.run_btn.clicked.connect(self.run)
        row.addWidget(self.run_btn)
        exp = QPushButton("Export clustering results…")
        exp.clicked.connect(self.export)
        row.addWidget(exp)
        row.addStretch()
        cl.addLayout(row)
        cl.addStretch()

        self.tabs = QTabWidget()
        fs = QWidget()
        fl = QVBoxLayout(fs)
        self.p_rel = PlotWidget()
        self.t_feat = QTableWidget(0, 4)
        self.t_feat.setHorizontalHeaderLabels(["Feature", "MI with clinical (bits)", "Selected", "Order"])
        self.t_feat.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        sp = QSplitter(Qt.Vertical)
        sp.addWidget(self.p_rel)
        sp.addWidget(self.t_feat)
        fl.addWidget(sp)
        self.tabs.addTab(fs, "Feature selection")
        cm = QWidget()
        cml = QVBoxLayout(cm)
        row = QHBoxLayout()
        row.addWidget(QLabel("Level:"))
        self.cm_level = QComboBox()
        self.cm_level.currentIndexChanged.connect(self.draw_comembership)
        row.addWidget(self.cm_level)
        row.addStretch()
        cml.addLayout(row)
        self.p_cm = PlotWidget()
        cml.addWidget(self.p_cm)
        self.tabs.addTab(cm, "Co-membership + certainty")
        self.p_den = PlotWidget()
        self.tabs.addTab(self.p_den, "Dendrogram")
        cs = QWidget()
        csl = QVBoxLayout(cs)
        row = QHBoxLayout()
        row.addWidget(QLabel("Cluster labels:"))
        self.stat_level = QComboBox()
        self.stat_level.addItems(["First level", "Final (leaves)"])
        self.stat_level.currentIndexChanged.connect(self.draw_stats)
        row.addWidget(self.stat_level)
        row.addStretch()
        csl.addLayout(row)
        self.p_stat = PlotWidget()
        self.t_stat = QTableWidget(0, 0)
        sp = QSplitter(Qt.Vertical)
        sp.addWidget(self.p_stat)
        sp.addWidget(self.t_stat)
        csl.addWidget(sp)
        self.tabs.addTab(cs, "Cluster comparison")
        self.t_clu = QTableWidget(0, 0)
        self.tabs.addTab(self.t_clu, "Cluster table")

        split = QSplitter(Qt.Horizontal)
        split.addWidget(scrollable(w))
        split.addWidget(self.tabs)
        split.setSizes([560, 900])
        QVBoxLayout(self).addWidget(split)

    # ------------------------------------------------------------------
    def _update_mode(self, *_):
        """Depth and minimum size only apply when clusters are divided recursively."""
        for wdg in (self.depth_lab, self.depth, self.minsize_lab, self.minsize):
            wdg.setEnabled(bool(self.mode.currentData()))

    def load_features(self, path=None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Feature file", "", FILE_FILTER)
        if not path:
            return
        try:
            a = load_array(path)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Load failed", str(e))
            return
        self.ext_F = a.data
        self.feature_path = str(path)
        self.ext_names = a.names or [f"F{i + 1}" for i in range(a.data.shape[1])]
        self.src_file.setChecked(True)
        self.feat_label.setText(f"{Path(path).name}: {a.data.shape[0]} participants x {a.data.shape[1]} features")
        self._check_counts()

    def load_clinical(self, path=None, sheet=None):
        """Read a clinical table (.csv, Excel, ...); every column can then be chosen as the variable."""
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Clinical measure file", "", CLINICAL_FILTER)
        if not path:
            return
        try:
            sheets = excel_sheets(path)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Load failed", str(e))
            return
        self.clinical_path = str(path)
        self.clin_file.setText(Path(path).name)
        self.clin_sheet.blockSignals(True)
        self.clin_sheet.clear()
        self.clin_sheet.addItems(sheets)
        if sheet is not None and sheet in sheets:
            self.clin_sheet.setCurrentText(sheet)
        elif len(sheets) > 1:                   # the first sheet that holds numbers
            for sh in sheets:
                try:
                    t = read_table(path, sh)
                except Exception:  # noqa: BLE001
                    continue
                if any(pd_numeric(t[c]).notna().any() for c in t.columns):
                    self.clin_sheet.setCurrentText(sh)
                    break
        self.clin_sheet.blockSignals(False)
        for wdg in (self.sheet_label, self.clin_sheet):
            wdg.setVisible(bool(sheets))
        self._read_sheet(self.clin_sheet.currentText() if sheets else None)

    def _sheet_changed(self, *_):
        if self.clinical_path and self.clin_sheet.count():
            self._read_sheet(self.clin_sheet.currentText())

    def _read_sheet(self, sheet):
        try:
            t = read_table(self.clinical_path, sheet)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Load failed", str(e))
            return
        self.clinical_table, self.clinical_sheet = t, sheet
        cols = [str(c) for c in t.columns]
        numeric = [c for c in cols if pd_numeric(t[c]).notna().any()]
        text = [c for c in cols if c not in numeric]
        keep_var, keep_id = self.clin_col.currentText(), self.id_col.currentText()
        for cb in (self.clin_col, self.id_col):
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(cols)
        self.clin_col.setCurrentText(keep_var if keep_var in cols else (numeric or cols)[0])
        hint = [c for c in cols if any(h in c.lower() for h in ID_HINTS)]
        names = self._participant_names()
        best = best_id_column(names, t, text + [c for c in cols if c not in text]) if names else None
        self.id_col.setCurrentText(keep_id if keep_id in cols else best or (hint or text or cols)[0])
        for cb in (self.clin_col, self.id_col):
            cb.blockSignals(False)
        self._clin_col_changed()

    def _clinical_values(self):
        """(values in participant order, participant names); raises ValueError when they cannot be had."""
        t = self.clinical_table
        if t is None:
            raise ValueError("Load a clinical measure first. Clustering selects features against a clinical "
                             "measure that is distinct from the task parameters.")
        col = self.clin_col.currentText()
        vals = pd_numeric(t[col]).to_numpy(dtype=np.float64)
        if np.isnan(vals).all():
            raise ValueError(f"The column '{col}' holds no numbers. Choose the clinical variable in 'Variable'.")
        names = self._participant_names()
        part = getattr(self, "_row_part", None) if self.src_pid.isChecked() and names is not None else None
        if part is not None and len(part) != len(names):
            part = None
        people = list(dict.fromkeys(part)) if part is not None else None
        if self.match_id.isChecked():
            if names is None:
                raise ValueError("Matching by ID needs the participants: run or reload the functional network "
                                 "analysis, or load a feature file, first.")
            ids = t[self.id_col.currentText()].tolist()
            if people is not None and len(people) < len(names):     # several rows per participant
                v, self._match = match_values(people, ids, vals, self.combine.currentData())
                vals = np.asarray(v)[[people.index(p) for p in part]]
            else:
                vals, self._match = match_values(names, ids, vals, self.combine.currentData())
        else:
            self._match = None
            if people is not None and len(people) < len(names) and len(vals) == len(people):
                vals = vals[[people.index(p) for p in part]]        # one value per participant, in order
        return vals, names

    def _participant_names(self):
        """Participant names in feature order, or None when they are not known yet."""
        try:
            return list(self._features()[2])
        except ValueError:          # no features yet; the participants may still be known
            res = self.state.pipeline
            return list(res.participants) if res is not None and self.src_pid.isChecked() else None

    def _clin_col_changed(self, *_):
        self._check_counts()

    def _check_counts(self):
        """Refresh the clinical values for the current participants and say what is wrong, if anything."""
        if self.clinical_table is None:
            return
        danger = theme.color("danger")
        try:
            y, names = self._clinical_values()
        except ValueError as e:
            self.clinical = None
            self.clin_label.setText(f"<span style='color:{danger}'>{e}</span>")
            return
        self.clinical = y
        how = f", matched by {self.id_col.currentText()}" if self.match_id.isChecked() else ", in row order"
        m = getattr(self, "_match", None)
        if m and m["repeated"]:
            how += f"; {m['repeated']} participant(s) on several rows"
            if m["differ"]:
                how += f", {m['differ']} with different values: {self.combine.currentText().lower()}"
        msg = f"{len(y)} values ({self.clin_col.currentText()}{how})."
        if m and m["shared"]:
            n = sum(len(g) for g in m["shared"])
            msg += (f"  <span style='color:{danger}'>{n} participants share rows with another one (e.g. "
                    f"{', '.join(m['shared'][0][:3])}), so they get the same value. If they are different "
                    f"recordings, choose an ID column that tells them apart.</span>")
        if names is not None and len(names) != len(y):
            msg += f"  <span style='color:{danger}'>Mismatch: {len(names)} participants in the features.</span>"
        else:
            gone = np.flatnonzero(np.isnan(y))
            if len(gone):
                who = [names[i] if names is not None else f"row {i + 1}" for i in gone[:6]]
                msg += (f"  <span style='color:{danger}'>{len(gone)} missing: {', '.join(who)}"
                        f"{' …' if len(gone) > 6 else ''}.</span>")
        self.clin_label.setText(msg)

    def _features(self):
        if self.src_file.isChecked():
            if self.ext_F is None:
                raise ValueError("Load a feature file, or choose activation coefficients from the functional network analysis.")
            n = self.ext_F.shape[0]
            names = [p.name for p in self.state.participants][:n]
            if len(names) != n:
                names = [f"P{i + 1}" for i in range(n)]
            return self.ext_F, self.ext_names, names
        res = self.state.pipeline
        if res is None:
            raise ValueError("Run the functional network analysis first, or load a feature file.")
        rows = self.row_axes()
        key = (id(res), tuple(rows))
        if self._shape_cache and self._shape_cache[0] == key:
            return self._shape_cache[1]
        if rows == default_rows(res) or not rows and not self.row_boxes:
            F, fn = res.activation_features()
            if F.shape[1] == 0:
                raise ValueError("The functional network analysis has no activation coefficients (dimensionality "
                                 "reduction was off). Rerun it with dimensionality reduction, or load a feature file.")
            names = list(res.participants)
            part = [res.recordings[r] for r, _ in res.trial_of] if res.trial_of else names
        else:
            F, fn, names, part = shape_features(res, rows)
        self._row_part = part
        out = (F, fn, names)
        self._shape_cache = (key, out)
        return out

    def row_axes(self):
        """Dimensions of the activation coefficients chosen for the rows, in tensor order."""
        return [a for a, cb in self.row_boxes.items() if cb.isChecked()]

    def _set_row_axes(self):
        """Offer the dimensions of the current analysis; keep the choice where it still applies."""
        res = self.state.pipeline
        old = self.row_axes() if self.row_boxes else None
        while self.rows_layout.count():
            w = self.rows_layout.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.row_boxes = {}
        try:
            axes = available_axes(res) if res is not None else []
        except Exception:                 # reloaded results without the network grid: default rows only
            axes = []
        want = self._pending_rows or old or default_rows(res)
        self._pending_rows = None
        for a in axes:
            cb = QCheckBox(a)
            cb.setChecked(a in want)
            cb.setToolTip("Tick the dimensions that run along the rows; the others are flattened into the "
                          "columns (feature names join their labels with '|').")
            cb.toggled.connect(self._rows_changed)
            self.rows_layout.addWidget(cb)
            self.row_boxes[a] = cb
        self._shape_cache = None

    def _rows_changed(self, *_):
        self._shape_cache = None
        self._show_shape()
        self._check_counts()

    def _show_shape(self):
        try:
            F, fn, names = self._features()
        except ValueError as e:
            self.feat_label.setText(f"<span style='color:{theme.color('danger')}'>{e}</span>")
            return
        rows = self.row_axes()
        cols = [a for a in self.row_boxes if a not in rows]
        what = " × ".join(rows) if rows else "participants"
        self.feat_label.setText(f"Activation coefficients: {F.shape[0]:,} rows ({what}) × {F.shape[1]:,} "
                                f"features{' (' + ' × '.join(['model'] + cols) + ')' if self.row_boxes else ''}")

    def on_pipeline(self):
        self.src_pid.setChecked(True)
        self._set_row_axes()
        self._show_shape()
        if self.clinical_table is None and getattr(self.state, "demo_clinical", None):
            self.load_clinical(self.state.demo_clinical)
        self._check_counts()

    def config(self):
        return NICFConfig(p_value=self.pcut.value(), n_null=self.nperm.value(), discrete=self.discrete.isChecked(),
                          standardise=self.standard.isChecked(),
                          recursive=self.mode.currentData(), max_depth=self.depth.value(),
                          min_size=self.minsize.value(), **self._advanced)

    def current_settings(self):
        src = "file" if self.src_file.isChecked() else "functional_networks"
        return settings_io.nicf_section(self.config(), src, self.feature_path if src == "file" else None,
                                        self.clinical_path, self.clin_col.currentText() or None,
                                        self.clinical_sheet,
                                        self.id_col.currentText() if self.match_id.isChecked() else None,
                                        self.combine.currentData(),
                                        self.row_axes() if self.src_pid.isChecked() and self.row_boxes else None)

    def apply_settings(self, d):
        cfg = settings_io.nicf_config(d)
        self.pcut.setValue(cfg.p_value)
        self.discrete.setChecked(cfg.discrete)
        self.standard.setChecked(cfg.standardise)
        self.mode.setCurrentIndex(self.mode.findData(cfg.recursive))
        self.depth.setValue(cfg.max_depth)
        self.minsize.setValue(cfg.min_size)
        self.nperm.setValue(int(cfg.n_null))
        self._advanced = {k: getattr(cfg, k) for k in ("seed", "n_eff", "matlab_compat")}
        missing = []
        if d.get("features_source") == "file" and d.get("feature_file"):
            if Path(d["feature_file"]).is_file():
                self.load_features(d["feature_file"])
            else:
                missing.append(d["feature_file"])
        else:
            self.src_pid.setChecked(True)
        if d.get("feature_rows"):
            if self.row_boxes and all(a in self.row_boxes for a in d["feature_rows"]):
                for a, cb in self.row_boxes.items():
                    cb.setChecked(a in d["feature_rows"])
            else:
                self._pending_rows = list(d["feature_rows"])
        if d.get("clinical_file"):
            if Path(d["clinical_file"]).is_file():
                self.load_clinical(d["clinical_file"], d.get("clinical_sheet"))
                i = self.clin_col.findText(d.get("clinical_column") or "")
                if i >= 0:
                    self.clin_col.setCurrentIndex(i)
                j = self.id_col.findText(d.get("clinical_id_column") or "")
                if j >= 0:
                    self.id_col.setCurrentIndex(j)
                self.match_id.setChecked(j >= 0)
                k = self.combine.findData(d.get("clinical_repeated_rows") or "mean")
                self.combine.setCurrentIndex(max(k, 0))
            else:
                missing.append(d["clinical_file"])
        return missing

    def run(self):
        try:
            F, fn, pn = self._features()
            y, _ = self._clinical_values()
            if len(y) != F.shape[0]:
                raise ValueError(f"The clinical measure has {len(y)} values but there are {F.shape[0]} "
                                 "participants. Tick 'Match rows to participants by ID column' if the file lists "
                                 "other participants, another order, or several rows per participant.")
            gone = np.flatnonzero(np.isnan(y))
            if len(gone):
                raise ValueError(f"The clinical variable '{self.clin_col.currentText()}' is missing for "
                                 f"{len(gone)} participant(s): " + ", ".join(str(pn[i]) for i in gone[:10])
                                 + (" …" if len(gone) > 10 else "") + ". Fill in the values, or remove these "
                                 "participants.")
            self.clinical = y
            if self.discrete.isChecked():
                check_discrete_target(self.clinical)
            check_null_size(self.pcut.value(), self.nperm.value())
        except ValueError as e:
            QMessageBox.warning(self, "Cannot run clustering", str(e))
            return
        cfg = self.config()
        key = self._selection_key(F, fn, pn, self.clinical, cfg)
        reuse = self.state.nicf.mrmr if self._same_selection(key, fn, pn, cfg) else None
        self._pending_key = key
        base = getattr(self.state, "pipeline_settings", None) if self.src_pid.isChecked() else None
        self._run_settings = settings_io.build(**{k: (base or {}).get(k) for k in
                                                  ("data", "preprocessing", "functional_networks")},
                                               nicf=self.current_settings())

        def job(F, fn, pn, y, cfg, reuse, progress=None, log=None, cancel=None):
            progress("Clustering" if reuse is not None else "Running clustering", None)
            return run_nicf(F, fn, pn, y, cfg, log=log, cancel=cancel, mrmr=reuse)

        start_worker(self, job, self._done, F, fn, pn, self.clinical.copy(), cfg, reuse)

    @staticmethod
    def _selection_key(F, fn, pn, y, cfg):
        """Fingerprint of everything the feature selection depends on."""
        h = hashlib.sha1()
        for a in (np.ascontiguousarray(F, dtype=np.float64), np.ascontiguousarray(y, dtype=np.float64)):
            h.update(a.tobytes())
        h.update(repr((list(map(str, fn)), list(map(str, pn)),
                       [getattr(cfg, k) for k in SELECTION_FIELDS])).encode())
        return h.hexdigest()

    def _same_selection(self, key, fn, pn, cfg):
        """True when the shown results' feature selection was made on these very inputs, so only the
        clustering needs to run again."""
        r = self.state.nicf
        if r is None:
            return False
        if self._sel_key is not None:
            return key == self._sel_key
        # results read back from an export: same features, participants, clinical values and settings
        old = settings_io.nicf_config((getattr(self.state, "nicf_settings", None) or {}).get("nicf"))
        return (list(r.feature_names) == list(map(str, fn)) and list(r.participant_names) == list(map(str, pn))
                and len(r.clinical) == len(self.clinical) and np.allclose(r.clinical, self.clinical)
                and all(getattr(old, k) == getattr(cfg, k) for k in SELECTION_FIELDS))

    def restore(self, res, settings):
        """Show NICF results read back from an export."""
        self._run_settings = settings
        self._sel_key = self._pending_key = None
        self._done(res)

    def _done(self, res):
        self.state.nicf = res
        self._sel_key = getattr(self, "_pending_key", None)
        self.state.nicf_settings = self._run_settings
        self.window().mark_done(4)
        self.draw_features()
        self.cm_level.blockSignals(True)
        self.cm_level.clear()
        self._levels = []

        def walk(nd, path):
            if nd.Vs is not None and nd.is_split:
                self._levels.append(nd)
                self.cm_level.addItem(f"Level {nd.depth}: {path} ({len(nd.members)} participants, "
                                      f"{nd.n_clusters} clusters)")
            for k, c in enumerate(nd.children):
                walk(c, f"{path}.{k + 1}" if path else f"{k + 1}")

        walk(res.tree, "")
        if not self._levels and res.tree.Vs is not None:
            self._levels.append(res.tree)
            self.cm_level.addItem("Level 0 (no division found)")
        self.cm_level.blockSignals(False)
        self.draw_comembership()
        rec = settings_io.nicf_config((self._run_settings or {}).get("nicf")).recursive
        self.p_den.draw(plot_dendrogram, res.tree, res.participant_names,
                        res.labels_final if rec else res.labels_first, res.certainty,
                        title="Divisive clustering" if rec else "Divisive clustering, first level only")
        self.stat_level.setCurrentIndex(1 if rec else 0)
        self.draw_stats()
        self.fill_cluster_table()
        self.tabs.setCurrentIndex(0)

    def on_theme(self):
        """Recolour the theme-dependent table cells and labels."""
        self._check_counts()
        if self.state.nicf is not None:
            self.draw_features()

    def draw_features(self):
        r = self.state.nicf
        m = r.mrmr
        self.p_rel.draw(plot_feature_relevance, m.relevance, r.feature_names, m.selected)
        order = np.argsort(-m.relevance)
        sel = {f: i + 1 for i, f in enumerate(m.selected)}
        self.t_feat.setRowCount(len(order))
        bold = QFont()
        bold.setBold(True)
        hl = QBrush(QColor(theme.color("highlight_soft")))
        for row, f in enumerate(order):
            vals = [r.feature_names[f], f"{m.relevance[f]:.4f}", "✔" if f in sel else "", str(sel.get(f, ""))]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if f in sel:
                    it.setFont(bold)
                    it.setBackground(hl)
                self.t_feat.setItem(row, c, it)

    def draw_comembership(self):
        r = self.state.nicf
        if r is None or not getattr(self, "_levels", None):
            return
        nd = self._levels[max(0, self.cm_level.currentIndex())]
        names = [r.participant_names[i] for i in nd.members]
        cert = nd.certainty[:, 0] if nd.certainty is not None else np.full(len(nd.members), np.nan)
        self.p_cm.draw(plot_comembership, nd.Vs, nd.labels, cert, names,
                       title=f"Aggregated co-membership (block-ordered by cluster), level {nd.depth}")

    def draw_stats(self):
        r = self.state.nicf
        if r is None:
            return
        first = self.stat_level.currentIndex() == 0
        labels = r.labels_first if first else r.labels_final
        stats = r.stats_first if first else r.stats_final
        self.p_stat.draw(plot_cluster_comparison, labels, r.clinical, stats,
                         f"Clinical measure by cluster ({'first level' if first else 'final leaves'})")
        rows = stats.get("rows", [])
        heads = {"test": "Test", "clusters": "Clusters", "n": "n", "medians": "Medians", "U": "U", "H": "H",
                 "df": "df", "p": "p", "r_rb": "Rank-biserial r"}
        cols = list(rows[0]) if rows else []
        self.t_stat.setColumnCount(len(cols))
        self.t_stat.setHorizontalHeaderLabels([heads.get(c, c) for c in cols])
        self.t_stat.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, c in enumerate(cols):
                v = row.get(c, "")
                self.t_stat.setItem(i, j, QTableWidgetItem(f"{v:.4g}" if isinstance(v, float) else str(v)))
        self.t_stat.resizeColumnsToContents()

    def fill_cluster_table(self):
        r = self.state.nicf
        heads = ["Participant", "Clinical", "Cluster (first level)", "Cluster (final)",
                 "Certainty (first level)", "Certainty (deepest split)"]
        self.t_clu.setColumnCount(len(heads))
        self.t_clu.setHorizontalHeaderLabels(heads)
        self.t_clu.setRowCount(len(r.participant_names))
        for i, nm in enumerate(r.participant_names):
            vals = [nm, f"{r.clinical[i]:.4g}", str(r.labels_first[i] + 1), str(r.labels_final[i] + 1),
                    f"{r.certainty_first[i]:.3f}", f"{r.certainty[i]:.3f}"]
            for j, v in enumerate(vals):
                self.t_clu.setItem(i, j, QTableWidgetItem(v))
        self.t_clu.resizeColumnsToContents()

    def export(self):
        if self.state.nicf is None:
            QMessageBox.information(self, "Nothing to export", "Run the clustering first.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Export folder")
        if not folder:
            return
        out = export_nicf(self.state.nicf, folder, getattr(self.state, "nicf_settings", None))
        for name, pw in [("feature_selection", self.p_rel), ("comembership", self.p_cm),
                         ("dendrogram", self.p_den), ("cluster_comparison", self.p_stat)]:
            pw.export(f"{out}/nicf_{name}")
        self.window().log(f"Clustering results exported to {out} (nicf.mat/.npz, CSV tables, nicf_metadata.json, "
                          f"nicf_settings.json, figures as PNG and SVG). File > Load settings on nicf_settings.json "
                          f"brings these results back.")
