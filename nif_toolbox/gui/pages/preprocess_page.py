"""Step 2: envelope / frequency-band (amplitude & phase) preprocessing."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QHeaderView, QLabel,
                               QMessageBox, QPushButton, QRadioButton, QSpinBox, QSplitter, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from ... import settings as settings_io
from ...preprocessing.signals import DEFAULT_BANDS, Band, PreprocessConfig, preprocess
from ..plots import plot_features_preview
from ..widgets import CheckList, PlotWidget, group, scrollable
from ..workers import start_worker
from ...export import export_preprocessed, processed_name


class PreprocessPage(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self._pending_channels = None     # channel names from loaded settings, applied when data arrive
        controls = QWidget()
        cl = QVBoxLayout(controls)

        g, lay = group("Signal representation", QVBoxLayout)
        self.mode_env = QRadioButton("Envelope: full-wave amplitude + zero-phase Butterworth low-pass")
        self.mode_bands = QRadioButton("Frequency bands: band-pass, Hilbert amplitude |z| and/or phase z/|z|")
        self.mode_none = QRadioButton("Use signals as loaded (already preprocessed)")
        self.mode_env.setChecked(True)
        bg = QButtonGroup(self)
        for b in (self.mode_env, self.mode_bands, self.mode_none):
            bg.addButton(b)
            lay.addWidget(b)
            b.toggled.connect(self._mode_changed)
        cl.addWidget(g)

        self.env_box, f = group("Envelope options")
        self.lp = QDoubleSpinBox()
        self.lp.setRange(0.1, 5000)
        self.lp.setValue(20)
        self.lp.setSuffix(" Hz")
        self.order = QSpinBox()
        self.order.setRange(1, 10)
        self.order.setValue(4)
        self.env_amp = QComboBox()
        self.env_amp.addItem("Rectified full wave |x|", "rectified")
        self.env_amp.addItem("Hilbert amplitude of the full wave |hilbert(x)|", "hilbert")
        self.env_amp.addItem("None (low-pass the raw signal)", "none")
        self.ds = QDoubleSpinBox()
        self.ds.setRange(0, 100000)
        self.ds.setValue(0)
        self.ds.setSpecialValueText("off")
        self.ds.setSuffix(" Hz")
        # in processing order: rectify -> low-pass -> downsample
        f.addRow("1. Full-wave amplitude (rectification)", self.env_amp)
        f.addRow("2. Low-pass cut-off", self.lp)
        f.addRow("    Filter order (zero-phase)", self.order)
        f.addRow("3. Downsample to", self.ds)
        cl.addWidget(self.env_box)

        self.band_box, bl = group("Frequency bands (4th-order zero-phase Butterworth)", QVBoxLayout)
        self.phase2d = QCheckBox("Combine cos φ and sin φ into one 2-variable phase source")
        self.phase2d.setChecked(True)
        bl.addWidget(self.phase2d)
        amp_row = QHBoxLayout()
        amp_row.addWidget(QLabel("Band amplitude:"))
        self.band_amp = QComboBox()
        self.band_amp.addItem("Hilbert amplitude |z|", "hilbert")
        self.band_amp.addItem("Rectified band waveform |x_band|", "rectified")
        amp_row.addWidget(self.band_amp)
        amp_row.addWidget(QLabel("Filter:"))
        self.band_filter = QComboBox()
        self.band_filter.addItem("Butterworth band-pass", "bandpass")
        self.band_filter.addItem("Butterworth high-pass + low-pass", "hp_lp")
        amp_row.addWidget(self.band_filter)
        amp_row.addStretch()
        bl.addLayout(amp_row)
        self.bands = QTableWidget(0, 5)
        self.bands.setHorizontalHeaderLabels(["Band", "Low (Hz)", "High (Hz)", "Amplitude", "Phase"])
        self.bands.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.bands.setMinimumHeight(220)
        bl.addWidget(self.bands)
        row = QHBoxLayout()
        for text, fn in [("Add band", lambda: self._add_band(Band("New", 1, 2))),
                         ("Add full wave", lambda: self._add_band(Band("Full", 0, 0))),
                         ("Remove band", self._remove_band), ("Paper defaults", self._defaults)]:
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        bl.addLayout(row)
        cl.addWidget(self.band_box)
        self._defaults()

        g, f = group("Trial alignment (required for space-time analysis)")
        self.tn = QSpinBox()
        self.tn.setRange(0, 1_000_000)
        self.tn.setSpecialValueText("off")
        self.bin = QSpinBox()
        self.bin.setRange(0, 100000)
        self.bin.setSpecialValueText("off")
        self.peak = QCheckBox("Peak-normalise amplitude features per channel across trials")
        f.addRow("Time-normalise trials to (points, cubic spline)", self.tn)
        f.addRow("Integrate in bins of (samples, trapz)", self.bin)
        f.addRow(self.peak)
        cl.addWidget(g)

        g, gl = group("Channels to include", QVBoxLayout)
        self.channels = CheckList()
        self.channels.setMaximumHeight(160)
        gl.addWidget(self.channels)
        cl.addWidget(g)

        self.run_btn = QPushButton("Run preprocessing")
        self.run_btn.clicked.connect(self.run)
        cl.addWidget(self.run_btn)
        self.export_btn = QPushButton("Export preprocessed data…")
        self.export_btn.clicked.connect(self.export)
        self.export_btn.setEnabled(False)
        cl.addWidget(self.export_btn)
        cl.addStretch()

        right = QWidget()
        rl = QVBoxLayout(right)
        sel = QHBoxLayout()
        self.prev_part = QComboBox()
        self.prev_chan = QComboBox()
        self.prev_part.currentIndexChanged.connect(self.preview)
        self.prev_chan.currentIndexChanged.connect(self.preview)
        sel.addWidget(self.prev_part)
        sel.addWidget(self.prev_chan)
        sel.addStretch()
        rl.addLayout(sel)
        self.plot = PlotWidget(height=5)
        rl.addWidget(self.plot)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(scrollable(controls))
        split.addWidget(right)
        split.setSizes([480, 700])
        QVBoxLayout(self).addWidget(split)
        self._mode_changed()

    # ------------------------------------------------------------------
    def _add_band(self, b: Band):
        r = self.bands.rowCount()
        self.bands.insertRow(r)
        self.bands.setItem(r, 0, QTableWidgetItem(b.name))
        self.bands.setItem(r, 1, QTableWidgetItem(str(b.low)))
        self.bands.setItem(r, 2, QTableWidgetItem(str(b.high)))
        for c, v in ((3, b.amplitude), (4, b.phase)):
            it = QTableWidgetItem()
            it.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            it.setCheckState(Qt.Checked if v else Qt.Unchecked)
            self.bands.setItem(r, c, it)

    def _remove_band(self):
        for r in sorted({i.row() for i in self.bands.selectedIndexes()}, reverse=True):
            self.bands.removeRow(r)

    def _defaults(self):
        self.bands.setRowCount(0)
        for n, lo, hi in DEFAULT_BANDS:
            self._add_band(Band(n, lo, hi, True, False))

    def _mode_changed(self):
        self.env_box.setVisible(self.mode_env.isChecked())
        self.band_box.setVisible(self.mode_bands.isChecked())

    def update_export(self, busy=False):
        self.export_btn.setEnabled(not busy and bool(self.state.feature_sets))

    def export(self):
        """Write every participant's preprocessed data next to a chosen folder, in each input's format."""
        from pathlib import Path
        from PySide6.QtWidgets import QFileDialog
        fsets, ps = self.state.feature_sets, self.state.participants
        if not fsets:
            QMessageBox.information(self, "Nothing to export", "Run preprocessing first.")
            return
        start = str(Path(ps[0].emg_path).parent) if ps and ps[0].emg_path else ""
        folder = QFileDialog.getExistingDirectory(self, "Folder for the preprocessed files", start)
        if not folder:
            return
        taken, clash = set(), []
        for p in ps:
            for src in (p.emg_path, p.task_path if fsets[0].task_trials is not None else None):
                if src:
                    n = processed_name(src, p.name, taken)
                    taken.add(n.lower())
                    if (Path(folder) / n).exists():
                        clash.append(n)
        clash += [n for n in ("nit_preprocessed.json", "nit_preprocessed.npz", "nit_preprocessed_settings.json")
                  if (Path(folder) / n).exists()]
        if clash and QMessageBox.question(
                self, "Replace files?",
                f"{len(clash)} file(s) already exist in this folder and will be replaced, e.g.\n\n"
                + "\n".join(clash[:5]) + ("\n…" if len(clash) > 5 else ""),
                QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel) != QMessageBox.Yes:
            return
        settings = getattr(self.state, "preprocess_settings", None)
        session = settings_io.build(data=self.state.data_settings, preprocessing=settings)

        def job(progress=None, log=None, cancel=None):
            return export_preprocessed(ps, fsets, folder, settings, progress=progress, cancel=cancel, session=session)

        def done(files):
            self.window().log(f"Preprocessed data exported to {folder}: {len(files) - 3} file(s), each in its "
                              f"input's format with _processed added to the name, plus nit_preprocessed.json "
                              f"(columns, trial lengths and settings). File > Load settings on "
                              f"nit_preprocessed_settings.json brings these data back.")

        start_worker(self, job, done)

    def on_data_loaded(self):
        self.update_export()
        ps = self.state.participants
        if ps and ps[0].channel_names:
            self.channels.set_items([(n, i) for i, n in enumerate(ps[0].channel_names)])
            self._apply_pending_channels()

    def _apply_pending_channels(self):
        if self._pending_channels is None or not self.channels.count():
            return
        names = set(self._pending_channels)
        if names & {self.channels.item(i).text() for i in range(self.channels.count())}:
            self.channels.set_checked(lambda text, _: text in names)
        self._pending_channels = None

    def current_settings(self):
        """Settings as shown on the page (None if the band table is invalid)."""
        try:
            cfg = self.config()
        except ValueError:
            return None
        chans = self.channels.checked_texts() if self.channels.count() else self._pending_channels
        return settings_io.preprocessing_section(cfg, chans)

    def apply_settings(self, d):
        cfg = settings_io.preprocess_config(d)
        {"envelope": self.mode_env, "bands": self.mode_bands, "none": self.mode_none}[cfg.mode].setChecked(True)
        self.lp.setValue(cfg.lp_cutoff)
        self.order.setValue(cfg.filter_order)
        self.env_amp.setCurrentIndex(self.env_amp.findData(cfg.envelope_amplitude if cfg.rectify else "none"))
        self.ds.setValue(cfg.downsample_fs or 0)
        self.bands.setRowCount(0)
        for b in cfg.bands:
            self._add_band(b)
        self.phase2d.setChecked(cfg.phase_2d)
        self.band_amp.setCurrentIndex(self.band_amp.findData(cfg.band_amplitude))
        self.band_filter.setCurrentIndex(self.band_filter.findData(cfg.band_filter))
        self.tn.setValue(cfg.time_normalise or 0)
        self.bin.setValue(cfg.bin_step or 0)
        self.peak.setChecked(cfg.peak_normalise)
        self._pending_channels = d.get("channels")
        self._apply_pending_channels()
        self._mode_changed()

    def config(self) -> PreprocessConfig:
        bands = []
        for r in range(self.bands.rowCount()):
            try:
                bands.append(Band(self.bands.item(r, 0).text(), float(self.bands.item(r, 1).text()),
                                  float(self.bands.item(r, 2).text()),
                                  self.bands.item(r, 3).checkState() == Qt.Checked,
                                  self.bands.item(r, 4).checkState() == Qt.Checked))
            except (ValueError, AttributeError):
                raise ValueError(f"Band row {r + 1} has invalid limits")
        mode = "envelope" if self.mode_env.isChecked() else "bands" if self.mode_bands.isChecked() else "none"
        env = self.env_amp.currentData()
        return PreprocessConfig(fs=self.state.fs, mode=mode, rectify=env != "none",
                                envelope_amplitude="hilbert" if env == "hilbert" else "rectified",
                                lp_cutoff=self.lp.value(), filter_order=self.order.value(), bands=bands,
                                downsample_fs=self.ds.value() or None, peak_normalise=self.peak.isChecked(),
                                time_normalise=self.tn.value() or None, bin_step=self.bin.value() or None,
                                phase_2d=self.phase2d.isChecked(), band_amplitude=self.band_amp.currentData(),
                                band_filter=self.band_filter.currentData())

    def run(self):
        ps = self.state.participants
        if not ps or not ps[0].emg_trials:
            QMessageBox.information(self, "No data", "Load data on the Data page first.")
            return
        try:
            cfg = self.config()
        except ValueError as e:
            QMessageBox.warning(self, "Invalid settings", str(e))
            return
        if cfg.mode == "bands" and not any(b.amplitude or b.phase for b in cfg.bands):
            QMessageBox.warning(self, "No features", "Tick Amplitude or Phase for at least one band.")
            return
        chans = self.channels.checked()
        if len(chans) < 1:
            QMessageBox.warning(self, "No channels", "Select at least one channel.")
            return
        self.state.preprocess_config = cfg
        self.state.preprocess_settings = settings_io.preprocessing_section(
            cfg, [ps[0].channel_names[c] for c in chans] if ps[0].channel_names else None)

        def job(parts, cfg, chans, progress=None, log=None, cancel=None):
            out = []
            for i, p in enumerate(parts):
                if cancel():
                    raise InterruptedError
                progress(f"Preprocessing {p.name}", i / len(parts))
                fs = preprocess(p.emg_trials, p.task_trials, p.channel_names, p.task_names, cfg, chans,
                                p.task_categories)
                out.append(fs)
            n = out[0]
            log(f"Preprocessing done: {len(n.nodes)} node(s) per participant "
                f"({len(n.features)} feature type(s) x {len(n.muscle_names)} channel(s)); "
                f"trial lengths {'equal' if n.equal_length() else 'unequal'}"
                + (f" ({len(n.trials[0])} samples)" if n.equal_length() else ""))
            return out

        start_worker(self, job, self._done, ps, cfg, chans)

    def restore(self, fsets, settings):
        """Show preprocessed data read back from an export (the participant list is already in place)."""
        self.state.preprocess_settings = settings.get("preprocessing")
        self.state.preprocess_config = settings_io.preprocess_config(self.state.preprocess_settings)
        self.state.data_settings = settings.get("data")
        self._done(fsets)

    def _done(self, fsets):
        self.state.feature_sets = fsets
        self.update_export()
        self.state.pipeline = None
        self.prev_part.blockSignals(True)
        self.prev_chan.blockSignals(True)
        self.prev_part.clear()
        self.prev_part.addItems([p.name for p in self.state.participants])
        self.prev_chan.clear()
        self.prev_chan.addItems(fsets[0].muscle_names)
        self.prev_part.blockSignals(False)
        self.prev_chan.blockSignals(False)
        self.preview()
        self.window().preprocessing_done()

    def preview(self):
        fsets = self.state.feature_sets
        if not fsets:
            return
        p = max(0, self.prev_part.currentIndex())
        m = max(0, self.prev_chan.currentIndex())
        self.plot.draw(plot_features_preview, fsets[p], 0, m)
