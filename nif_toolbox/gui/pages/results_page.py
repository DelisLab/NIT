"""Step 4: visualise dimensionality-reduction outputs and functional networks."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QMessageBox, QPushButton, QSizePolicy, QTabWidget, QVBoxLayout,
                               QWidget)

from ...export import NETWORK_EXPORT_DEFAULTS, export_pipeline
from ...pipelines.common import CMI_INDEX, needs_cmi, needs_pid
from ...pipelines.spacetime_pid import temporal_square, time_pairs
from ..plots import (plot_activation_heatmap, plot_adjacency_grid, plot_message,
                     plot_spacetime_activations, plot_temporal_modules)
from ..widgets import PlotWidget

ATOM_NAMES = ["R", "UY", "UZ", "S", "CMI (task-irrelevant)"]      # channel order of raw / thr


class NetworkExportDialog(QDialog):
    """Which versions of the functional networks (before dimensionality reduction) to export."""

    def __init__(self, opts, parent=None, unsparsified=True):
        super().__init__(parent)
        self.setWindowTitle("Export functional networks")
        lay = QVBoxLayout(self)
        self.cb = {}
        for title, items in (("Sparsification", [
                ("sparsified", "Sparsified", "After percolation thresholding."),
                ("unsparsified", "Not sparsified", "Estimates before thresholding.")]),
                ("Normalisation", [
                ("unnormalised", "Unnormalised (bits)", "Values in bits."),
                ("normalised", "Normalised by the joint MI (PID only)",
                 "PID divided by the joint mutual information. CMI stays in bits.")])):
            g = QGroupBox(title)
            g.setToolTip("Tick one or both.")
            gl = QVBoxLayout(g)
            for key, text, tip in items:
                c = QCheckBox(text)
                c.setChecked(bool(opts.get(key)))
                c.setToolTip(tip)
                c.toggled.connect(self._check)
                gl.addWidget(c)
                self.cb[key] = c
            lay.addWidget(g)
        if not unsparsified:                  # reloaded results without the estimates before thresholding
            self.cb["unsparsified"].setChecked(False)
            self.cb["unsparsified"].setEnabled(False)
            self.cb["unsparsified"].setToolTip("Not in the reloaded files.")
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)
        self._check()

    def _check(self, *_):
        ok = ((self.cb["sparsified"].isChecked() or self.cb["unsparsified"].isChecked()) and
              (self.cb["unnormalised"].isChecked() or self.cb["normalised"].isChecked()))
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(ok)

    def options(self):
        return {k: c.isChecked() for k, c in self.cb.items()}


class ResultsPage(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        self.model_lab = QLabel("Interaction type:")
        top.addWidget(self.model_lab)
        self.model = QComboBox()
        self.model.currentIndexChanged.connect(self.refresh)
        top.addWidget(self.model)
        self.summary = QLabel("")
        self.summary.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)      # never widens the window
        self.summary.setWordWrap(True)
        top.addWidget(self.summary, 1)
        self.export_btn = exp = QPushButton("Export results…")
        exp.clicked.connect(self.export)
        top.addWidget(exp)
        lay.addLayout(top)
        self.empty = QLabel("No results yet")
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setProperty("role", "status")
        lay.addWidget(self.empty, 1)

        self.tabs = QTabWidget()
        self.p_adj = PlotWidget(scroll=True)
        self.p_temp = PlotWidget(scroll=True)
        self.p_act = PlotWidget(scroll=True)
        self.tabs.addTab(self.p_adj, "Spatial modules")
        self.tabs.addTab(self.p_temp, "Temporal modules")
        self.tabs.addTab(self.p_act, "Activation coefficients")

        layer = QWidget()
        ll = QVBoxLayout(layer)
        self._sel = row = QGridLayout()         # two rows of three selectors
        row.setHorizontalSpacing(10)
        self.l_part, self.l_task, self.l_net, self.l_atom, self.l_kind = (QComboBox() for _ in range(5))
        self._l_labels = {}
        for lab, cb in [("Participant", self.l_part), ("Task", self.l_task), ("Network", self.l_net),
                        ("Quantity", self.l_atom), ("Values", self.l_kind)]:
            ql = QLabel(lab)
            self._l_labels[cb] = ql
            if cb is not self.l_kind:           # l_kind refills 'Show' first (_fill_pick), then draws
                cb.currentIndexChanged.connect(self.draw_layer)
        # space-by-time: one channel pair (temporal view) or one time pair (spatial view), or the mean
        self.l_pick_lab = QLabel("Show")
        self.l_pick = QComboBox()
        self.l_pick.setMaxVisibleItems(25)
        self.l_pick.currentIndexChanged.connect(self.draw_layer)
        self.l_kind.currentIndexChanged.connect(self._fill_pick)
        for cb in (*self._l_labels, self.l_pick):
            cb.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._place_selectors()
        ll.addLayout(row)
        self.p_layer = PlotWidget()
        ll.addWidget(self.p_layer, 1)
        self.tabs.addTab(layer, "High-dimensional networks")
        lay.addWidget(self.tabs, 1)
        self._show_results(False)

    def _place_selectors(self):
        """Selectors that offer a choice, filled row by row (three per row)."""
        for w in [x for cb, ql in self._l_labels.items() for x in (ql, cb)] + [self.l_pick_lab, self.l_pick]:
            self._sel.removeWidget(w)
        shown = [(ql, cb) for cb, ql in self._l_labels.items() if not cb.isHidden()]
        if not self.l_pick.isHidden():
            shown.append((self.l_pick_lab, self.l_pick))
        for i, (ql, cb) in enumerate(shown):
            self._sel.addWidget(ql, i // 3, 2 * (i % 3))
            self._sel.addWidget(cb, i // 3, 2 * (i % 3) + 1)
        for c in range(3):
            self._sel.setColumnStretch(2 * c + 1, 1)

    def on_pipeline(self):
        res = self.state.pipeline
        self.model.blockSignals(True)
        self.model.clear()
        self.model.addItems(list(res.models))
        self.model.blockSignals(False)
        for cb, items in [(self.l_part, res.participants), (self.l_task, res.task_names),
                          (self.l_net, [n.name for n in res.networks])]:
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(items)
            cb.blockSignals(False)
        # only the quantities that were computed (PID atoms and/or CMI)
        chans = (list(range(4)) if needs_pid(res.config.models) else []) +                 ([CMI_INDEX] if needs_cmi(res.config.models) else [])
        self.l_atom.blockSignals(True)
        self.l_atom.clear()
        for a in chans:
            self.l_atom.addItem(ATOM_NAMES[a], a)
        self.l_atom.blockSignals(False)
        self.l_kind.blockSignals(True)
        self.l_kind.clear()
        if res.config.domain == "spatial":
            for text, kind, on in (("Raw", "raw", bool(res.raw)), ("Thresholded", "thr", True),
                                   ("Factorisation input (PID / JMI; CMI in bits)", "input", res.config.factorise)):
                if on:
                    self.l_kind.addItem(text, kind)
        else:
            self.l_kind.addItems(["Spatial view (channel x channel)", "Temporal view (time x time)"])
        self.l_kind.blockSignals(False)
        spacetime = res.config.domain == "spacetime"
        self.l_pick_lab.setVisible(spacetime)
        self.l_pick.setVisible(spacetime)
        # a selector with a single choice is not needed (its value is in the plot title)
        for cb, ql in self._l_labels.items():
            ql.setVisible(cb.count() > 1)
            cb.setVisible(cb.count() > 1)
        self._place_selectors()
        has_models = bool(res.models)
        self.model_lab.setVisible(has_models)
        self.model.setVisible(has_models)
        self._show_results(True)
        self._fill_pick(draw=False)
        self.refresh()
        self.draw_layer()

    @staticmethod
    def _cols(n):
        return 3 if n in (3, 5, 6, 9) else min(4, max(1, n))

    def _grid_height(self, n):
        """Height so that every matrix is large and fully visible: one row fills the view."""
        rows = int(np.ceil(n / self._cols(n)))
        return max(420, rows * 460)

    @staticmethod
    def _heat_height(n_rows):
        return max(420, 120 + 26 * n_rows)

    def _no_components(self, text):
        for pw in (self.p_adj, self.p_temp, self.p_act):
            pw.draw(plot_message, text, min_height=300)

    def _show_results(self, on):
        """Placeholder until there are results; then only the parts this run produced."""
        self.empty.setVisible(not on)
        self.tabs.setVisible(on)
        self.export_btn.setEnabled(on)
        self.summary.setVisible(on)
        if not on:
            self.model_lab.setVisible(False)
            self.model.setVisible(False)

    def _set_tabs(self, components, temporal):
        """Show the component tabs only when dimensionality reduction ran (temporal: space-by-time)."""
        vis = {self.p_adj: components, self.p_temp: components and temporal, self.p_act: components}
        for w, on in vis.items():
            self.tabs.setTabVisible(self.tabs.indexOf(w), on)
        if not self.tabs.isTabVisible(self.tabs.currentIndex()):
            for i in range(self.tabs.count()):
                if self.tabs.isTabVisible(i):
                    self.tabs.setCurrentIndex(i)
                    break

    def showEvent(self, e):
        if self.state.pipeline is None:          # data or settings changed since the last run
            self._show_results(False)
        super().showEvent(e)

    def refresh(self):
        res = self.state.pipeline
        if res is None:
            return
        spacetime = res.config.domain == "spacetime"
        if not self.model.currentText():
            self._set_tabs(False, spacetime)
            self.summary.setText("  networks only (no community detection or dimensionality reduction)")
            self._no_components("Community detection and dimensionality reduction were off: see "
                                "'High-dimensional networks', or export the sparsified networks.")
            return
        key = self.model.currentText()
        m = res.models[key]
        rank = m.rank if not isinstance(m.rank, tuple) else f"P={m.rank[0]} temporal, N={m.rank[1]} spatial"
        self.summary.setText(f"  rank {rank} ({m.rank_source})"
                             + ("" if m.factorised else "; dimensionality reduction not run"))
        labels = res.node_labels
        n = len(labels)
        self._set_tabs(m.factorised, spacetime)
        if not m.factorised:
            self._no_components("Dimensionality reduction was not run, so there are no components. The rank "
                                "from community detection is shown above; its co-membership is in the export.")
        elif res.config.domain == "spatial":
            mats = res.component_networks(key)
            h = self._grid_height(len(mats))
            self.p_adj.draw(plot_adjacency_grid, mats, labels, max_cols=self._cols(len(mats)),
                            suptitle=f"{key}: spatial modules (W)", min_height=h)
            self.p_act.draw(plot_activation_heatmap, m.H, res.layers, res.participants, res.task_names,
                            [g.name for g in res.networks], f"{key}: activation coefficients (H)",
                            min_height=self._heat_height(len(res.participants)))
        else:
            cn = res.component_networks(key)
            ns, nt = len(cn["spatial"]), len(cn["temporal"])
            self.p_adj.draw(plot_adjacency_grid, cn["spatial"], labels, max_cols=self._cols(ns),
                            suptitle=f"{key}: spatial modules (Wb)", min_height=self._grid_height(ns))
            self.p_temp.draw(plot_temporal_modules, cn["temporal"], max_cols=self._cols(nt),
                             suptitle=f"{key}: temporal modules (Wi); diagonal = same-timepoint couplings",
                             min_height=self._grid_height(nt))
            self.p_act.draw(plot_spacetime_activations, m.Acal, res.layers, res.participants,
                            f"{key}: activation coefficients (Acal)", res.task_names,
                            [g.name for g in res.networks],
                            min_height=self._heat_height(len(res.participants)))

    def _fill_pick(self, *_, draw=True):
        """Choices for the space-by-time 'Show' box: the mean, then every time pair (spatial view)
        or every channel pair (temporal view)."""
        res = self.state.pipeline
        if res is None or res.config.domain != "spacetime":
            if draw:
                self.draw_layer()
            return
        self.l_pick.blockSignals(True)
        self.l_pick.clear()
        if self.l_kind.currentIndex() == 0:
            self.l_pick.addItem("Mean over all time pairs", -1)
            for k, (t1, t2) in enumerate(time_pairs(res.n_time)):
                self.l_pick.addItem(f"Time pair t{t1 + 1} -> t{t2 + 1}" + (" (same time)" if t1 == t2 else ""), k)
        else:
            self.l_pick.addItem("Mean over all channel pairs", -1)
            for e, lab in enumerate(res.layout.edge_labels(res.node_labels)):
                self.l_pick.addItem(f"Channel pair {lab}", e)
        self.l_pick.blockSignals(False)
        if draw:
            self.draw_layer()

    def draw_layer(self):
        res = self.state.pipeline
        if res is None or self.l_part.currentIndex() < 0:
            return
        p, c, g = self.l_part.currentIndex(), self.l_task.currentIndex(), self.l_net.currentIndex()
        a = self.l_atom.currentData()
        if a is None:
            return
        kind = self.l_kind.currentIndex()
        L = res.layout
        title = f"{res.participants[p]} | {res.task_names[c]} | {res.networks[g].name} | {ATOM_NAMES[a]}"
        if res.config.domain == "spatial":
            kind = self.l_kind.currentData()
            if kind == "raw":
                v = res.raw[p][g, c, :, a]
            elif kind == "thr":
                v = res.thr[p][g, c, :, a]
            elif a == CMI_INDEX:
                v = np.clip(np.nan_to_num(res.thr[p][g, c, :, a]), 0, None)
            else:
                with np.errstate(all="ignore"):
                    v = np.nan_to_num(res.thr[p][g, c, :, a] / res.jmi[p][g, c])
            self.p_layer.draw(plot_adjacency_grid, [(title + f" ({self.l_kind.currentText()})",
                                                     L.to_square(v))], res.node_labels, max_cols=1)
        else:
            st = res.thr[p][g, c, :, :, a]  # [time pairs, channel pairs]
            pick = self.l_pick.currentData()
            pick = -1 if pick is None else int(pick)
            if kind == 0:
                if pick < 0:
                    M, what = st.mean(axis=0), "spatial, mean over time pairs"
                else:
                    t1, t2 = time_pairs(res.n_time)[pick]
                    M, what = st[pick], f"spatial, time pair t{t1 + 1} -> t{t2 + 1}"
                self.p_layer.draw(plot_adjacency_grid, [(f"{title}\n{what}", L.to_square(M))],
                                  res.node_labels, max_cols=1)
            else:
                if pick < 0:
                    v, what = st.mean(axis=1), "temporal, mean over channel pairs"
                else:
                    v, what = st[:, pick], f"temporal, channel pair {L.edge_labels(res.node_labels)[pick]}"
                self.p_layer.draw(plot_temporal_modules, [(f"{title}\n{what}", temporal_square(v, res.n_time))],
                                  max_cols=1)

    def _network_export_options(self):
        """Ask which network versions to export; remembered for the session. None = cancelled."""
        dlg = NetworkExportDialog(getattr(self, "_net_opts", NETWORK_EXPORT_DEFAULTS), self,
                                  unsparsified=bool(self.state.pipeline.raw))
        if dlg.exec() != QDialog.Accepted:
            return None
        self._net_opts = dlg.options()
        return self._net_opts

    def export(self):
        if self.state.pipeline is None:
            QMessageBox.information(self, "Nothing to export", "Run the functional network analysis first.")
            return
        opts = self._network_export_options()
        if opts is None:
            return
        folder = QFileDialog.getExistingDirectory(self, "Export folder")
        if not folder:
            return
        out = export_pipeline(self.state.pipeline, folder, getattr(self.state, "pipeline_settings", None),
                              network_options=opts)
        for name, pw in [("components", self.p_adj), ("activations", self.p_act)]:
            pw.export(f"{out}/{self.model.currentText()}_{name}")
        versions = ", ".join(k for k, v in opts.items() if v)
        self.window().log(f"Results exported to {out} (nif_pid.mat/.npz, W and H as tensors in nif_components.mat/.npz, CSV tables, metadata, functional networks "
                          f"before dimensionality reduction ({versions}) in nif_networks.mat/.npz + "
                          f"nif_networks_edges.csv, "
                          f"nif_pid_settings.json, figures as PNG and SVG). File > Load settings on "
                          f"nif_pid_settings.json brings these results back.")
