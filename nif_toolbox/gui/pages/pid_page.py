"""Step 3 (Application): functional network analysis settings and run."""
from __future__ import annotations


from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLabel, QMessageBox,
                               QPushButton, QRadioButton, QSpinBox, QVBoxLayout, QWidget)

from ... import settings as settings_io
from ...pipelines.common import (MODEL_KEYS, MODEL_LABELS, PAIR_TYPE_LABELS, PAIR_TYPES, PID_MODELS, PIDConfig,
                                 build_networks, missing_ranks, needs_cmi, needs_pid)
from ...pipelines.run import run_components, run_pipeline
from ...pipelines.spacetime_pid import time_pairs
from ..widgets import CheckList, group, note, scrollable
from .. import theme
from ..workers import start_worker


class PIDPage(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self._pending = None      # data-dependent selections from loaded settings, applied after preprocessing
        self._advanced = {}       # settings without a control on this page (kept from a loaded file)
        w = QWidget()
        cl = QVBoxLayout(w)
        g, lay = group("Model", QVBoxLayout)
        self.model_group = g
        self.spatial = QRadioButton("Spatial")
        self.spacetime = QRadioButton("Space-by-time")
        self.spatial.setChecked(True)
        bg = QButtonGroup(self)
        for b in (self.spatial, self.spacetime):
            bg.addButton(b)
            lay.addWidget(b)
            if b is self.spatial:
                self.per_trial = QCheckBox("One network per trial (each trial estimated on its own samples)")
                self.per_trial.setContentsMargins(20, 0, 0, 0)
                pt_row = QHBoxLayout()
                pt_row.addSpacing(22)
                pt_row.addWidget(self.per_trial)
                lay.addLayout(pt_row)
        self.spacetime.toggled.connect(self._update_measure)
        self.spacetime.toggled.connect(lambda st: self.per_trial.setEnabled(not st))
        cl.addWidget(g)

        g, lay = group("Network nodes and feature combinations", QVBoxLayout)
        self.combo_group = g
        grid = QGridLayout()
        self.pt = {}
        for k, key in enumerate(PAIR_TYPES):
            cb = QCheckBox(PAIR_TYPE_LABELS[key])
            cb.setChecked(key == "amp-amp")
            cb.toggled.connect(self._update_within)
            self.pt[key] = cb
            grid.addWidget(cb, k // 2, k % 2)
        lay.addLayout(grid)
        self.cross_band = QCheckBox("Include combinations between different frequency bands")
        self.cross_band.setChecked(True)
        self.cross_band.toggled.connect(self._update_within)
        lay.addWidget(self.cross_band)
        self.within = QCheckBox("Include within-channel interactions")
        lay.addWidget(self.within)
        lay.addWidget(QLabel("Features to include:"))
        self.features = CheckList()
        self.features.setMaximumHeight(130)
        self.features.itemChanged.connect(self._update_within)
        lay.addWidget(self.features)
        cl.addWidget(g)

        g, lay = group("Task parameters", QVBoxLayout)
        self.task_group = g
        self.tasks = CheckList()
        self.tasks.setMaximumHeight(90)
        lay.addWidget(self.tasks)
        cl.addWidget(g)

        g, sl = group("Community detection and dimensionality reduction", QVBoxLayout)
        self.do_cd = QCheckBox("Network community detection")
        self.do_dr = QCheckBox("Dimensionality reduction")
        for cb in (self.do_cd, self.do_dr):
            cb.setChecked(True)
        sl.addWidget(self.do_cd)
        sl.addWidget(self.do_dr)
        self.reuse = QCheckBox("Use the computed networks (run only these steps)")
        self.reuse.setToolTip("Run community detection and dimensionality reduction on the high-dimensional "
                              "networks already computed or reloaded, without the data or preprocessing. "
                              "The network settings above are then those of the computed networks.")
        self.reuse.setVisible(False)
        self.reuse.toggled.connect(self._reuse_toggled)
        sl.addWidget(self.reuse)
        self._combo_on = True
        self.do_dr.toggled.connect(self._dr_toggled)
        self.do_cd.toggled.connect(self._update_steps)
        cl.addWidget(g)

        g, outer = group("Analysis and model ranks", QVBoxLayout)
        mrow = QHBoxLayout()
        mrow.addWidget(QLabel("Analysis:"))
        self.measure = QComboBox()
        self.measure.addItem("PID only (task-related: redundancy, synergy, unique)", "pid")
        self.measure.addItem("CMI only (task-irrelevant couplings)", "cmi")
        self.measure.addItem("PID and CMI (both, run together)", "both")
        self.measure.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.measure.setMinimumContentsLength(24)
        self.measure.currentIndexChanged.connect(self._update_measure)
        mrow.addWidget(self.measure, 1)
        outer.addLayout(mrow)
        self.rank_box = QWidget()
        grid = QGridLayout(self.rank_box)
        grid.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.rank_box)
        grid.addWidget(QLabel("<b>Type</b>"), 0, 0)
        grid.addWidget(QLabel("<b>Extract</b>"), 0, 1)
        grid.addWidget(QLabel("<b>Spatial rank</b>"), 0, 2)
        self.temporal_head = QLabel("<b>Temporal rank</b>")
        grid.addWidget(self.temporal_head, 0, 3)
        self.model_label = {}
        self.model_cb, self.rank_s, self.rank_t = {}, {}, {}
        for r, k in enumerate(MODEL_KEYS, start=1):
            self.model_label[k] = QLabel(("PID: " if k in PID_MODELS else "") + MODEL_LABELS[k])
            grid.addWidget(self.model_label[k], r, 0)
            cb = QCheckBox()
            cb.setChecked(True)                 # which rows count is set by the Analysis choice
            ss, st = QSpinBox(), QSpinBox()
            for sb in (ss, st):
                sb.setRange(0, 999)
                sb.setSpecialValueText("auto")
                sb.setMinimumWidth(80)
                sb.setMaximumWidth(140)
            self.model_cb[k], self.rank_s[k], self.rank_t[k] = cb, ss, st
            grid.addWidget(cb, r, 1)
            grid.addWidget(ss, r, 2)
            grid.addWidget(st, r, 3)
        grid.setHorizontalSpacing(18)
        grid.setColumnStretch(0, 3)
        grid.setColumnStretch(4, 1)
        cl.addWidget(g)

        row = QHBoxLayout()
        self.est_btn = QPushButton("Preview networks")
        self.est_btn.clicked.connect(self.estimate)
        self.run_btn = QPushButton("Run functional network analysis")
        self.run_btn.clicked.connect(self.run)
        row.addWidget(self.est_btn)
        row.addWidget(self.run_btn)
        row.addStretch()
        cl.addLayout(row)
        self.est_label = note("")
        cl.addWidget(self.est_label)
        cl.addStretch()
        QVBoxLayout(self).addWidget(scrollable(w))
        self._update_within()
        self._update_steps()

    def _measure_keys(self):
        m = self.measure.currentData()
        return [k for k in MODEL_KEYS if (k in PID_MODELS and m in ("pid", "both")) or
                (k not in PID_MODELS and m in ("cmi", "both"))]

    def _update_measure(self, *_):
        active = set(self._measure_keys())
        dr, st = self.do_dr.isChecked(), self.spacetime.isChecked()
        self.temporal_head.setEnabled(st)
        for k in MODEL_KEYS:
            for wdg in (self.model_label[k], self.model_cb[k]):
                wdg.setEnabled(k in active)
            # ranks only matter for dimensionality reduction; only space-by-time has a temporal rank
            self.rank_s[k].setEnabled(k in active and dr)
            self.rank_t[k].setEnabled(k in active and dr and st)

    def _dr_toggled(self, on):
        if on:
            self.do_cd.setChecked(True)       # dimensionality reduction: community detection by default
        self._update_steps()

    def _update_steps(self, *_):
        for k in MODEL_KEYS:
            for sb in (self.rank_s[k], self.rank_t[k]):
                sb.setSpecialValueText("auto" if self.do_cd.isChecked() else "set")
        self._update_measure()

    # ------------------------------------------------------------------
    def _networks(self):
        """The computed (or reloaded) result whose networks can be reused, else None."""
        res = self.state.pipeline
        return res if res is not None and res.thr else None

    def refresh_reuse(self, check=None):
        """Show the reuse option when networks exist; ``check`` sets it (e.g. after a reload)."""
        res = self._networks()
        self.reuse.setVisible(res is not None)
        if res is None:
            self.reuse.setChecked(False)
        elif check is not None:
            self.reuse.setChecked(check)
        self._reuse_toggled(self.reuse.isChecked())

    def _reuse_toggled(self, on):
        res = self._networks() if on else None
        for gb in (self.model_group, self.task_group):
            gb.setEnabled(res is None)
        self.combo_group.setEnabled(res is None and self._combo_on)
        if res is not None:
            (self.spacetime if res.config.domain == "spacetime" else self.spatial).setChecked(True)
        self.run_btn.setText("Run community detection / dimensionality reduction" if res is not None
                             else "Run functional network analysis")
        self.est_btn.setText("Show networks" if res is not None else "Preview networks")

    def showEvent(self, e):
        self.refresh_reuse()
        super().showEvent(e)

    def _directed_possible(self):
        """True when the current selection includes combinations of different features."""
        if not self.state.feature_sets:
            return False
        try:
            nets, layout = build_networks(self.state.feature_sets[0].nodes,
                                          tuple(k for k, cb in self.pt.items() if cb.isChecked()),
                                          self.features.checked(), self.cross_band.isChecked())
        except ValueError:
            return False
        return any(n.feat_a != n.feat_b for n in nets)

    def _update_within(self, *_):
        ok = self._directed_possible()
        self.within.setEnabled(ok)
        if not ok:
            self.within.setChecked(False)

    def on_preprocessed(self):
        fs = self.state.feature_sets[0]
        self.features.blockSignals(True)
        self.features.set_items([(fs.nodes[[n.feature for n in fs.nodes].index(f)].feature_label, f)
                                 for f in fs.features])
        self.features.blockSignals(False)
        cats = fs.task_categories or []
        self.tasks.set_items([(n + (f"  (discrete, {len(cats[i])} categories)" if fs.task_discrete(i) else ""), i)
                              for i, n in enumerate(fs.task_names or [])])
        has_phase = any(n.is_phase for n in fs.nodes)
        has_amp = any(not n.is_phase for n in fs.nodes)
        self.pt["amp-amp"].setChecked(has_amp)
        self.pt["phase-phase"].setChecked(has_phase and not has_amp)
        for k in ("amp-phase", "phase-amp"):
            self.pt[k].setChecked(False)
            self.pt[k].setEnabled(has_amp and has_phase)
        self.pt["amp-amp"].setEnabled(has_amp)
        self.pt["phase-phase"].setEnabled(has_phase)
        if not fs.equal_length():
            self.spatial.setChecked(True)
        # one amplitude feature per channel (envelope, or a single amplitude signal as loaded):
        # amplitude-amplitude is the only possible combination, so the section is switched off
        single = len(fs.features) == 1 and has_amp and not has_phase
        if single:
            self.pt["amp-amp"].setChecked(True)
            self.cross_band.setChecked(False)
        self._combo_on = not single
        self.combo_group.setEnabled(not single and not self.reuse.isChecked())
        self._update_within()
        self._apply_pending()

    def _apply_pending(self):
        d = self._pending
        if not d or not self.features.count():
            return
        for k, cb in self.pt.items():
            if cb.isEnabled():
                cb.setChecked(k in d["pair_types"])
        if d.get("features") is not None:
            want = {tuple(f) for f in d["features"]}
            if any(tuple(self.features.item(i).data(Qt.UserRole)) in want for i in range(self.features.count())):
                self.features.set_checked(lambda _, data: tuple(data) in want)
        if d.get("task_columns") is not None and self.tasks.count():
            want = set(d["task_columns"])
            self.tasks.set_checked(lambda _, data: data in want)
        self._update_within()
        if self.within.isEnabled():
            self.within.setChecked(bool(d.get("within_channel")))
        self._pending = None

    def current_settings(self):
        cfg = self.config()
        if not self.features.count() and self._pending:
            cfg.features, cfg.task_columns = self._pending.get("features"), self._pending.get("task_columns")
            cfg.within_channel = bool(self._pending.get("within_channel"))
        elif not self.features.count():
            cfg.features = cfg.task_columns = None
        fs = self.state.feature_sets
        return settings_io.pid_section(cfg, fs[0].task_names if fs else None)

    def apply_settings(self, d):
        cfg = settings_io.pid_config(d)
        (self.spacetime if cfg.domain == "spacetime" else self.spatial).setChecked(True)
        self.per_trial.setChecked(bool(cfg.per_trial))
        self.cross_band.setChecked(cfg.cross_band)
        has_pid, has_cmi = needs_pid(cfg.models), needs_cmi(cfg.models)
        self.measure.setCurrentIndex(self.measure.findData("both" if has_pid and has_cmi else
                                                           "cmi" if has_cmi else "pid"))
        for k in MODEL_KEYS:
            self.model_cb[k].setChecked(k in cfg.models or k not in PID_MODELS or not has_pid)
            r = cfg.rank_override.get(k)
            temporal, spatial = r if isinstance(r, tuple) else (0, r)      # stored as (temporal P, spatial N)
            self.rank_s[k].setValue(int(spatial or 0))
            self.rank_t[k].setValue(int(temporal or 0))
        self.do_dr.setChecked(cfg.factorise)
        self.do_cd.setChecked(cfg.community_detection)
        self._advanced = {k: getattr(cfg, k) for k in ("seed", "st_spatial_consensus", "matlab_compat", "link_min_nodes",
                                                        "opnmf_max_iter", "snm3f_reps", "snm3f_max_iter")}
        self._pending = {"pair_types": cfg.pair_types, "features": cfg.features,
                         "task_columns": cfg.task_columns,
                         "within_channel": cfg.within_channel}
        if self.features.count():
            self._apply_pending()
        else:
            for k, cb in self.pt.items():
                cb.setChecked(k in cfg.pair_types)

    def config(self) -> PIDConfig:
        override = {}
        for k in MODEL_KEYS:
            s, t = self.rank_s[k].value(), self.rank_t[k].value()
            if self.spacetime.isChecked():
                if s or t:
                    override[k] = (t, s)            # (temporal P, spatial N); 0 = auto
            elif s:
                override[k] = s
        return PIDConfig(
            domain="spacetime" if self.spacetime.isChecked() else "spatial",
            per_trial=self.per_trial.isChecked() and not self.spacetime.isChecked(),
            pair_types=(tuple(k for k, cb in self.pt.items() if cb.isChecked()) if self.combo_group.isEnabled()
                        else ("amp-amp",)),
            cross_band=self.cross_band.isChecked() and self.combo_group.isEnabled(),
            within_channel=self.within.isEnabled() and self.within.isChecked(),
            features=self.features.checked(), task_columns=self.tasks.checked(),
            rank_override=override,
            community_detection=self.do_cd.isChecked(),
            factorise=self.do_dr.isChecked(),
            models=tuple(k for k in self._measure_keys() if self.model_cb[k].isChecked()),
            **self._advanced)

    def _validate_reuse(self, res):
        cfg = self.config()
        if not (cfg.community_detection or cfg.factorise):
            raise ValueError("Tick network community detection and/or dimensionality reduction.")
        if not cfg.models:
            raise ValueError("Select at least one interaction type to extract.")
        lost = [MODEL_LABELS[k] for k in cfg.models if k not in res.config.models]
        if lost:
            raise ValueError(f"The computed networks do not include: {', '.join(lost)}.")
        if cfg.factorise and not cfg.community_detection:
            missing = [MODEL_LABELS[k] for k in missing_ranks(cfg)]
            if missing:
                raise ValueError("Dimensionality reduction without community detection needs manual ranks "
                                 f"(space-by-time: spatial and temporal) for: {', '.join(missing)}.")
        return cfg

    def _validate(self):
        if not self.state.feature_sets:
            raise ValueError("Run preprocessing first, reload preprocessed signals, or reload computed networks "
                             "(File > Load settings) to run community detection and dimensionality reduction.")
        cfg = self.config()
        if not cfg.pair_types:
            raise ValueError("Select at least one feature combination type.")
        if not cfg.features:
            raise ValueError("Select at least one feature.")
        if not cfg.task_columns:
            raise ValueError("Select at least one task parameter (every participant needs a task file).")
        if not cfg.models:
            raise ValueError("Select at least one interaction type to extract.")
        if cfg.factorise and not cfg.community_detection:
            missing = [MODEL_LABELS[k] for k in missing_ranks(cfg)]
            if missing:
                raise ValueError("Dimensionality reduction without community detection needs manual ranks "
                                 f"(space-by-time: spatial and temporal) for: {', '.join(missing)}.")
        if any(f.task_trials is None for f in self.state.feature_sets):
            raise ValueError("Every participant needs a task-parameter file.")
        if cfg.domain == "spacetime" and not all(f.equal_length() for f in self.state.feature_sets):
            raise ValueError("Space-by-time analysis needs equal-length trials: enable time normalisation "
                             "on the Preprocessing page.")
        nets, layout = build_networks(self.state.feature_sets[0].nodes, cfg.pair_types, cfg.features,
                                      cfg.cross_band, cfg.within_channel, cfg.domain)
        return cfg, nets, layout

    def estimate(self):
        res = self._networks() if self.reuse.isChecked() else None
        if res is not None:
            st = res.config.domain == "spacetime"
            self.est_label.setText(
                f"Computed networks: {len(res.participants)} participant(s) x {len(res.task_names)} task "
                f"parameter(s) x {len(res.networks)} network(s) of {res.layout.n} channels "
                f"({res.layout.E} edges{f', {res.n_time} time points' if st else ''}); "
                f"{'space-by-time' if st else 'spatial'}{', one network per trial' if res.trial_of else ''}; interaction types: {', '.join(res.config.models)}.")
            return None
        try:
            cfg, nets, layout = self._validate()
        except ValueError as e:
            self.est_label.setText(f"<span style='color:{theme.color("danger")}'>{e}</span>")
            return None
        nodes = self.state.feature_sets[0].nodes
        n_pairs = 0
        sizes = {}
        for net in nets:
            for _, a, b in net.compute:
                n_pairs += 1
                key = f"[{nodes[a].dim} {nodes[b].dim} 1]"
                sizes[key] = sizes.get(key, 0) + 1
        n_sets = (sum(len(f.trials) for f in self.state.feature_sets) if cfg.per_trial
                  else len(self.state.feature_sets))
        mult = len(cfg.task_columns) * n_sets
        if cfg.domain == "spacetime":
            ntp = len(time_pairs(len(self.state.feature_sets[0].trials[0])))
            mult *= ntp
        kind = "undirected, both node orders" if layout.directed else "undirected"
        if layout.within:
            kind += ", incl. within-channel"
        txt = (f"One network per trial: {n_sets:,} trials. " if cfg.per_trial else "")
        txt += (f"{len(nets)} network(s) of {layout.n} channels ({kind}): "
               f"{', '.join(n.name for n in nets[:8])}{' …' if len(nets) > 8 else ''}. ")
        if needs_pid(cfg.models):
            txt += (f"PID evaluations: {n_pairs * mult:,} "
                    f"(neural PID {', '.join(f'{k}: {v * mult:,}' for k, v in sorted(sizes.items()))}). ")
        if needs_cmi(cfg.models):
            fs0 = self.state.feature_sets[0]
            nd = sum(fs0.task_discrete(i) for i in (cfg.task_columns or []))
            txt += (f"CMI evaluations (gcmi: gccmi_ccc{', gccmi_ccd for ' + str(nd) + ' discrete task parameter(s)' if nd else ''}): "
                    f"{n_pairs * mult:,}.")
        self.est_label.setText(txt)
        return n_pairs * mult

    def run(self):
        res = self._networks() if self.reuse.isChecked() else None
        if res is not None:
            try:
                cfg = self._validate_reuse(res)
            except ValueError as e:
                QMessageBox.warning(self, "Cannot run", str(e))
                return
            self.estimate()
            start_worker(self, run_components, self._done, res, cfg)
            return
        try:
            cfg, nets, layout = self._validate()
        except ValueError as e:
            QMessageBox.warning(self, "Cannot run", str(e))
            return
        self.estimate()
        names = [p.name for p in self.state.participants]
        self._partial = None
        wk = start_worker(self, run_pipeline, self._done, self.state.feature_sets, names, cfg,
                          networks_ready=self._keep_networks)
        wk.failed.connect(self._failed_after_networks)

    def _keep_networks(self, res):
        """Worker thread: the networks are computed (rank selection and factorisation follow)."""
        self._partial = res

    def _failed_after_networks(self, msg):
        """Rank selection or factorisation was cancelled or failed: keep the computed networks."""
        res, self._partial = getattr(self, "_partial", None), None
        if res is None:
            return
        done = [k for k in res.config.models if k in res.models]
        res.models = {k: res.models[k] for k in done}
        self._done(res, finished=False)
        self.refresh_reuse(check=True)
        self.window().log("The computed networks are kept"
                          + (f" (finished: {', '.join(done)})" if done else "")
                          + ". Export them from Results, or rerun with 'Use the computed networks' "
                            "to run only community detection and dimensionality reduction.")

    def _done(self, res, finished=True):
        prior = self.state.pipeline_settings or {}
        reused = self.state.pipeline is not None and res.thr is self.state.pipeline.thr
        self.state.pipeline = res
        fs = self.state.feature_sets
        if reused:                  # same networks: their data and preprocessing records still apply
            fn = settings_io.pid_section(res.config)
            if (prior.get("functional_networks") or {}).get("task_names") is not None:
                fn["task_names"] = prior["functional_networks"]["task_names"]
            self.state.pipeline_settings = settings_io.build(
                data=prior.get("data"), preprocessing=prior.get("preprocessing"), functional_networks=fn)
        else:
            self.state.pipeline_settings = settings_io.build(
                data=self.state.data_settings, preprocessing=self.state.preprocess_settings,
                functional_networks=settings_io.pid_section(res.config, fs[0].task_names if fs else None))
        if finished:
            self.window().pipeline_done()
        else:
            self.window()._show_pipeline()
