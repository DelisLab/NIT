"""Offscreen GUI walk-through: demo data -> preprocessing -> PID -> results -> NICF -> export."""
import os, sys, time, tempfile
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_API", "pyside6")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PySide6.QtWidgets import QApplication, QMessageBox
from PySide6.QtCore import QCoreApplication

OUT = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
os.makedirs(OUT, exist_ok=True)
_errors, _hook = [], sys.excepthook          # exceptions inside Qt slots are only printed: collect them
sys.excepthook = lambda *a: (_errors.append(a[1]), _hook(*a))
app = QApplication.instance() or QApplication(sys.argv)
QMessageBox.warning = staticmethod(lambda *a, **k: print("WARNING DIALOG:", a[2] if len(a) > 2 else a))
QMessageBox.information = staticmethod(lambda *a, **k: print("INFO DIALOG:", a[2] if len(a) > 2 else a))
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
from nit_toolbox.gui.main_window import MainWindow
from nit_toolbox.gui.help_text import TIPS
w = MainWindow(); w.resize(1500, 1000); w.show()
# every option and section has a hover description
from PySide6.QtWidgets import (QAbstractButton, QAbstractSpinBox, QCheckBox, QComboBox, QGroupBox, QLineEdit,
                               QListWidget, QTableWidget, QWidget)
assert not any(w.unused_tips.values()), w.unused_tips
for _pg in w.pages:
    for _c in _pg.findChildren(QWidget):
        if not isinstance(_c, (QAbstractButton, QAbstractSpinBox, QComboBox, QLineEdit, QListWidget, QGroupBox,
                               QTableWidget)) or _c.toolTip() or type(_c).__name__ == "QToolButton":
            continue
        if isinstance(_c, QLineEdit) and isinstance(_c.parent(), QAbstractSpinBox):
            continue
        if isinstance(_c, QAbstractButton) and not _c.text() and not isinstance(_c, QCheckBox):
            continue
        raise AssertionError(f"no hover description: {type(_pg).__name__} {type(_c).__name__} "
                             f"{getattr(_c, 'text', lambda: '')() if isinstance(_c, QAbstractButton) else ''}")
assert max(len(t) for p in TIPS.values() for t in p.values()) <= 120          # pop-ups stay brief

def wait(timeout=900, win=None):
    t, idle = time.time(), None
    while True:
        QCoreApplication.processEvents()
        win_ = win or w
        if win_._worker is None and not win_.cancel_btn.isEnabled():
            idle = idle or time.time()
            if time.time() - idle > 0.3:     # idle for a while: no follow-on run queued
                return
        else:
            idle = None
        if time.time() - t > timeout:
            raise TimeoutError
        time.sleep(0.02)

def snap(name, pw):
    pw.figure.savefig(os.path.join(OUT, name + ".png"), dpi=90, bbox_inches="tight")

w.data_page.load_demo(); wait()
assert w.data_page.plot.figure.axes, "signals not previewed after loading"
w.data_page.plot.figure.clear()
w.data_page.load_all(); wait()                      # reload with row 0 already selected
assert w.data_page.plot.figure.axes, "signals not previewed after reloading"
assert w.state.participants[0].emg_trials, "data not loaded"
snap("01_data", w.data_page.plot)
# sidebar progress panel: names the step, fills, and reports the end state
assert w.run_title.text().startswith("✓ Finished: 1. Data"), w.run_title.text()
assert w.run_bar.value() == 1000 and "took" in w.run_pct.text()
from nit_toolbox.gui.workers import start_worker
_seen = []
def _slow(progress=None, log=None, cancel=None):
    for i in range(3):
        progress(f"stage {i}", i / 3)
        time.sleep(0.05)
    raise RuntimeError("boom")
_orig_on_progress = w.on_progress
w.on_progress = lambda st, f: (_orig_on_progress(st, f), _seen.append((w.run_title.text(), w.run_bar.value())))
import PySide6.QtWidgets as _qw
_warn, _qw.QMessageBox.warning = _qw.QMessageBox.warning, staticmethod(lambda *a, **k: None)
start_worker(w.pre_page, _slow, lambda out: None); wait()
_qw.QMessageBox.warning = _warn
w.on_progress = _orig_on_progress
assert w.run_title.text() == "Failed: 2. Preprocessing", w.run_title.text()
assert _seen and all(t == "Running: 2. Preprocessing" for t, _ in _seen), _seen
assert [v for _, v in _seen] == sorted(v for _, v in _seen) and _seen[-1][1] > 600   # bar fills as it runs
pp = w.pre_page
pp.mode_bands.setChecked(True)
# Beta amp+phase, LowGamma amp only
for r in range(pp.bands.rowCount()):
    name = pp.bands.item(r, 0).text()
    from PySide6.QtCore import Qt
    pp.bands.item(r, 3).setCheckState(Qt.Checked if name in ("Beta", "LowGamma") else Qt.Unchecked)
    pp.bands.item(r, 4).setCheckState(Qt.Checked if name == "Beta" else Qt.Unchecked)
pp.tn.setValue(100); pp.bin.setValue(10)
assert not pp.export_btn.isEnabled()                 # nothing preprocessed yet
pp.run(); wait()
snap("02_features", pp.plot)
# Export preprocessed data: same format as the inputs, <name>_processed
assert pp.export_btn.isEnabled()
_pre = os.path.join(OUT, "pre_export"); os.makedirs(_pre, exist_ok=True)
import PySide6.QtWidgets as _qw2
_gd = _qw2.QFileDialog.getExistingDirectory
_qw2.QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: _pre)
pp.export(); wait()
_qw2.QFileDialog.getExistingDirectory = _gd
_ps = w.state.participants
for _p in _ps:
    _f = os.path.join(_pre, os.path.splitext(os.path.basename(_p.emg_path))[0] + "_processed"
                      + os.path.splitext(_p.emg_path)[1])
    assert os.path.exists(_f), _f
assert os.path.exists(os.path.join(_pre, "nit_preprocessed.json"))
assert w.run_title.text().startswith("✓ Finished: 2. Preprocessing"), w.run_title.text()
pid = w.pid_page
npg_seed = lambda: w.nicf_page.config().seed
pid.pt["amp-amp"].setChecked(True); pid.pt["phase-phase"].setChecked(False)
pid.pt["amp-phase"].setChecked(True); pid.pt["phase-amp"].setChecked(True)
assert pid.within.isEnabled()
pid.within.setChecked(True)
assert pid.measure.currentData() == "pid" and "CMI" not in pid.config().models    # PID only by default
assert not hasattr(pid, "disc_tasks")                                          # no discrete check boxes
assert w.state.feature_sets[0].task_categories is None                         # demo Force: continuous
assert not any("discrete" in pid.tasks.item(i).text() for i in range(pid.tasks.count()))
pid.measure.setCurrentIndex(pid.measure.findData("cmi"))
assert pid.config().models == ("CMI",) and not pid.rank_s["R"].isEnabled()
assert "gccmi_ccc" in (pid.estimate() and pid.est_label.text()) and "gccmi_ccd" not in pid.est_label.text()
assert "discrete_tasks" not in pid.current_settings()
assert "Clustering" in w.nav.item(4).text() and "NICF" not in w.nav.item(4).text(), w.nav.item(4).text()
print("DISCRETE TASKS AUTO-DETECTED OK")
pid.measure.setCurrentIndex(pid.measure.findData("both"))
assert pid.config().models == ("R", "S", "UYZ", "CMI")
assert pid.config().st_spatial_consensus == "link"
assert pid.do_cd.isChecked() and pid.do_dr.isChecked()
pid.do_dr.setChecked(False); pid.do_cd.setChecked(False)
assert not pid.rank_s["R"].isEnabled() and pid.model_cb["R"].isEnabled()
pid.do_dr.setChecked(True)
assert pid.do_cd.isChecked()                          # dimensionality reduction ticks community detection
pid.do_cd.setChecked(False)
try:
    pid._validate(); raise SystemExit("manual ranks not required")
except ValueError as e:
    assert "manual ranks" in str(e)
pid.do_cd.setChecked(True)
# spatial model: no temporal rank; space-by-time: both, each manual or auto on its own
assert pid.rank_s["R"].isEnabled() and not pid.rank_t["R"].isEnabled()
pid.rank_s["R"].setValue(3); pid.rank_t["R"].setValue(2)
assert pid.config().rank_override == {"R": 3}
pid.spacetime.setChecked(True)
assert pid.rank_t["R"].isEnabled() and pid.config().rank_override == {"R": (2, 3)}
pid.rank_t["R"].setValue(0)
assert pid.config().rank_override == {"R": (0, 3)}
pid.rank_s["R"].setValue(0); pid.spatial.setChecked(True)
assert pid.config().rank_override == {} and pid.config().seed == 42 and npg_seed() == 42
assert not hasattr(pid, "seed") and not hasattr(pid, "st_consensus")
w._goto(2)
assert w.page_title.text() == "Application" and w.page_title.toolTip()
assert w.nicf_page.config().gamma == 2.0 and not hasattr(w.nicf_page, "gamma")
print("ESTIMATE:", pid.estimate())
assert not w.res_page.empty.isHidden() and w.res_page.tabs.isHidden()     # no results yet: one line, no tabs
pid.run(); wait()
res = w.state.pipeline
print("SPATIAL MODELS", {k: (m.rank, round(m.VAF, 3)) for k, m in res.models.items()})
assert "CMI" in res.models, res.models.keys()
assert any(n.startswith("CMI") for n in res.activation_features()[1])
rp = w.res_page
for i in range(rp.model.count()):
    rp.model.setCurrentIndex(i); QCoreApplication.processEvents()
    k = rp.model.currentText()
    snap(f"03_{k}_adjacency", rp.p_adj); snap(f"03_{k}_activations", rp.p_act)
assert [rp.l_atom.itemText(i) for i in range(rp.l_atom.count())][-1].startswith("CMI")
for i in range(rp.l_atom.count()):
    rp.l_atom.setCurrentIndex(i)
    for j in range(rp.l_kind.count()):
        rp.l_kind.setCurrentIndex(j); QCoreApplication.processEvents()
snap("03_layer", rp.p_layer)
_tabs = [rp.tabs.tabText(i) for i in range(rp.tabs.count())]
def _shown():
    return [rp.tabs.tabText(i) for i in range(rp.tabs.count()) if rp.tabs.isTabVisible(i)]
assert rp.empty.isHidden() and not rp.tabs.isHidden()
assert _shown() == ["Spatial modules", "Activation coefficients", "High-dimensional networks"], _shown()
assert rp.l_net.isHidden() == (rp.l_net.count() == 1)                   # single-choice selectors hidden
assert _tabs[0] == "Spatial modules" and "Rank consensus" not in _tabs and "Component networks" not in _tabs
assert _tabs[-1] == "High-dimensional networks", _tabs
npg = w.nicf_page
npg.mode.setCurrentIndex(npg.mode.findData(False))
assert not (npg.depth.isEnabled() or npg.minsize.isEnabled() or npg.depth_lab.isEnabled())   # first level only
npg.mode.setCurrentIndex(npg.mode.findData(True))
assert npg.depth.isEnabled() and npg.minsize.isEnabled()
assert npg.nperm.value() == 100 and npg.config().n_null == 100
npg.run(); wait()
r = w.state.nicf
assert not npg.p_cm.scheme.isHidden() and npg.p_stat.scheme.isHidden()     # colours only for matrices
npg.p_cm.scheme.setCurrentText("Magma"); npg.p_cm.scheme_rev.setChecked(True)
assert [a for a in npg.p_cm.figure.axes if a.images][0].images[0].get_cmap().name == "magma_r"
npg.p_cm.scheme.setCurrentText("Theme blue"); npg.p_cm.scheme_rev.setChecked(False)
print("MATRIX COLOUR SCHEME OK")
print("NICF selected", [r.feature_names[i] for i in r.mrmr.selected], "labels", r.labels_final)
snap("04_relevance", npg.p_rel); snap("04_comembership", npg.p_cm); snap("04_dendrogram", npg.p_den); snap("04_mwu", npg.p_stat)
from nit_toolbox.export import export_pipeline, export_nicf
export_pipeline(res, os.path.join(OUT, "export")); export_nicf(r, os.path.join(OUT, "export"))
print("EXPORT", sorted(os.listdir(os.path.join(OUT, "export")))[:12])
# space-time on envelope
pp.mode_env.setChecked(True); pp.tn.setValue(100); pp.bin.setValue(10); pp.run(); wait()
pid.spacetime.setChecked(True)
assert not pid.within.isEnabled()   # envelope only: no within-channel interactions
assert not pid.combo_group.isEnabled()   # combinations section off
assert pid.config().pair_types == ("amp-amp",) and pid.tasks.isEnabled()
pid.run(); wait()
res = w.state.pipeline
print("SPACETIME MODELS", {k: (m.rank, round(m.VAF, 3)) for k, m in res.models.items()})
assert "CMI" in res.models and res.models["CMI"].Acal is not None
assert _shown() == ["Spatial modules", "Temporal modules", "Activation coefficients",
                    "High-dimensional networks"], _shown()
# every figure can be enlarged into its own window and shrunk back
from nit_toolbox.gui.widgets import PlotWidget as _PW
assert all(pw.enlarge_btn.text() == "Enlarge" for pw in _PW.instances if not pw._enlarged)
_dlg = rp.p_temp.toggle_enlarge(); QCoreApplication.processEvents()
_big = _dlg.findChild(_PW)
assert _dlg.isVisible() and _big.enlarge_btn.text() == "Shrink" and _big._last[0] is rp.p_temp._last[0]
assert rp.p_temp.toggle_enlarge() is None and rp.p_temp._big is _dlg      # a second click re-uses the window
_big.toggle_enlarge(); QCoreApplication.processEvents(); QCoreApplication.sendPostedEvents(None, 0)
assert rp.p_temp._big is None
# a tall plot (e.g. activations of 176 participants) scrolls inside its tab; the window does not grow
from nit_toolbox.gui.plots import plot_message
for _pw in (rp.p_adj, rp.p_temp, rp.p_act, rp.p_layer):
    _pw.draw(plot_message, "tall", min_height=4700)
QCoreApplication.processEvents()
assert w.minimumSizeHint().height() < 1400, w.minimumSizeHint()
rp.refresh(); rp.draw_layer(); QCoreApplication.processEvents()
# networks only (no community detection or dimensionality reduction): just the networks tab
import copy
_r2 = copy.copy(res); _r2.models = {}
w.state.pipeline = _r2; rp.on_pipeline(); QCoreApplication.processEvents()
assert _shown() == ["High-dimensional networks"] and rp.model.isHidden(), _shown()
w.state.pipeline = res; rp.on_pipeline(); QCoreApplication.processEvents()
# High-dimensional networks: pick one time pair / one channel pair, or the mean
import numpy as np
from nit_toolbox.pipelines.spacetime_pid import temporal_square, time_pairs
assert not rp.l_pick.isHidden()
rp.l_part.setCurrentIndex(0); rp.l_task.setCurrentIndex(0); rp.l_net.setCurrentIndex(0); rp.l_atom.setCurrentIndex(0)
rp.l_kind.setCurrentIndex(0); QCoreApplication.processEvents()
assert rp.l_pick.count() == 1 + len(time_pairs(res.n_time)) and rp.l_pick.currentData() == -1
_st = res.thr[0][0, 0, :, :, rp.l_atom.currentData()]
_k = int(np.argmax(_st.sum(axis=1)))
rp.l_pick.setCurrentIndex(_k + 1); QCoreApplication.processEvents()
np.testing.assert_allclose(rp.p_layer.figure.axes[0].get_images()[0].get_array(), res.layout.to_square(_st[_k]))
assert "time pair" in rp.p_layer.figure.axes[0].get_title()
rp.l_kind.setCurrentIndex(1); QCoreApplication.processEvents()
assert rp.l_pick.count() == 1 + res.layout.E and rp.l_pick.currentData() == -1
_e = int(np.argmax(_st.sum(axis=0)))
rp.l_pick.setCurrentIndex(_e + 1); QCoreApplication.processEvents()
np.testing.assert_allclose(rp.p_layer.figure.axes[0].get_images()[0].get_array(), temporal_square(_st[:, _e], res.n_time))
assert "channel pair" in rp.p_layer.figure.axes[0].get_title()
snap("03_layer_spacetime_pair", rp.p_layer)
rp.model.setCurrentIndex(0); QCoreApplication.processEvents()
snap("05_st_spatial", rp.p_adj); snap("05_st_temporal", rp.p_temp); snap("05_st_activations", rp.p_act)
npg.mode.setCurrentIndex(0); npg.run(); wait()
snap("06_st_dendrogram", npg.p_den); snap("06_st_comembership", npg.p_cm)
# exports through the GUI in the night theme: settings, metadata and light PNG + SVG figures
from PySide6.QtWidgets import QFileDialog
from matplotlib.image import imread
import json
w.set_theme("dark")
ex = os.path.join(OUT, "gui_export"); os.makedirs(ex, exist_ok=True)
QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: ex)
from nit_toolbox.gui.pages.results_page import NetworkExportDialog
_d = NetworkExportDialog({"sparsified": True, "unsparsified": False, "unnormalised": True, "normalised": True})
_d.cb["sparsified"].setChecked(False)
assert not _d.buttons.button(_d.buttons.StandardButton.Ok).isEnabled()     # needs a stage
_d.cb["unsparsified"].setChecked(True)
assert _d.buttons.button(_d.buttons.StandardButton.Ok).isEnabled()
rp._network_export_options = lambda: {"sparsified": True, "unsparsified": True, "unnormalised": True,
                                      "normalised": True}
rp.export(); npg.export()

files = sorted(os.listdir(ex))
for f in ("nit_pid_settings.json", "nicf_settings.json", "nicf_metadata.json", "nicf_dendrogram.svg",
          "nicf_dendrogram.png", "R_components.svg", "R_components.png"):
    assert f in files, (f, files)
px = imread(os.path.join(ex, "nicf_dendrogram.png"))
assert px[2, 2, :3].min() > 0.9, "exported PNG is not on a light background"
st = json.load(open(os.path.join(ex, "nicf_settings.json"), encoding="utf-8"))
assert st["functional_networks"]["domain"] == "spacetime" and st["preprocessing"]["mode"] == "envelope"
assert st["data"]["participants"] and st["nicf"]["recursive"] is True and st["nicf"]["n_null"] == 100
assert "CMI" in st["functional_networks"]["models"]
import numpy as np
assert "CMI_Wb_spatial" in np.load(os.path.join(ex, "nit_pid.npz")).files
_z = np.load(os.path.join(ex, "nit_networks.npz")).files
for _k in ("R_spatial_networks", "R_spatial_networks_normalised", "R_spatial_networks_unsparsified",
           "R_temporal_networks_unsparsified_normalised", "CMI_spatial_networks_unsparsified"):
    assert _k in _z, (_k, _z)
assert "CMI_spatial_networks_normalised" not in _z
print("EXPORT FILES", files)
# save settings, change the pages, load them back
sp = os.path.join(OUT, "settings.json")
QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (sp, ""))
before = w.current_settings()
w.save_settings()
pp.mode_bands.setChecked(True); pp.lp.setValue(7); pid.spatial.setChecked(True); pid.rank_s["R"].setValue(5)
npg.depth.setValue(3); w.data_page.fs.setValue(250)
from nit_toolbox.gui.main_window import LoadDialog, MainWindow
_dialogs = []
def _accept(self):                    # accept the dialog as it opens
    _dialogs.append(self)
    return LoadDialog.Accepted
LoadDialog.exec = _accept
w.load_settings(sp)
assert _dialogs[-1].choice() == (False, [])          # keeps the files; nothing processed beside this file
after = w.current_settings()
for k in ("data", "preprocessing", "functional_networks", "nicf"):
    assert before[k] == after[k], (k, before[k], after[k])
w.set_theme("light")
print("SETTINGS ROUND TRIP OK")
# processed data come back with the settings file beside them, into a fresh window
old = w
w = MainWindow(); w.resize(1260, 700); w.show()
w.load_settings(os.path.join(_pre, "nit_preprocessed_settings.json")); wait()
assert _dialogs[-1].choice() == (True, ["preprocessed"]), _dialogs[-1].choice()
assert w.state.feature_sets and w._done == [True, True, False, False, False] and w.nav.currentRow() == 2
assert w.pid_page.features.count() and w.pid_page.estimate() is not None      # ready to run the next step
w.load_settings(os.path.join(ex, "nicf_settings.json")); wait()
assert _dialogs[-1].choice()[1] == ["pipeline", "nicf"]
a, b = old.state.pipeline, w.state.pipeline
assert list(a.models) == list(b.models) and a.n_time == b.n_time and a.layers == b.layers
for x, y in zip(a.thr + a.jmi + [r["raw"] for r in a.raw], b.thr + b.jmi + [r["raw"] for r in b.raw]):
    np.testing.assert_array_equal(x, y)
for k in a.models:
    for f in ("X", "Wi", "Wb", "Acal", "consensus_matrix", "consensus_matrix_t"):
        np.testing.assert_array_equal(getattr(a.models[k], f), getattr(b.models[k], f))
assert a.activation_features()[1] == b.activation_features()[1]
assert [w.res_page.l_part.itemText(i) for i in range(w.res_page.l_part.count())] == a.participants
assert w.res_page.p_adj.figure.axes and w.res_page.p_act.figure.axes and w.res_page.p_layer.figure.axes
assert w.nicf_page.p_den.figure.axes and w.nicf_page.cm_level.count() == old.nicf_page.cm_level.count()
np.testing.assert_array_equal(w.state.nicf.labels_final, old.state.nicf.labels_final)
assert w.state.nicf.stats_final == old.state.nicf.stats_final
w.nicf_page.run(); wait()                            # the NICF can be rerun on the reloaded components
np.testing.assert_array_equal(w.state.nicf.labels_final, old.state.nicf.labels_final)
assert "reusing the selected features" in w.logbox.toPlainText()     # unchanged selection: clustering only
w.nicf_page.standard.setChecked(not w.nicf_page.standard.isChecked())   # a clustering setting: still reused
w.nicf_page.run(); wait()
assert w.logbox.toPlainText().count("reusing the selected features") == 2
w.nicf_page.pcut.setValue(0.9); w.nicf_page.run(); wait()                 # a selection setting: full run
assert w.logbox.toPlainText().count("reusing the selected features") == 2
print("NICF CLUSTERING-ONLY RERUN OK")
# long names never widen a page
_min = [p.minimumSizeHint().width() for p in w.pages]
for cb in (w.res_page.l_part, w.res_page.l_task, w.res_page.l_pick, w.nicf_page.cm_level, w.pre_page.prev_part):
    cb.addItem("a very long participant or network name " * 6)
QCoreApplication.processEvents()
assert [p.minimumSizeHint().width() for p in w.pages] == _min, (_min, [p.minimumSizeHint().width() for p in w.pages])
w.close()
w = old
print("PROCESSED DATA RELOADED")
# continue from any saved point: the raw files alone, stages in other folders, raw files and preprocessed signals
w2 = MainWindow(); w2.show()
w2.load_settings(sp); wait(win=w2)
assert _dialogs[-1].choice() == (True, []) and _dialogs[-1].load_raw()
assert all(p.emg_trials for p in w2.state.participants) and w2._done[0] and w2.nav.currentRow() == 1
w2.close()
def _accept_elsewhere(self):          # stages saved in another folder than the settings file
    _dialogs.append(self)
    assert not self.items["pipeline"].isEnabled()
    QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: ex)
    self._choose("pipeline"); self._choose("nicf")
    assert self.items["pipeline"].isChecked() and self.items["nicf"].isChecked() and not self.load_raw()
    return LoadDialog.Accepted
LoadDialog.exec = _accept_elsewhere
w2 = MainWindow(); w2.show()
w2.load_settings(sp); wait(win=w2)
assert w2.state.pipeline is not None and w2.state.nicf is not None and w2.nav.currentRow() == 4
w2.close()
def _accept_with_raw(self):
    _dialogs.append(self)
    self.raw.setChecked(True)
    return LoadDialog.Accepted
LoadDialog.exec = _accept_with_raw
w2 = MainWindow(); w2.show()
w2.load_settings(os.path.join(_pre, "nit_preprocessed_settings.json")); wait(win=w2)
assert all(p.emg_trials for p in w2.state.participants) and w2.state.feature_sets and w2.nav.currentRow() == 2
assert w2.run_stage.text() == "Done." and w2.run_title.text().startswith("✓ Finished"), w2.run_stage.text()
assert w2._worker is None and not w2.cancel_btn.isEnabled()
w2.close()
LoadDialog.exec = _accept
print("RESUME FROM ANY STAGE OK")
assert not _errors, _errors
print("GUI SMOKE OK ->", OUT)
# page screenshots
for i in range(5):
    w.nav.setCurrentRow(i); QCoreApplication.processEvents()
    w.grab().save(os.path.join(OUT, f"page_{i + 1}.png"))
print("SCREENSHOTS SAVED")
# File > Reset to start: a fresh window with nothing loaded and default settings
assert w.state.participants and w.state.pipeline is not None
w.pid_page.spacetime.setChecked(True)
_theme = w.theme_mode
_new = w.reset_all(confirm=False)
QCoreApplication.processEvents()
assert _new is not None and _new is not w and _new.isVisible()
assert not _new.state.participants and _new.state.pipeline is None and _new.state.feature_sets is None
assert _new.pid_page.spatial.isChecked() and _new.pid_page.measure.currentData() == "pid"
assert _new.nav.currentRow() == 0 and _new.theme_mode == _theme
assert any(a.text().startswith("Reset to start") for a in _new.menuBar().actions()[0].menu().actions())
print("RESET OK")
