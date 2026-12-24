"""Main window: step navigator, pages, log and progress."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QActionGroup, QDesktopServices, QGuiApplication, QIcon, QPixmap
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QButtonGroup, QCheckBox, QDialog, QDialogButtonBox,
                               QDockWidget, QGroupBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit,
                               QProgressBar, QPushButton, QScrollArea, QSplitter, QStackedWidget, QTabWidget,
                               QVBoxLayout, QWidget)

from .. import __version__
from .. import reload
from .. import settings as settings_io
from . import theme
from .widgets import PlotWidget, shrinkable
from .workers import start_worker
from .pages.data_page import DataPage
from .pages.nicf_page import NICFPage
from .pages.pid_page import PIDPage
from .pages.preprocess_page import PreprocessPage
from .pages.results_page import ResultsPage

STEPS = [("Data", "Load signals and task parameters."),            # title, hover description
         ("Preprocessing", "Extract amplitude and phase features."),
         ("Application", "Build the networks and extract their components."),
         ("Results", "View components, activations and networks."),
         ("Clustering", "Select features and cluster participants.")]

ICON_DIR = Path(__file__).resolve().parents[1] / "resources" / "icon"
ICON = str(ICON_DIR / "nit_black.ico")          # exe and default window icon


def logo_path(theme_name, ext="png"):
    """Black logo for the day theme, white logo for the night theme."""
    return str(ICON_DIR / f"nit_{'white' if theme_name == 'dark' else 'black'}.{ext}")
JNE = "https://doi.org/10.1088/1741-2552/ac5150"
ELIFE = "https://doi.org/10.7554/eLife.87651"
ISCIENCE = "https://www.cell.com/iscience/fulltext/S2589-0042(24)02840-2"
NETN = "https://direct.mit.edu/netn/article/doi/10.1162/NETN.a.597/138006"
# chronological; the toolbox's own papers, with links
REFERENCES = [
    ("Ó'Reilly D, Delis I. A network information theoretic framework to characterise muscle synergies in space and time. Journal of Neural Engineering. 2022 Feb 1;19(1):016031.", JNE),
    ("O'Reilly D, Delis I. Dissecting muscle synergies in the task space. eLife. 2024 Feb 26;12:RP87651.", ELIFE),
    ("O'Reilly D, Shaw W, Hilt P, de Castro Aguiar R, Astill SL, Delis I. Quantifying the diverse contributions of hierarchical muscle interactions to motor function. iScience. 2025 Jan;28(1):111613.", ISCIENCE),
    ("O'Reilly D, Delis I. A network-information cluster framework for targeted identification of motor function biomarkers. Network Neuroscience. 2026 Nov 4;10(4):1099-1123.", NETN),
]

ABOUT = f"""<h3>Network-Information Toolbox (NIT) {__version__}</h3>
<p>NIT implements the Network-Information Framework: functional networks of multichannel time series built with
partial information decomposition (spatial and space-by-time), task-irrelevant networks from the Gaussian-copula
conditional mutual information, and the Network-Information Cluster Framework.</p>
<p><b>References</b><br>
<a href="{JNE}">Ó'Reilly D, Delis I. A network information theoretic framework to characterise muscle synergies in space and time. Journal of Neural Engineering. 2022 Feb 1;19(1):016031.</a><br>
<a href="{ELIFE}">O'Reilly D, Delis I. Dissecting muscle synergies in the task space. eLife. 2024 Feb 26;12:RP87651.</a><br>
<a href="{ISCIENCE}">O'Reilly D, Shaw W, Hilt P, de Castro Aguiar R, Astill SL, Delis I. Quantifying the diverse contributions of hierarchical muscle interactions to motor function. iScience. 2025 Jan;28(1):111613.</a><br>
<a href="{NETN}">O'Reilly D, Delis I. A network-information cluster framework for targeted identification of motor function biomarkers. Network Neuroscience. 2026 Nov 4;10(4):1099-1123.</a></p>"""


@dataclass
class AppState:
    participants: list = field(default_factory=list)
    fs: float = 1000.0
    preprocess_config: object = None
    feature_sets: list | None = None
    pipeline: object = None
    nicf: object = None
    demo_clinical: str | None = None
    # settings that produced the current results (written next to exports)
    data_settings: dict | None = None
    preprocess_settings: dict | None = None
    pipeline_settings: dict | None = None
    nicf_settings: dict | None = None


class LoadDialog(QDialog):
    """What to bring in with a settings file: its participant files and the processed data beside it."""

    def __init__(self, path, files, gone, found, take_files, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Load settings")
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(f"Settings: {path.name}"))
        self.files = self.raw = None
        if files:
            self.files = c = QCheckBox(f"Participant list ({len(files)})" +
                                       (f", {len(gone)} file(s) not found" if gone else ""))
            c.setChecked(take_files)
            c.setToolTip("Replace the current participant list. Unticked: keep your current files.")
            lay.addWidget(c)
            self.raw = r = QCheckBox("Load the participant data now (raw files)")
            r.setToolTip("Read the participant files, as 'Load data' on the Data page does, so you can run "
                         "preprocessing next. Not needed to continue from processed data.")
            r.setEnabled(take_files and not gone)
            lab = QLabel("Some files were not found: fix the list on the Data page first." if gone else
                         "Needed only to run preprocessing again.")
            lab.setProperty("role", "note")
            lab.setContentsMargins(24, 0, 0, 4)
            lay.addWidget(r)
            lay.addWidget(lab)
            def files_toggled(on):
                r.setEnabled(on and not gone)
                if not on:
                    r.setChecked(False)
            c.toggled.connect(files_toggled)
        g = QGroupBox("Load processed data (continue from where it was saved)")
        g.setToolTip("Processed data found beside the settings file. 'Choose folder' looks for it elsewhere.")
        gl = QVBoxLayout(g)
        self.items, self.notes, self.folders, self._need, self._home = {}, {}, {}, {}, path.parent
        for key, (title, need, lost) in found.items():
            c = QCheckBox(title)
            c.setToolTip("Required files: " + ", ".join(need))
            row = QHBoxLayout()
            row.addWidget(c, 1)
            b = QPushButton("Choose folder…")
            b.setToolTip(f"Choose the folder that holds {', '.join(need)}.")
            b.clicked.connect(lambda _=False, k=key: self._choose(k))
            row.addWidget(b)
            lab = QLabel()
            lab.setProperty("role", "note")
            lab.setContentsMargins(24, 0, 0, 4)
            lab.setWordWrap(True)
            gl.addLayout(row)
            gl.addWidget(lab)
            self.items[key], self.notes[key], self._need[key] = c, lab, need
            self._set(key, path.parent, lost)
            c.toggled.connect(self._default_raw)
        lay.addWidget(g)
        self._default_raw()
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.button(QDialogButtonBox.Ok).setText("Load")
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        lay.addWidget(box)

    def _set(self, key, folder, lost):
        c = self.items[key]
        self.folders[key] = Path(folder)
        c.setEnabled(not lost)
        c.setChecked(not lost)
        where = "" if Path(folder) == self._home else f" (in {folder})"
        self.notes[key].setText(("Not found: " + ", ".join(lost)) if lost else ", ".join(self._need[key]) + where)

    def _choose(self, key):
        d = QFileDialog.getExistingDirectory(self, "Folder with " + self._need[key][0], str(self.folders[key]))
        if d:
            self._set(key, d, reload.find(d)[key][2])

    def _default_raw(self, *_):
        """Raw files only when no processed data is being loaded (it is not needed after that)."""
        if self.raw is not None and self.raw.isEnabled():
            self.raw.setChecked(not any(c.isChecked() for c in self.items.values()))

    def choice(self):
        """(replace the participant list?, kinds of processed data to load)"""
        return (bool(self.files and self.files.isChecked()),
                [k for k, c in self.items.items() if c.isChecked()])

    def load_raw(self):
        return bool(self.raw is not None and self.raw.isChecked() and self.files.isChecked())

    def folder_of(self):
        return dict(self.folders)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Network-Information Toolbox (NIT) {__version__}")
        self.setWindowIcon(QIcon(ICON))
        self._fit_to_screen()
        self.state = AppState()
        self._worker = None

        self.stack = QStackedWidget()
        self.data_page = DataPage(self.state)
        self.pre_page = PreprocessPage(self.state)
        self.pid_page = PIDPage(self.state)
        self.res_page = ResultsPage(self.state)
        self.nicf_page = NICFPage(self.state)
        self.pages = (self.data_page, self.pre_page, self.pid_page, self.res_page, self.nicf_page)
        from .help_text import TIPS, apply_tips
        self.unused_tips = {}
        for p, key in zip(self.pages, ("data", "pre", "pid", "res", "nicf")):
            self.unused_tips[key] = apply_tips(p, TIPS[key])     # hover descriptions
        for p in self.pages:
            shrinkable(p)
            self.stack.addWidget(p)
            for name in ("load_btn", "run_btn"):          # the main action on each page
                if hasattr(p, name):
                    getattr(p, name).setProperty("primary", True)
        self._done = [False] * len(STEPS)
        for sb in self.stack.findChildren(QAbstractSpinBox):    # QSS padding does not reach the text
            sb.lineEdit().setTextMargins(4, 0, 0, 0)

        # sidebar: brand, steps, theme switch
        side = QFrame()
        side.setObjectName("Sidebar")
        side.setFixedWidth(232)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(14, 18, 14, 14)
        sl.setSpacing(4)
        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)
        self.logo = logo = QLabel()
        logo.setFixedSize(34, 34)
        self._set_logo()
        brand = QLabel("NIT")
        brand.setObjectName("Brand")
        brand_row.addWidget(logo)
        brand_row.addWidget(brand, 1)
        sub = QLabel(f"Network-Information Toolbox · v{__version__}")
        sub.setObjectName("BrandSub")
        sub.setWordWrap(True)
        sl.addLayout(brand_row)
        sl.addWidget(sub)
        sl.addSpacing(18)
        lab = QLabel("WORKFLOW")
        lab.setObjectName("SectionLabel")
        sl.addWidget(lab)
        self.nav = QListWidget()
        self.nav.setObjectName("Nav")
        self.nav.setFocusPolicy(Qt.NoFocus)
        self.nav.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.nav.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        for i, (title, desc) in enumerate(STEPS):
            it = QListWidgetItem()
            it.setToolTip(desc)
            self.nav.addItem(it)
        self._update_nav()
        sl.addWidget(self.nav, 1)
        # run progress, always visible beside the steps
        self.run_box = QFrame()
        self.run_box.setObjectName("RunBox")
        rb = QVBoxLayout(self.run_box)
        rb.setContentsMargins(12, 10, 12, 12)
        rb.setSpacing(6)
        rl_ = QLabel("PROGRESS")
        rl_.setObjectName("SectionLabel")
        self.run_title = QLabel("No run in progress")
        self.run_title.setObjectName("RunTitle")
        self.run_title.setWordWrap(True)
        self.run_bar = QProgressBar()
        self.run_bar.setObjectName("RunBar")
        self.run_bar.setRange(0, 1000)
        self.run_bar.setValue(0)
        self.run_bar.setTextVisible(False)
        self.run_pct = QLabel("")
        self.run_pct.setObjectName("RunPct")
        self.run_stage = QLabel("")
        self.run_stage.setProperty("role", "status")
        self.run_stage.setWordWrap(True)
        for wdg in (rl_, self.run_title, self.run_bar, self.run_pct, self.run_stage):
            rb.addWidget(wdg)
        self.run_box.setToolTip("Progress of the current run.")
        sl.addWidget(self.run_box)
        self._run_step = None
        self._run_t0 = None
        self._run_failed = False
        self._run_timer = QTimer(self)
        self._run_timer.setInterval(1000)
        self._run_timer.timeout.connect(self._update_run_time)
        # page header + pages
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(24, 18, 20, 8)
        rl.setSpacing(10)
        head = QWidget()
        head.setObjectName("PageHeader")
        hrow = QHBoxLayout(head)
        hrow.setContentsMargins(0, 0, 0, 0)
        hl = QVBoxLayout()
        hl.setSpacing(2)
        self.page_title = QLabel()
        self.page_title.setObjectName("PageTitle")
        hl.addWidget(self.page_title)
        hrow.addLayout(hl, 1)
        self.reset_btn = QPushButton("Reset view")
        self.reset_btn.setToolTip("Restore this page's layout. Settings and results are kept.")
        self.reset_btn.clicked.connect(self.reset_view)
        hrow.addWidget(self.reset_btn, 0, Qt.AlignTop)
        self._view0 = {}                  # page index -> initial splitter proportions and tabs
        rl.addWidget(head)
        rl.addWidget(self.stack, 1)
        self.nav.currentRowChanged.connect(self._goto)
        self.nav.setCurrentRow(0)

        central = QWidget()
        h = QHBoxLayout(central)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        h.addWidget(side)
        h.addWidget(right, 1)
        self.setCentralWidget(central)

        # log + progress dock
        dock = QDockWidget("Activity", self)
        self.log_dock = dock
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        dw = QWidget()
        dw.setObjectName("LogPanel")
        dl = QVBoxLayout(dw)
        dl.setContentsMargins(12, 4, 12, 10)
        dl.setSpacing(6)
        row = QHBoxLayout()
        self.status = QLabel("Ready")
        self.status.setProperty("role", "status")
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        self.bar.setFixedWidth(320)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel)
        row.addWidget(self.status, 1)
        row.addWidget(self.bar)
        row.addSpacing(6)
        row.addWidget(self.cancel_btn)
        dl.addLayout(row)
        self.logbox = QPlainTextEdit()
        self.logbox.setObjectName("Log")
        self.logbox.setReadOnly(True)
        self.logbox.setMaximumBlockCount(5000)
        self.logbox.setMinimumHeight(36)
        dl.addWidget(self.logbox)
        dock.setWidget(dw)
        self.addDockWidget(Qt.BottomDockWidgetArea, dock)
        self.resizeDocks([dock], [self._log_height()], Qt.Vertical)

        m = self.menuBar().addMenu("&File")
        a = QAction("Load demo cohort", self)
        a.triggered.connect(lambda: (self.nav.setCurrentRow(0), self.data_page.load_demo()))
        m.addAction(a)
        m.addSeparator()
        a = QAction("Save settings…", self)
        a.setShortcut("Ctrl+S")
        a.setToolTip("Save every page's settings to a JSON file")
        a.triggered.connect(self.save_settings)
        m.addAction(a)
        a = QAction("Load settings…", self)
        a.setShortcut("Ctrl+O")
        a.setToolTip("Load settings and, if present in the same folder, the processed data")
        a.triggered.connect(self.load_settings)
        m.addAction(a)
        m.addSeparator()
        a = QAction("Reset to start…", self)
        a.setShortcut("Ctrl+Shift+N")
        a.setToolTip("Clear all data, results and settings")
        a.triggered.connect(self.reset_all)
        m.addAction(a)
        m.addSeparator()
        a = QAction("Quit", self)
        a.setShortcut("Ctrl+Q")
        a.triggered.connect(self.close)
        m.addAction(a)
        vm = self.menuBar().addMenu("&View")
        tm = vm.addMenu("Theme")
        self.theme_actions = QActionGroup(self)
        for mode, text in (("light", "Day (light)"), ("dark", "Night (dark)")):
            a = QAction(text, self, checkable=True)
            a.setData(mode)
            a.triggered.connect(lambda _=False, md=mode: self.set_theme(md))
            self.theme_actions.addAction(a)
            tm.addAction(a)
        vm.addAction(dock.toggleViewAction())
        corner = QWidget()
        corner.setObjectName("ThemeToggle")
        cl = QHBoxLayout(corner)
        cl.setContentsMargins(0, 2, 10, 2)
        cl.setSpacing(0)
        self.theme_buttons = QButtonGroup(self)
        for mode, text, tip in (("light", "☀ Day", "Day (light) theme"), ("dark", "☾ Night", "Night (dark) theme")):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setProperty("toggle", mode)
            b.setToolTip(tip)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, m=mode: self.set_theme(m))
            b.setObjectName("theme_" + mode)
            self.theme_buttons.addButton(b)
            cl.addWidget(b)
        self._theme_corner = corner
        self.menuBar().setCornerWidget(corner, Qt.TopRightCorner)
        corner.show()
        hm = self.menuBar().addMenu("&Help")
        for text, url in REFERENCES:
            a = QAction(text, self)
            a.setToolTip(url)
            a.triggered.connect(lambda _=False, u=url: QDesktopServices.openUrl(QUrl(u)))
            hm.addAction(a)
        hm.addSeparator()
        a = QAction("About / references", self)
        a.triggered.connect(lambda: QMessageBox.about(self, "About NIT", ABOUT))
        hm.addAction(a)

        self.theme_mode = theme.saved_mode()
        self._sync_theme_controls()
        self.log("Network-Information Toolbox (NIT) ready. Start on the Data page, or use File > Load demo cohort.")

    # ------------------------------------------------------------------
    def _fit_to_screen(self):
        """Start at 1400 x 900, or smaller when the screen is."""
        screen = QGuiApplication.primaryScreen()
        a = screen.availableGeometry() if screen else None
        self.small_screen = a is not None and (a.width() < 1400 or a.height() < 930)
        self.resize(min(1400, a.width() - 20) if a else 1400, min(900, a.height() - 50) if a else 900)

    def _log_height(self):
        return 110 if self.small_screen else 180

    def _update_nav(self):
        for i, (title, _) in enumerate(STEPS):
            mark = "✓" if self._done[i] else str(i + 1)
            self.nav.item(i).setText(f"{mark}    {title}")

    def mark_done(self, step, done=True):
        self._done[step] = done
        self._update_nav()

    def _goto(self, row):
        if row < 0:
            return
        self.stack.setCurrentIndex(row)
        if row not in self._view0:      # record the layout once the page has been laid out
            QTimer.singleShot(0, lambda r=row: self._record_view(r))
        self.page_title.setText(STEPS[row][0])
        self.page_title.setToolTip(STEPS[row][1])

    def _set_logo(self):
        """Sidebar logo and window icon in the colours of the current theme."""
        screen = QGuiApplication.primaryScreen()
        dpr = screen.devicePixelRatio() if screen else 1.0
        pm = QPixmap(logo_path(theme.current())).scaled(round(34 * dpr), round(34 * dpr),
                                                        Qt.KeepAspectRatio, Qt.SmoothTransformation)
        pm.setDevicePixelRatio(dpr)
        self.logo.setPixmap(pm)
        icon = QIcon(logo_path(theme.current(), "ico"))
        self.setWindowIcon(icon)
        app = QApplication.instance()
        if app is not None:
            app.setWindowIcon(icon)

    def _record_view(self, row):
        if row in self._view0:
            return
        page = self.pages[row]
        splits = [(sp, list(sp.sizes())) for sp in page.findChildren(QSplitter)]
        tabs = [(tw, tw.currentIndex()) for tw in page.findChildren(QTabWidget)]
        self._view0[row] = (splits, tabs)

    def reset_view(self):
        """Restore the current page's view (layout, scrolling, tabs, plot zoom); keeps all settings and results."""
        row = self.stack.currentIndex()
        page = self.pages[row]
        splits, tabs = self._view0.get(row, ([], []))
        for sp, sizes in splits:
            total, now = sum(sizes), sum(sp.sizes())
            if total > 0 and now > 0:       # same proportions in the current window size
                sp.setSizes([round(v * now / total) for v in sizes])
        for tw, i in tabs:
            tw.setCurrentIndex(i)
        for sa in page.findChildren(QScrollArea):
            for bar in (sa.verticalScrollBar(), sa.horizontalScrollBar()):
                bar.setValue(bar.minimum())
        for pw in page.findChildren(PlotWidget):
            pw.reset_view()
        if self.log_dock.isFloating():
            self.log_dock.setFloating(False)
        self.log_dock.show()
        self.resizeDocks([self.log_dock], [self._log_height()], Qt.Vertical)
        self.status.setText(f"{STEPS[row][0]}: view reset")

    def _sync_theme_controls(self):
        for b in self.theme_buttons.buttons():
            b.setChecked(b.objectName() == "theme_" + self.theme_mode)
        for a in self.theme_actions.actions():
            a.setChecked(a.data() == self.theme_mode)

    def set_theme(self, mode):
        self.theme_mode = mode
        theme.save_mode(mode)
        self._sync_theme_controls()
        self.apply_theme()

    def apply_theme(self):
        app = QApplication.instance()
        if app is None:
            return
        theme.apply(app, self.theme_mode)
        self._set_logo()
        from shiboken6 import isValid
        for pw in list(PlotWidget.instances):
            if isValid(pw):                  # closed enlarged-figure windows are gone
                pw.retheme()
            else:
                PlotWidget.instances.discard(pw)
        for p in self.pages:
            if hasattr(p, "on_theme"):
                p.on_theme()

    # ------------------------------------------------------------------
    def current_settings(self):
        return settings_io.build(data=self.data_page.current_settings(),
                                 preprocessing=self.pre_page.current_settings(),
                                 functional_networks=self.pid_page.current_settings(),
                                 nicf=self.nicf_page.current_settings())

    def reset_all(self, confirm=True):
        """Replace this window by a fresh one: data, results and every setting back to the start.
        The theme and the window's position and size are kept. Returns the new window (None if cancelled)."""
        if self._worker is not None:
            QMessageBox.information(self, "Analysis running",
                                    "Cancel the running analysis before resetting.")
            return None
        if confirm and QMessageBox.question(
                self, "Reset to start",
                "Clear all loaded data and results and return every page to its starting settings?\n\n"
                "Anything not exported or saved will be lost.",
                QMessageBox.Reset | QMessageBox.Cancel, QMessageBox.Cancel) != QMessageBox.Reset:
            return None
        new = MainWindow()
        new.setGeometry(self.geometry())
        if self.isMaximized():
            new.showMaximized()
        else:
            new.show()
        app = QApplication.instance()
        app._nit_window = new             # keep the new window alive
        self.close()
        self.deleteLater()
        new.log("Reset to start: all data, results and settings cleared.")
        return new

    def save_settings(self):
        d = self.current_settings()
        if d["preprocessing"] is None:
            QMessageBox.warning(self, "Invalid settings", "A band on the Preprocessing page has invalid limits; "
                                "fix it before saving.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save settings", "nit_settings.json",
                                              "Settings (*.json)")
        if not path:
            return
        try:
            settings_io.write(path, d)
        except OSError as e:
            QMessageBox.warning(self, "Save failed", str(e))
            return
        self.log(f"Settings saved to {path}.")

    def load_settings(self, path=None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Load settings", "", "Settings (*.json)")
        if not path:
            return
        try:
            d = settings_io.read(path)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Load failed", str(e))
            return
        if self._worker is not None:
            QMessageBox.information(self, "Analysis running", "Wait for the running step or cancel it first.")
            return
        files = (d.get("data") or {}).get("participants") or []
        gone = [f for e in files for f in (e["time_series_file"], e.get("task_file"))
                if f and not Path(f).is_file()]
        found = reload.find(Path(path).parent)
        available = any(not lost for _, _, lost in found.values())
        take_files, keys, raw, folders = False, [], False, Path(path).parent
        if files or available:
            dlg = LoadDialog(Path(path), files, gone, found, not self.state.participants, self)
            if dlg.exec() != QDialog.Accepted:
                return
            take_files, keys = dlg.choice()
            raw, folders = dlg.load_raw(), dlg.folder_of()
        missing, applied = [], []
        if d.get("data"):
            if take_files:
                missing += gone
                for i in range(len(self._done)):
                    self.mark_done(i, False)
            self.data_page.apply_settings(d["data"], participants=take_files)
            applied.append("data")
        for key, page, name in (("preprocessing", self.pre_page, "preprocessing"),
                                ("functional_networks", self.pid_page, "application")):
            if d.get(key):
                page.apply_settings(d[key])
                applied.append(name)
        if d.get("nicf"):
            missing += self.nicf_page.apply_settings(d["nicf"])
            applied.append("Clustering")
        self.log(f"Settings loaded from {path} ({', '.join(applied) or 'nothing to apply'}; written by NIT "
                 f"{d.get('toolbox_version', '?')}).")
        if not keys:
            names = "; ".join(f"{t}: {', '.join(f)}" for t, f, _ in found.values())
            self.log("No processed data loaded: run each step to apply the settings."
                     + ("" if available else f" To reload results, keep these files beside the settings file. {names}."))
        if missing:
            self.log("Files not found: " + "; ".join(missing))
            if not keys:                    # results can be viewed without the original files
                QMessageBox.warning(self, "Some files not found", "These files listed in the settings were not "
                                    "found:\n\n" + "\n".join(missing[:15]) + ("\n…" if len(missing) > 15 else ""))
        self._loaded_settings = d
        reload_job = (lambda: start_worker(self.res_page, reload.load, self._processed_loaded, folders, keys)) \
            if keys else None
        if raw:                         # the participant files first; the processed data after them
            self._after_data = reload_job
            self.data_page.load_all()
        elif reload_job:
            reload_job()

    def _processed_loaded(self, out):
        """Put reloaded processed data in place, earliest step first."""
        d, nicf = self._loaded_settings, self.nicf_page
        from_file = nicf.src_file.isChecked() and nicf.ext_F is not None
        if "preprocessed" in out:
            fsets, st = out["preprocessed"]
            same = [p.name for p in self.state.participants] == [e["name"] for e in st["data"]["participants"]]
            # the participants these data are of (kept when the same files were just read)
            self.data_page.apply_settings(st["data"], participants=not same)
            self.state.fs = self.data_page.fs.value()
            self.mark_done(0)
            self.pre_page.restore(fsets, st)
            if d.get("functional_networks"):           # its feature and task lists exist only now
                self.pid_page.apply_settings(d["functional_networks"])
        if "pipeline" in out:
            self.state.pipeline, self.state.pipeline_settings = out["pipeline"]
            res = self.state.pipeline
            self.log(f"Results: {len(res.participants)} participant(s), {len(res.task_names)} task parameter(s), "
                     f"{len(res.networks)} network(s); components: {', '.join(res.models) or 'none in this export'}.")
            if d.get("functional_networks") not in (None, self.state.pipeline_settings["functional_networks"]):
                self.log("Note: these results were made with the Application settings in nit_pid_settings.json, "
                         "which differ from the settings file you loaded.")
            self._show_pipeline()
            self.pid_page.refresh_reuse(True)       # continue from these networks, without the data
            if not res.activation_features()[0].shape[1]:
                self.log("No components in these results yet: on the Application page, 'Use the computed "
                         "networks' runs community detection and dimensionality reduction on them.")
            if from_file:
                nicf.src_file.setChecked(True)
        if "nicf" in out:
            nicf.restore(*out["nicf"])
        if "nicf" in out:
            row = 4
        elif "pipeline" in out:
            row = 3 if self.state.pipeline.activation_features()[0].shape[1] else 2
        else:
            row = 2
        self.nav.setCurrentRow(row)

    def log(self, msg):
        self.logbox.appendPlainText(str(msg))

    def on_progress(self, stage, frac):
        self.status.setText(stage)
        self.run_stage.setText(stage)
        if frac < 0:
            for b in (self.bar, self.run_bar):
                b.setRange(0, 0)          # busy indicator while the stage has no fraction
            self._run_frac = None
        else:
            v = int(1000 * min(max(frac, 0), 1))
            for b in (self.bar, self.run_bar):
                b.setRange(0, 1000)
                b.setValue(v)
            self._run_frac = v / 10
        self._update_run_time()

    @staticmethod
    def _fmt_time(sec):
        sec = int(sec)
        return f"{sec // 3600}:{sec // 60 % 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60}:{sec % 60:02d}"

    def _update_run_time(self):
        if self._run_t0 is None:
            return
        el = time.monotonic() - self._run_t0
        f = getattr(self, "_run_frac", None)
        txt = f"{f:.0f}%  ·  " if f is not None else "working…  ·  "
        txt += f"elapsed {self._fmt_time(el)}"
        if f is not None and 3 <= f < 100 and el > 5:
            txt += f"  ·  ~{self._fmt_time(el * (100 - f) / f)} left"
        self.run_pct.setText(txt)

    def _run_started(self, worker):
        page = getattr(worker, "page", None)
        idx = self.stack.indexOf(page) if page is not None else -1
        self._run_step = idx if idx >= 0 else self.nav.currentRow()
        self._run_t0 = time.monotonic()
        self._run_frac = 0.0
        self._run_failed = False
        self.run_title.setText(f"Running: {self._run_step + 1}. {STEPS[self._run_step][0]}")
        self.run_box.setProperty("state", "running")
        self.run_bar.setRange(0, 1000)
        self.run_bar.setValue(0)
        self.run_stage.setText("Starting…")
        self._update_run_time()
        self._run_timer.start()
        self._repolish(self.run_box)

    def _run_ended(self):
        self._run_timer.stop()
        if self._run_t0 is None:
            return
        el = self._fmt_time(time.monotonic() - self._run_t0)
        name = f"{self._run_step + 1}. {STEPS[self._run_step][0]}"
        self.run_bar.setRange(0, 1000)
        if self._run_failed:
            cancelled = self._run_failed == "Cancelled."
            self.run_title.setText(f"{'Cancelled' if cancelled else 'Failed'}: {name}")
            self.run_stage.setText("Cancelled." if cancelled else "See the Activity log for the error.")
            self.run_box.setProperty("state", "failed")
        else:
            self.run_bar.setValue(1000)
            self.run_title.setText(f"✓ Finished: {name}")
            self.run_stage.setText("Done.")
            self.run_box.setProperty("state", "done")
        self.run_pct.setText(f"took {el}")
        self._run_t0 = None
        self._repolish(self.run_box)

    @staticmethod
    def _repolish(w):
        for x in [w] + w.findChildren(QWidget):
            x.style().unpolish(x)
            x.style().polish(x)

    def on_failed(self, msg):
        self._run_failed = msg or True
        self._after_data = self._next_run = None    # a reload waiting on this data load is dropped
        self.log(f"Error: {msg}")
        if msg != "Cancelled.":
            QMessageBox.warning(self, "Error", msg)

    def set_busy(self, busy, worker=None):
        self._worker = worker if busy else None
        self.cancel_btn.setEnabled(busy)
        for p in (self.data_page, self.pre_page, self.pid_page, self.nicf_page):
            for b in ("load_btn", "run_btn"):
                if hasattr(p, b):
                    getattr(p, b).setEnabled(not busy)
        self.pre_page.update_export(busy)
        if busy:
            self._run_started(worker)
        else:
            self.bar.setRange(0, 1000)
            self.bar.setValue(0)
            self.status.setText("Ready")
            self._run_ended()
            then, self._next_run = getattr(self, "_next_run", None), None
            if then:
                QTimer.singleShot(0, then)

    def cancel(self):
        if self._worker:
            self._worker.cancel()
            self.status.setText("Cancelling…")

    # navigation hooks
    def data_loaded(self):
        self.mark_done(0)
        self.pre_page.on_data_loaded()
        self.nav.setCurrentRow(1)
        # the next run (processed data to reload) starts once this run has fully ended (set_busy(False))
        self._next_run, self._after_data = getattr(self, "_after_data", None), None

    def preprocessing_done(self):
        self.mark_done(1)
        self.pid_page.on_preprocessed()

    def pipeline_done(self):
        res = self.state.pipeline
        what = ("Community detection and dimensionality reduction" if "components" in res.timings
                else "Functional network analysis")
        self.log(f"{what} finished in {res.timings.get('total', 0):.1f} s.")
        self._show_pipeline()

    def _show_pipeline(self):
        self.mark_done(2)
        self.mark_done(3)
        self.pid_page.refresh_reuse()
        self.res_page.on_pipeline()
        self.nicf_page.on_pipeline()
        self.nav.setCurrentRow(3)
