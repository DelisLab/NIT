"""Reusable Qt widgets: matplotlib canvas with toolbar and export, helpers."""
from __future__ import annotations

import weakref

from .workers import QT_DEPRECATION  # noqa: F401  (also installs the warning filter)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QPushButton, QScrollArea, QSizePolicy,
                               QVBoxLayout, QWidget)


class PlotWidget(QWidget):
    """Matplotlib figure + navigation toolbar (hover shows values) + enlarge and save buttons.

    The last draw call is kept so the figure can be redrawn when the theme changes and
    in the enlarged window.
    """

    instances = weakref.WeakSet()

    def __init__(self, parent=None, height=5.0, scroll=False, enlarged=False):
        super().__init__(parent)
        self.setObjectName("PlotPanel")
        self.setAttribute(Qt.WA_StyledBackground, True)
        from . import plots
        self.figure = Figure(figsize=(8, height), dpi=100, facecolor=plots.SURFACE)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._last = None
        self._min_h = None
        self._scroll = scroll
        self._enlarged = enlarged
        self._big = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 6)
        lay.setSpacing(2)
        self._top = QHBoxLayout()
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self._top.addWidget(self.toolbar)
        self._top.addStretch()
        # colour scheme of the matrices (shown only when the figure has one)
        self.scheme = QComboBox()
        self.scheme.addItems(list(plots.COLOUR_SCHEMES))
        self.scheme.setToolTip("Colour scheme of the matrices in this figure")
        self.scheme_rev = QCheckBox("Reverse")
        self.scheme_rev.setToolTip("Reverse the colour scheme (low values dark, high values light, or the opposite)")
        self.scheme_label = QLabel("Colours:")
        for wdg in (self.scheme_label, self.scheme, self.scheme_rev):
            self._top.addWidget(wdg)
            wdg.setVisible(False)
        self.scheme.currentIndexChanged.connect(self._redraw)
        self.scheme_rev.toggled.connect(self._redraw)
        self.enlarge_btn = e = QPushButton("Shrink" if enlarged else "Enlarge")
        e.setToolTip("Back to the normal view (Esc or double-click)" if enlarged else
                     "Open in a large window (or double-click the figure)")
        e.clicked.connect(self.toggle_enlarge)
        self._top.addWidget(e)
        b = QPushButton("Save figure…")
        b.setToolTip("Save as PNG, SVG or PDF")
        b.clicked.connect(self.save)
        self._top.addWidget(b)
        lay.addLayout(self._top)
        if scroll:
            sa = QScrollArea()
            sa.setWidgetResizable(True)
            sa.setWidget(self.canvas)
            lay.addWidget(sa)
        else:
            lay.addWidget(self.canvas)
        self._sync_background()
        self.canvas.mpl_connect("button_press_event", self._on_click)
        PlotWidget.instances.add(self)

    def _on_click(self, event):
        if getattr(event, "dblclick", False) and not str(getattr(self.toolbar, "mode", "")):
            self.toggle_enlarge()

    def toggle_enlarge(self):
        """Enlarge: show the same figure, redrawn, in a maximised window. Shrink: close that window."""
        if self._enlarged:
            self.window().close()
            return
        if self._last is None:
            return
        if self._big is not None:
            self._big.raise_()
            self._big.activateWindow()
            return
        from PySide6.QtWidgets import QDialog
        dlg = QDialog(self.window())
        dlg.setWindowTitle("NIT - enlarged figure")
        dlg.setAttribute(Qt.WA_DeleteOnClose, True)
        dl = QVBoxLayout(dlg)
        dl.setContentsMargins(4, 4, 4, 4)
        big = PlotWidget(dlg, scroll=True, enlarged=True)
        dl.addWidget(big)
        for a, b in ((self.scheme, big.scheme), (self.scheme_rev, big.scheme_rev)):
            b.blockSignals(True)
            b.setCurrentIndex(a.currentIndex()) if a is self.scheme else b.setChecked(a.isChecked())
            b.blockSignals(False)
        fn, args, kwargs = self._last
        big.draw(fn, *args, min_height=self._min_h, **kwargs)
        self._big = dlg
        def _gone(*_, big=big):
            self._big = None
            PlotWidget.instances.discard(big)
        dlg.finished.connect(_gone)
        dlg.destroyed.connect(_gone)
        dlg.showMaximized()
        return dlg

    def draw(self, fn, *args, min_height=None, **kwargs):
        from . import plots
        self._min_h = min_height
        if min_height:
            # a tall figure scrolls inside its panel; without a scroll area it would stretch the window
            self.canvas.setMinimumHeight(int(min_height) if self._scroll else min(int(min_height), 500))
        self._last = (fn, args, kwargs)
        self._sync_background()
        self.figure.clear()
        self.figure.set_layout_engine(None)      # each plot chooses its own (tight or constrained)
        self._call(self.figure)
        self.canvas.draw_idle()

    def _call(self, fig):
        """Draw the last figure into ``fig`` in the chosen colour scheme; show the scheme choice only for
        figures with a matrix."""
        from . import plots
        fn, args, kwargs = self._last
        with plots.colour_scheme(self.scheme.currentText(), self.scheme_rev.isChecked()):
            fn(fig, *args, **kwargs)
        if fig is self.figure:
            has = any(ax.images for ax in fig.axes)
            for wdg in (self.scheme_label, self.scheme, self.scheme_rev):
                wdg.setVisible(has)

    def _redraw(self, *_):
        if self._last is None:
            return
        self.figure.clear()
        self.figure.set_layout_engine(None)
        try:
            self._call(self.figure)
        except Exception:  # noqa: BLE001
            pass
        self.canvas.draw_idle()
        big = self._big.findChild(PlotWidget) if self._big is not None else None
        if big is not None:                       # the enlarged copy follows
            big.scheme.setCurrentIndex(self.scheme.currentIndex())
            big.scheme_rev.setChecked(self.scheme_rev.isChecked())

    def _sync_background(self):
        """Figure and canvas background in the plot surface colour (the canvas shows at the edges)."""
        from . import plots
        self.figure.set_facecolor(plots.SURFACE)
        self.figure.set_edgecolor(plots.SURFACE)
        pal = self.canvas.palette()
        for role in (QPalette.Window, QPalette.Base):
            pal.setColor(role, QColor(plots.SURFACE))
        self.canvas.setPalette(pal)

    def retheme(self):
        """Recolour the toolbar icons and redraw the last figure in the current theme."""
        from . import plots
        old = self.toolbar
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self._top.replaceWidget(old, self.toolbar)
        old.deleteLater()
        self._sync_background()
        if self._last is not None:
            try:
                self._call(self.figure)
            except Exception:  # noqa: BLE001  (a stale state should not break the theme switch)
                pass
        self.canvas.draw_idle()

    def reset_view(self):
        """Undo zoom, pan and subplot adjustments: leave pan/zoom mode and redraw the last figure."""
        tb = self.toolbar
        mode = str(getattr(tb, "mode", "")).lower()
        if "pan" in mode:
            tb.pan()
        elif "zoom" in mode:
            tb.zoom()
        if self._last is not None:
            try:
                self._call(self.figure)
            except Exception:  # noqa: BLE001
                pass
        tb.update()                       # clear the back/forward history
        self.canvas.draw_idle()

    def save(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save figure", "figure.png",
                                              "PNG (*.png);;SVG (*.svg);;PDF (*.pdf)")
        if not path:
            return
        self.save_light([path])

    def save_light(self, paths, dpi=300):
        """Write the figure to each path (format from the extension), always on a light background."""
        from . import plots
        if self._last is None or plots.THEME == "light":
            for p in paths:
                self.figure.savefig(p, dpi=dpi, bbox_inches="tight")
            return
        theme = plots.THEME          # redraw on a light background for export
        try:
            plots.set_theme("light")
            fig = Figure(figsize=self.figure.get_size_inches(), dpi=100, facecolor=plots.SURFACE)
            self._call(fig)
            for p in paths:
                fig.savefig(p, dpi=dpi, bbox_inches="tight")
        finally:
            plots.set_theme(theme)

    def export(self, stem, formats=("png", "svg"), dpi=300):
        """Bulk export: ``stem``.png and ``stem``.svg on a light background; skipped if nothing is drawn."""
        if self._last is None:
            return []
        paths = [f"{stem}.{ext}" for ext in formats]
        self.save_light(paths, dpi)
        return paths


class CheckList(QListWidget):
    """List of checkable items."""

    def set_items(self, items, checked=True):
        self.clear()
        for text, data in items:
            it = QListWidgetItem(text)
            it.setData(Qt.UserRole, data)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if checked else Qt.Unchecked)
            self.addItem(it)

    def checked(self):
        return [self.item(i).data(Qt.UserRole) for i in range(self.count())
                if self.item(i).checkState() == Qt.Checked]

    def checked_texts(self):
        return [self.item(i).text() for i in range(self.count()) if self.item(i).checkState() == Qt.Checked]

    def set_checked(self, keep):
        """Tick exactly the items for which ``keep(text, data)`` is true."""
        for i in range(self.count()):
            it = self.item(i)
            it.setCheckState(Qt.Checked if keep(it.text(), it.data(Qt.UserRole)) else Qt.Unchecked)


def group(title, layout_cls=QFormLayout):
    g = QGroupBox(title)
    lay = layout_cls(g)
    return g, lay


def note(text):
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setProperty("role", "note")
    return lab


def shrinkable(root):
    """Let every drop-down list get narrower than its longest entry (participant names and the like would
    otherwise widen the window past the screen); the opened list still shows entries in full."""
    for cb in root.findChildren(QComboBox):
        cb.setMinimumWidth(80)                  # the style sheet (theme.py) sets the same
        cb.view().setTextElideMode(Qt.ElideNone)
        cb.installEventFilter(_PopupWidth(cb))
    for sa in root.findChildren(QScrollArea):
        if sa.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff and sa.widget() is not None:
            sa.setMinimumWidth(sa.widget().minimumSizeHint().width() + 24)


class _PopupWidth(QObject):
    """Widen the opened list of a drop-down to its longest entry."""

    def eventFilter(self, cb, e):
        if e.type() in (QEvent.MouseButtonPress, QEvent.KeyPress) and cb.count():
            view = cb.view()
            limit = cb.screen().availableGeometry().width() // 2
            view.setMinimumWidth(min(limit, max(cb.width(), view.sizeHintForColumn(0) + 32)))
        return False


def scrollable(widget):
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    sa.setWidget(widget)
    sa.setMinimumWidth(widget.minimumSizeHint().width() + 24)
    return sa
