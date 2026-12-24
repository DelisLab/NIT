"""Light and dark themes: colour tokens, Qt palette, style sheet and plot colours.

The theme is "light" or "dark", saved in QSettings. Widgets that cannot be styled by the style sheet alone (plots, coloured
table cells, inline rich text) read their colours from ``color()`` and are redrawn
by ``MainWindow.apply_theme``.
"""
from __future__ import annotations

import os
import tempfile

from PySide6.QtCore import QSettings
from PySide6.QtGui import QColor, QPalette

MODES = ("light", "dark")

TOKENS = {
    "light": dict(
        bg="#f4f5f7", surface="#ffffff", surface2="#f7f8fa", sidebar="#eceef2", hover="#e4e7ec",
        border="#dde0e6", border2="#c6cad2", text="#16181c", text2="#555b65", muted="#8a909a",
        accent="#2a6fdb", accent_hover="#225fc0", accent_press="#1c4fa1", on_accent="#ffffff",
        accent_soft="#e3edfc", select_text="#0f2f66", danger="#c23434", success="#1d8a52",
        highlight_soft="#fde8de", scroll="#c3c7cf", scroll_hover="#a5aab4",
    ),
    "dark": dict(
        bg="#141518", surface="#1c1e22", surface2="#212328", sidebar="#17181b", hover="#2a2d33",
        border="#2d3036", border2="#3d414a", text="#e7e9ec", text2="#a4aab4", muted="#767c87",
        accent="#3a78e6", accent_hover="#4a86ee", accent_press="#2f66c8", on_accent="#ffffff",
        accent_soft="#1f3253", select_text="#dbe7ff", danger="#f07070", success="#4cc788",
        highlight_soft="#4a2c1e", scroll="#3b3f47", scroll_hover="#50555f",
    ),
}

# plot colours per theme (see plots.py for their roles)
PLOT = {
    "light": dict(
        CATEGORICAL=["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"],
        OTHER="#898781",
        SEQ_STEPS=["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
        INK="#16181c", INK2="#52514e", MUTED="#898781", GRID="#e1e0d9", AXIS="#c3c2b7",
        SURFACE="#ffffff", BASE="#c3c2b7",
    ),
    "dark": dict(
        CATEGORICAL=["#4a90e8", "#f07c4c", "#2cc08a", "#f0b020", "#ee8fb3", "#3aad3a", "#8b7cf0", "#f06060"],
        OTHER="#8d939c",
        SEQ_STEPS=["#1c1e22", "#1c2b42", "#1e3c66", "#23518f", "#2d6bbb", "#4a8ae0", "#7cb0f2", "#c0dafc"],
        INK="#e7e9ec", INK2="#a4aab4", MUTED="#767c87", GRID="#2d3036", AXIS="#454a54",
        SURFACE="#1c1e22", BASE="#4b505a",
    ),
}

_current = "light"


def current():
    """The theme in use: 'light' or 'dark'."""
    return _current


def color(name):
    return TOKENS[_current][name]


def saved_mode():
    m = QSettings("NIT", "NIT").value("theme", None)
    if m is None:                       # carry over the choice saved under the toolbox's old name
        m = QSettings("NIF Toolbox", "NIF Toolbox").value("theme", "light")
    return m if m in MODES else "light"


def save_mode(mode):
    QSettings("NIT", "NIT").setValue("theme", mode)


def resolve(mode):
    return mode if mode in MODES else "light"


def _icons(t, name):
    """SVG arrows and check/radio indicators in the theme's colours, cached in a temp folder."""
    d = os.path.join(tempfile.gettempdir(), "nit_theme", name)
    os.makedirs(d, exist_ok=True)
    chev = ('<path d="M{0}" fill="none" stroke="{1}" stroke-width="1.6" stroke-linecap="round" '
            'stroke-linejoin="round"/>')
    down, up = "3 5.5 L7 9.5 L11 5.5", "3 8.5 L7 4.5 L11 8.5"
    box = '<rect x="1" y="1" width="16" height="16" rx="4" fill="{0}" stroke="{1}" stroke-width="{2}"/>'
    tick = ('<path d="M5 9.2 L7.8 12 L13 6.2" fill="none" stroke="{0}" stroke-width="2" '
            'stroke-linecap="round" stroke-linejoin="round"/>')
    dash = '<path d="M5.5 9 H12.5" stroke="{0}" stroke-width="2" stroke-linecap="round"/>'
    ring = '<circle cx="9" cy="9" r="7.5" fill="{0}" stroke="{1}" stroke-width="{2}"/>'
    dot = '<circle cx="9" cy="9" r="3.4" fill="{0}"/>'
    acc, on, off = t["accent"], t["on_accent"], t["border"]
    shapes = {
        "down": (14, chev.format(down, t["text2"])), "up": (14, chev.format(up, t["text2"])),
        "down_off": (14, chev.format(down, t["border2"])), "up_off": (14, chev.format(up, t["border2"])),
        "cb": (18, box.format(t["surface"], t["muted"], 1.3)),
        "cb_hover": (18, box.format(t["surface"], acc, 1.5)),
        "cb_on": (18, box.format(acc, acc, 1.3) + tick.format(on)),
        "cb_part": (18, box.format(acc, acc, 1.3) + dash.format(on)),
        "cb_off": (18, box.format(t["surface2"], off, 1.3)),
        "cb_on_off": (18, box.format(off, off, 1.3) + tick.format(t["muted"])),
        "rb": (18, ring.format(t["surface"], t["muted"], 1.3)),
        "rb_hover": (18, ring.format(t["surface"], acc, 1.5)),
        "rb_on": (18, ring.format(acc, acc, 1.3) + dot.format(on)),
        "rb_off": (18, ring.format(t["surface2"], off, 1.3)),
        "rb_on_off": (18, ring.format(off, off, 1.3) + dot.format(t["muted"])),
    }
    out = {}
    for k, (size, body) in shapes.items():
        p = os.path.join(d, k + ".svg")
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
               f'viewBox="0 0 {size} {size}">{body}</svg>')
        try:
            old = None
            if os.path.exists(p):
                with open(p, encoding="utf-8") as f:
                    old = f.read()
            if old != svg:
                with open(p, "w", encoding="utf-8") as f:
                    f.write(svg)
        except OSError:
            pass
        out[k] = p.replace("\\", "/")
    return out


def palette(t):
    p = QPalette()
    c = lambda k: QColor(t[k])  # noqa: E731
    for role, key in [(QPalette.Window, "bg"), (QPalette.WindowText, "text"), (QPalette.Base, "surface"),
                      (QPalette.AlternateBase, "surface2"), (QPalette.ToolTipBase, "surface"),
                      (QPalette.ToolTipText, "text"), (QPalette.PlaceholderText, "muted"),
                      (QPalette.Text, "text"), (QPalette.Button, "surface"), (QPalette.ButtonText, "text"),
                      (QPalette.BrightText, "danger"), (QPalette.Highlight, "accent"),
                      (QPalette.HighlightedText, "on_accent"), (QPalette.Link, "accent"),
                      (QPalette.Light, "surface2"), (QPalette.Midlight, "border"), (QPalette.Mid, "border2"),
                      (QPalette.Dark, "border2"), (QPalette.Shadow, "border2")]:
        p.setColor(role, c(key))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, c("muted"))
    p.setColor(QPalette.Disabled, QPalette.Base, c("surface2"))
    return p


def stylesheet(t, icons):
    return f"""
* {{ outline: 0; }}
QWidget {{ font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif; font-size: 10pt; }}
QMainWindow, QStackedWidget > QWidget {{ background: {t['bg']}; }}
QToolTip {{ background: {t['surface']}; color: {t['text']}; border: 1px solid {t['border2']};
           padding: 6px 8px; border-radius: 6px; }}

/* sidebar */
#Sidebar {{ background: {t['sidebar']}; border-right: 1px solid {t['border']}; }}
#Brand {{ font-size: 15pt; font-weight: 600; color: {t['text']}; }}
#BrandSub {{ color: {t['muted']}; font-size: 9pt; }}
#SectionLabel {{ color: {t['muted']}; font-size: 8pt; font-weight: 600; letter-spacing: 1px; }}
QListWidget#Nav {{ background: transparent; border: none; }}
#RunBox {{ background: {t['hover']}; border: 1px solid {t['border']}; border-radius: 10px; }}
#RunBox[state="running"] {{ border: 1px solid {t['accent']}; }}
#RunBox QLabel {{ background: transparent; }}
QLabel#RunTitle {{ color: {t['text']}; font-weight: 600; }}
QLabel#RunPct {{ color: {t['text']}; }}
QProgressBar#RunBar {{ background: {t['border']}; height: 10px; max-height: 10px; border-radius: 5px; }}
QProgressBar#RunBar::chunk {{ background: {t['accent']}; border-radius: 5px; }}
QListWidget#Nav::item {{ color: {t['text2']}; padding: 9px 12px; margin: 1px 0; border-radius: 8px; }}
QListWidget#Nav::item:hover {{ background: {t['hover']}; color: {t['text']}; }}
QListWidget#Nav::item:selected {{ background: {t['accent_soft']}; color: {t['select_text']}; font-weight: 600; }}

/* page header */
#PageHeader {{ background: {t['bg']}; }}
#PageTitle {{ font-size: 17pt; font-weight: 600; color: {t['text']}; }}

/* text */
QLabel {{ color: {t['text']}; background: transparent; }}
QLabel[role="note"] {{ color: {t['text2']}; }}
QLabel[role="status"] {{ color: {t['text2']}; }}

/* group boxes as cards */
QGroupBox {{ background: {t['surface']}; border: 1px solid {t['border']}; border-radius: 10px;
            margin-top: 22px; padding: 14px 12px 12px 12px; }}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 4px; top: 2px;
                   padding: 0 2px; color: {t['text']}; font-weight: 600; }}

/* buttons */
QPushButton {{ background: {t['surface']}; color: {t['text']}; border: 1px solid {t['border2']};
              border-radius: 7px; padding: 6px 14px; min-height: 18px; }}
QPushButton:hover {{ background: {t['hover']}; }}
QPushButton:pressed {{ background: {t['border']}; }}
QPushButton:disabled {{ color: {t['muted']}; border-color: {t['border']}; background: {t['surface2']}; }}
QPushButton[primary="true"] {{ background: {t['accent']}; color: {t['on_accent']}; border: 1px solid {t['accent']};
                              font-weight: 600; padding: 7px 18px; }}
QPushButton[primary="true"]:hover {{ background: {t['accent_hover']}; border-color: {t['accent_hover']}; }}
QPushButton[primary="true"]:pressed {{ background: {t['accent_press']}; }}
QPushButton[primary="true"]:disabled {{ background: {t['border']}; border-color: {t['border']}; color: {t['muted']}; }}
QPushButton[segment="true"] {{ background: transparent; border: 1px solid {t['border2']}; border-radius: 6px;
    padding: 4px 6px; color: {t['text2']}; }}
QPushButton[segment="true"]:hover {{ background: {t['hover']}; color: {t['text']}; }}
QPushButton[segment="true"]:checked {{ background: {t['surface']}; color: {t['text']}; border-color: {t['accent']};
    font-weight: 600; }}
#ThemeToggle {{ background: transparent; }}
#ThemeToggle QPushButton {{ background: {t['surface']}; color: {t['text2']}; border: 1px solid {t['border2']};
    padding: 2px 10px; min-height: 16px; font-size: 9pt; border-radius: 0; }}
#ThemeToggle QPushButton[toggle="light"] {{ border-top-left-radius: 11px; border-bottom-left-radius: 11px;
    border-right: none; }}
#ThemeToggle QPushButton[toggle="dark"] {{ border-top-right-radius: 11px; border-bottom-right-radius: 11px; }}
#ThemeToggle QPushButton:hover {{ color: {t['text']}; background: {t['hover']}; }}
#ThemeToggle QPushButton:checked {{ background: {t['accent']}; color: {t['on_accent']}; border-color: {t['accent']};
    font-weight: 600; }}
QToolButton {{ background: transparent; border: none; border-radius: 6px; padding: 4px; color: {t['text']}; }}
QToolButton:hover {{ background: {t['hover']}; }}
QToolButton:checked {{ background: {t['accent_soft']}; }}

/* inputs */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ background: {t['surface']}; color: {t['text']};
    border: 1px solid {t['border2']}; border-radius: 6px; padding: 4px 8px; min-height: 20px;
    selection-background-color: {t['accent']}; selection-color: {t['on_accent']}; }}
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{ border-color: {t['muted']}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border: 1px solid {t['accent']}; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    color: {t['muted']}; background: {t['surface2']}; border-color: {t['border']}; }}
QComboBox {{ padding-right: 26px; min-width: 50px; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: center right; width: 24px; border: none; }}
QComboBox::down-arrow {{ image: url({icons['down']}); width: 12px; height: 12px; }}
QComboBox::down-arrow:disabled {{ image: url({icons['down_off']}); }}
QComboBox QAbstractItemView {{ background: {t['surface']}; color: {t['text']}; border: 1px solid {t['border2']};
    border-radius: 6px; padding: 4px; selection-background-color: {t['accent_soft']};
    selection-color: {t['select_text']}; }}
QSpinBox, QDoubleSpinBox {{ padding: 4px 22px 4px 8px; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{ subcontrol-origin: border; subcontrol-position: top right;
    width: 20px; border: none; border-top-right-radius: 6px; background: transparent; }}
QSpinBox::down-button, QDoubleSpinBox::down-button {{ subcontrol-origin: border; subcontrol-position: bottom right;
    width: 20px; border: none; border-bottom-right-radius: 6px; background: transparent; }}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{ background: {t['hover']}; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url({icons['up']}); width: 10px; height: 10px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url({icons['down']}); width: 10px; height: 10px; }}
QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled {{ image: url({icons['up_off']}); }}
QSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:disabled {{ image: url({icons['down_off']}); }}
QCheckBox, QRadioButton {{ color: {t['text']}; spacing: 8px; background: transparent; }}
QCheckBox:disabled, QRadioButton:disabled {{ color: {t['muted']}; }}
QCheckBox::indicator, QRadioButton::indicator, QAbstractItemView::indicator {{ width: 16px; height: 16px; }}
QCheckBox::indicator:unchecked, QAbstractItemView::indicator:unchecked {{ image: url({icons['cb']}); }}
QCheckBox::indicator:unchecked:hover, QAbstractItemView::indicator:unchecked:hover {{ image: url({icons['cb_hover']}); }}
QCheckBox::indicator:checked, QAbstractItemView::indicator:checked {{ image: url({icons['cb_on']}); }}
QCheckBox::indicator:indeterminate, QAbstractItemView::indicator:indeterminate {{ image: url({icons['cb_part']}); }}
QCheckBox::indicator:unchecked:disabled, QAbstractItemView::indicator:unchecked:disabled {{ image: url({icons['cb_off']}); }}
QCheckBox::indicator:checked:disabled, QAbstractItemView::indicator:checked:disabled {{ image: url({icons['cb_on_off']}); }}
QRadioButton::indicator:unchecked {{ image: url({icons['rb']}); }}
QRadioButton::indicator:unchecked:hover {{ image: url({icons['rb_hover']}); }}
QRadioButton::indicator:checked {{ image: url({icons['rb_on']}); }}
QRadioButton::indicator:unchecked:disabled {{ image: url({icons['rb_off']}); }}
QRadioButton::indicator:checked:disabled {{ image: url({icons['rb_on_off']}); }}

/* tables and lists */
QTableWidget, QTableView, QListWidget, QTreeView, QPlainTextEdit, QTextEdit {{
    background: {t['surface']}; color: {t['text']}; border: 1px solid {t['border']}; border-radius: 8px;
    gridline-color: {t['border']}; selection-background-color: {t['accent_soft']};
    selection-color: {t['select_text']}; alternate-background-color: {t['surface2']}; }}
QTableView::item, QListWidget::item {{ padding: 3px 4px; }}
QHeaderView {{ background: transparent; }}
QHeaderView::section {{ background: {t['surface2']}; color: {t['text2']}; border: none;
    border-bottom: 1px solid {t['border']}; border-right: 1px solid {t['border']}; padding: 6px 8px;
    font-weight: 600; }}
QHeaderView::section:last {{ border-right: none; }}
QTableCornerButton::section {{ background: {t['surface2']}; border: none; border-bottom: 1px solid {t['border']}; }}

/* tabs */
QTabWidget::pane {{ border: 1px solid {t['border']}; border-radius: 10px; background: {t['surface']}; top: -1px; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{ background: transparent; color: {t['text2']}; padding: 8px 14px; margin-right: 2px;
    border: none; border-bottom: 2px solid transparent; }}
QTabBar::tab:hover {{ color: {t['text']}; }}
QTabBar::tab:selected {{ color: {t['text']}; border-bottom: 2px solid {t['accent']}; font-weight: 600; }}

/* scroll areas, splitters, scroll bars */
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QSplitter::handle {{ background: transparent; }}
QSplitter::handle:hover {{ background: {t['border']}; }}
QSplitter::handle:horizontal {{ width: 8px; }}
QSplitter::handle:vertical {{ height: 8px; }}
QScrollBar:vertical {{ background: transparent; width: 12px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 12px; margin: 2px; }}
QScrollBar::handle {{ background: {t['scroll']}; border-radius: 4px; }}
QScrollBar::handle:hover {{ background: {t['scroll_hover']}; }}
QScrollBar::handle:vertical {{ min-height: 28px; }}
QScrollBar::handle:horizontal {{ min-width: 28px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

/* menus */
QMenuBar {{ background: {t['bg']}; color: {t['text']}; border-bottom: 1px solid {t['border']}; padding: 2px 4px; }}
QMenuBar::item {{ padding: 5px 10px; border-radius: 5px; background: transparent; }}
QMenuBar::item:selected {{ background: {t['hover']}; }}
QMenu {{ background: {t['surface']}; color: {t['text']}; border: 1px solid {t['border2']}; border-radius: 8px; padding: 5px; }}
QMenu::item {{ padding: 6px 26px 6px 22px; border-radius: 5px; }}
QMenu::item:selected {{ background: {t['accent_soft']}; color: {t['select_text']}; }}
QMenu::separator {{ height: 1px; background: {t['border']}; margin: 5px 8px; }}

/* log dock and progress */
QDockWidget {{ color: {t['text2']}; font-weight: 600; }}
QDockWidget::title {{ background: {t['bg']}; padding: 6px 12px; border-top: 1px solid {t['border']}; }}
#LogPanel {{ background: {t['bg']}; }}
QPlainTextEdit#Log {{ font-family: "Cascadia Mono", Consolas, "Courier New", monospace; font-size: 9pt;
    background: {t['surface']}; padding: 4px; }}
QProgressBar {{ background: {t['hover']}; border: none; border-radius: 4px; height: 8px; max-height: 8px;
    text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {t['accent']}; border-radius: 4px; }}
QStatusBar {{ background: {t['bg']}; color: {t['text2']}; }}

/* matplotlib toolbar */
QToolBar {{ background: {t['surface']}; border: none; spacing: 2px; }}  /* opaque: matplotlib picks icon colour from it */
#PlotPanel {{ background: {t['surface']}; }}

QMessageBox, QDialog, QInputDialog {{ background: {t['bg']}; }}
"""


def apply(app, mode):
    """Apply a theme ('light' or 'dark') to the application; returns 'light' or 'dark'."""
    global _current
    name = resolve(mode)
    _current = name
    t = TOKENS[name]
    app.setStyle("Fusion")
    app.setPalette(palette(t))
    app.setStyleSheet(stylesheet(t, _icons(t, name)))
    from . import plots
    plots.set_theme(name)
    return name
