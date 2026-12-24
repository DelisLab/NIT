"""Network-Information Toolbox (NIT) entry point.

    python app.py              start the GUI
    python app.py --selftest   run a headless end-to-end check and exit
"""
import multiprocessing
import os
import sys


def selftest():
    import warnings
    import numpy as np

    warnings.simplefilter("ignore")
    from nif_toolbox.info.neural_pid import pid_batch
    from nif_toolbox.info.neural_pid import get_estimator
    from nif_toolbox.nicf.run import NICFConfig, run_nicf
    from nif_toolbox.pipelines.common import PIDConfig
    from nif_toolbox.pipelines.run import run_pipeline
    from nif_toolbox.preprocessing.signals import Band, PreprocessConfig, preprocess
    from nif_toolbox.synthetic import simulate_cohort

    est = get_estimator()
    a = est.predict_from_covariance(np.array([[1, .3, .4], [.3, 1, .2], [.4, .2, 1]]), 500)["atoms"]
    print("neural PID OK", np.round(a, 4))
    rng = np.random.default_rng(0)
    ph = rng.uniform(-np.pi, np.pi, 500)
    M = np.c_[np.cos(ph), np.sin(ph), rng.normal(size=500), np.cos(ph) + rng.normal(size=500)]
    print("neural PID [2 1 1] OK", np.round(pid_batch(np.cov(M.T)[None], (2, 1))["atoms"][0], 4))
    ph2 = ph + 1 + 0.5 * rng.normal(size=500)
    M = np.c_[np.cos(ph), np.sin(ph), np.cos(ph2), np.sin(ph2), np.sin(ph) + rng.normal(size=500)]
    print("neural PID [2 2 1] OK", np.round(pid_batch(np.cov(M.T)[None], (2, 2))["atoms"][0], 4))
    data, clin, groups, names = simulate_cohort(n_participants=8, n_muscles=4, n_trials=12, n_samples=300)
    fs = [preprocess(e, t, names, ["Force"], PreprocessConfig(fs=1000)) for e, t in data]
    res = run_pipeline(fs, [f"P{i}" for i in range(8)], PIDConfig(n_jobs=1))
    F, fn = res.activation_features()
    print("spatial pipeline OK", {k: m.rank for k, m in res.models.items()}, F.shape)
    from nif_toolbox.networks.link_communities import comembership_sum, link_consensus
    X = rng.random((6000, 4, 4))
    X = (X + X.transpose(0, 2, 1)) / 2
    X[rng.random(X.shape) < 0.4] = 0
    import nif_toolbox.networks.link_communities as lcm
    lcm.PARALLEL_MIN_LAYERS, old = 100, lcm.PARALLEL_MIN_LAYERS
    try:
        _, V, _ = link_consensus([X[i:i + 1000] for i in range(0, 6000, 1000)], 3, rng=0, return_vs=True,
                                 n_layers=6000, n_jobs=2)
    finally:
        lcm.PARALLEL_MIN_LAYERS = old
    assert np.array_equal(V, comembership_sum(X, 3)), "parallel link consensus differs"
    print("parallel link consensus OK")
    fs = [preprocess(e, t, names, ["Force"], PreprocessConfig(fs=1000, mode="bands",
                     bands=[Band("Beta", 12, 30, True, True)])) for e, t in data[:3]]
    res2 = run_pipeline(fs, ["A", "B", "C"], PIDConfig(pair_types=("amp-amp", "phase-phase", "amp-phase", "phase-amp"),
                                                       within_channel=True))
    print("band/phase pipeline OK", {k: m.rank for k, m in res2.models.items()})
    out = run_nicf(F, fn, [f"P{i}" for i in range(8)], clin, NICFConfig())
    print("NICF OK", out.labels_final, "groups", groups)
    from PySide6.QtWidgets import QApplication
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication(sys.argv)
    from nif_toolbox.gui.main_window import MainWindow
    from nif_toolbox.gui import theme
    for mode in ("dark", "light"):
        theme.apply(app, mode)
        MainWindow().apply_theme()
    print("GUI construction OK (light and dark themes)")
    from PySide6.QtGui import QIcon
    from nif_toolbox.gui.main_window import ICON
    from nif_toolbox.gui.main_window import logo_path
    for p in (ICON, logo_path("light"), logo_path("dark"), logo_path("dark", "ico")):
        assert os.path.exists(p) and not QIcon(p).isNull(), f"app icon missing: {p}"
    print("app icon OK")
    import tempfile
    from matplotlib.figure import Figure
    fig = Figure()
    fig.add_subplot().plot([0, 1], [1, 0])
    with tempfile.TemporaryDirectory() as d:
        for ext in ("png", "svg", "pdf"):              # every format the export and Save figure offer
            fig.savefig(os.path.join(d, f"t.{ext}"))
            assert os.path.getsize(os.path.join(d, f"t.{ext}")) > 0, ext
    print("figure export OK (PNG, SVG, PDF)")
    print("SELFTEST PASSED")
    return 0



def _taskbar_icon(window):
    """Give the window its own taskbar identity with the logo inside NIT.exe.

    Windows otherwise looks the icon up by the file path in its icon cache, which can keep a blank
    icon after NIT.exe is replaced by a new build. The identity is new for every build, and the
    relaunch icon points straight at the logo in the running NIT.exe.
    """
    import ctypes
    import os
    from ctypes import wintypes
    try:
        exe = sys.executable
        stamp = int(os.path.getmtime(exe))
        values = [(2, f'"{exe}"'), (4, "NIT"), (3, f"{exe},0"), (5, f"NIT.App.{stamp}")]   # command, name, icon, id

        class GUID(ctypes.Structure):
            _fields_ = [("a", wintypes.DWORD), ("b", wintypes.WORD), ("c", wintypes.WORD), ("d", ctypes.c_ubyte * 8)]

        class PROPERTYKEY(ctypes.Structure):
            _fields_ = [("fmtid", GUID), ("pid", wintypes.DWORD)]

        class PROPVARIANT(ctypes.Structure):
            _fields_ = [("vt", wintypes.USHORT), ("r1", wintypes.WORD), ("r2", wintypes.WORD), ("r3", wintypes.WORD),
                        ("val", ctypes.c_void_p), ("pad", ctypes.c_void_p)]

        def guid(a, b, c, d):
            return GUID(a, b, c, (ctypes.c_ubyte * 8)(*d))

        fmt = guid(0x9F4C2855, 0x9F79, 0x4B39, (0xA8, 0xD0, 0xE1, 0xD4, 0x2D, 0xE1, 0xD5, 0xF3))   # AppUserModel
        iid = guid(0x886D8EEB, 0x8CF2, 0x4446, (0x8D, 0x02, 0xCD, 0xBA, 0x1D, 0xBD, 0xCF, 0x99))   # IPropertyStore
        store = ctypes.c_void_p()
        hr = ctypes.windll.shell32.SHGetPropertyStoreForWindow(wintypes.HWND(int(window.winId())), ctypes.byref(iid),
                                                               ctypes.byref(store))
        if hr != 0 or not store:
            return
        vtbl = ctypes.cast(ctypes.cast(store, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        set_value = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(PROPERTYKEY),
                                       ctypes.POINTER(PROPVARIANT))(vtbl[6])
        commit = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)(vtbl[7])
        release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtbl[2])
        keep = []
        for pid, text in values:
            buf = ctypes.create_unicode_buffer(text)
            keep.append(buf)
            pv = PROPVARIANT(31, 0, 0, 0, ctypes.cast(buf, ctypes.c_void_p).value, None)     # VT_LPWSTR
            set_value(store, ctypes.byref(PROPERTYKEY(fmt, pid)), ctypes.byref(pv))
        commit(store)
        release(store)
    except Exception:  # noqa: BLE001
        pass            # only the taskbar icon is at stake

def main():
    multiprocessing.freeze_support()
    os.environ.setdefault("QT_API", "pyside6")
    if "--selftest" in sys.argv:
        if sys.stdout is None or getattr(sys, "frozen", False):  # windowed build: no console
            log = open(os.path.join(os.path.dirname(sys.executable), "selftest.log"), "w")
            sys.stdout = sys.stderr = log
        try:
            code = selftest()
        except Exception:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print("SELFTEST FAILED")
            code = 1
        sys.stdout.flush()
        sys.exit(code)
    from nif_toolbox import __version__, crashlog
    crashlog.install(__version__)            # nit_crash.log: errors, crashes and freezes
    import matplotlib
    matplotlib.use("QtAgg")
    from PySide6.QtWidgets import QApplication
    from nif_toolbox.gui.main_window import MainWindow

    # from source: own taskbar entry, not Python's. NIT.exe has its own, with the logo built into the file
    if sys.platform == "win32" and not getattr(sys, "frozen", False):
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("NIT.App")
        except Exception:  # noqa: BLE001
            pass
    app = QApplication(sys.argv)
    app.setApplicationName("NIT")
    crashlog.install_qt(app)
    from PySide6.QtGui import QIcon
    from nif_toolbox.gui.main_window import ICON
    app.setWindowIcon(QIcon(ICON))
    from nif_toolbox.gui import theme
    theme.apply(app, theme.saved_mode())
    w = MainWindow()
    w.showMaximized() if w.small_screen else w.show()
    if sys.platform == "win32" and getattr(sys, "frozen", False):
        _taskbar_icon(w)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
