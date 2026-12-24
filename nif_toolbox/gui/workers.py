"""Run long computations off the GUI thread with progress, log and cancel."""
from __future__ import annotations

import threading
import traceback
import warnings

from PySide6.QtCore import QObject, QThread, Signal

# matplotlib's Qt toolbar checks Qt.AA_UseHighDpiPixmaps, which Qt 6 marks as deprecated (no effect, harmless)
QT_DEPRECATION = r".*AA_UseHighDpiPixmaps.*"
warnings.filterwarnings("ignore", message=QT_DEPRECATION)


class Worker(QObject):
    progress = Signal(str, float)
    log = Signal(str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self._cancel = threading.Event()

    def cancel(self):
        self._cancel.set()

    def is_cancelled(self):
        return self._cancel.is_set()

    def run(self):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                warnings.filterwarnings("ignore", message=QT_DEPRECATION)    # matplotlib toolbar, harmless
                # caught for the whole program, so also from the window while it redraws: not about the run
                warnings.filterwarnings("ignore", category=ResourceWarning)
                warnings.filterwarnings("ignore", message=r".*[Tt]ight.?layout.*")
                out = self.fn(*self.args, progress=lambda s, f=None: self.progress.emit(s, -1.0 if f is None else f),
                              log=self.log.emit, cancel=self.is_cancelled, **self.kwargs)
            for w in {str(c.message) for c in caught}:
                self.log.emit(f"Warning: {w}")
            self.finished.emit(out)
        except InterruptedError:
            self.failed.emit("Cancelled.")
        except Exception as e:  # noqa: BLE001
            self.log.emit(traceback.format_exc())
            self.failed.emit(str(e))


def start_worker(parent, fn, on_done, *args, **kwargs):
    """Create a thread + worker, wire it to the main window's progress/log, start it."""
    th = QThread(parent)
    wk = Worker(fn, *args, **kwargs)
    wk.moveToThread(th)
    th.started.connect(wk.run)
    win = parent.window()
    wk.progress.connect(win.on_progress)
    wk.log.connect(win.log)
    wk.finished.connect(on_done)
    wk.failed.connect(win.on_failed)
    for sig in (wk.finished, wk.failed):
        sig.connect(th.quit)
    th.finished.connect(lambda: win.set_busy(False))
    th.finished.connect(wk.deleteLater)
    th.finished.connect(th.deleteLater)
    wk.page = parent                     # which workflow step started the run (sidebar progress)
    win.set_busy(True, wk)
    parent._thread, parent._worker = th, wk  # keep references alive
    th.start()
    return wk
