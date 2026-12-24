"""Crash, error and freeze log for the GUI.

NIT is a windowed app with no console, so an error that ends it would otherwise leave no trace.
``install`` writes ``nit_crash.log`` beside NIT.exe (beside app.py when run from source; in
%TEMP%\\NIT if that folder cannot be written) and records:

* each start and each normal exit (a start with no exit after it means NIT ended abnormally);
* unhandled Python errors, in the main thread and in worker threads;
* native crashes (access violations and other fatal signals), with every thread's stack;
* Qt critical and fatal messages;
* the window not responding for ``FREEZE_SECONDS``, with every thread's stack, and when it
  responds again. A computer going to sleep also shows up as a gap.

The log is moved to ``nit_crash.log.old`` when it passes ``MAX_BYTES``.
"""
from __future__ import annotations

import atexit
import datetime
import faulthandler
import os
import sys
import tempfile
import threading
import time
import traceback

LOG_NAME = "nit_crash.log"
MAX_BYTES = 2_000_000
FREEZE_SECONDS = 30.0

_path = None
_file = None
_lock = threading.Lock()


def _folders():
    here = (os.path.dirname(sys.executable) if getattr(sys, "frozen", False)
            else os.path.dirname(os.path.abspath(sys.argv[0] or ".")))
    return [here, os.path.join(tempfile.gettempdir(), "NIT")]


def log_path():
    """Path of the log file, or None when no folder could be written."""
    return _path


def write(title, text=""):
    if _file is None:
        return
    with _lock:
        try:
            _file.write(f"\n=== {datetime.datetime.now():%Y-%m-%d %H:%M:%S} {title} ===\n")
            if text:
                _file.write(text if text.endswith("\n") else text + "\n")
            _file.flush()
        except Exception:  # noqa: BLE001 - logging must never break the app
            pass


def _dump_stacks(title):
    if _file is None:
        return
    write(title)
    with _lock:
        try:
            faulthandler.dump_traceback(_file, all_threads=True)
            _file.flush()
        except Exception:  # noqa: BLE001
            pass


def install(version=""):
    """Start logging; returns the log path (None if no folder could be written)."""
    global _path, _file
    if _file is not None:
        return _path
    for folder in _folders():
        try:
            os.makedirs(folder, exist_ok=True)
            p = os.path.join(folder, LOG_NAME)
            if os.path.exists(p) and os.path.getsize(p) > MAX_BYTES:
                os.replace(p, p + ".old")
            _file = open(p, "a", encoding="utf-8", buffering=1)
            _path = p
            break
        except OSError:
            continue
    if _file is None:
        return None
    write("NIT started", f"version {version}, process {os.getpid()}, Python {sys.version.split()[0]}, "
                         f"{'NIT.exe' if getattr(sys, 'frozen', False) else 'source'}")
    faulthandler.enable(_file, all_threads=True)

    def excepthook(kind, value, tb):
        write("Unhandled error", "".join(traceback.format_exception(kind, value, tb)))

    def thread_hook(args):
        name = args.thread.name if args.thread is not None else "?"
        write(f"Unhandled error in thread {name}",
              "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)))

    sys.excepthook = excepthook
    threading.excepthook = thread_hook
    atexit.register(lambda: write("NIT closed normally"))
    return _path


def install_qt(app, freeze_seconds=None):
    """Log Qt critical/fatal messages and watch the window for freezes (call after QApplication)."""
    if _file is None:
        return
    from PySide6.QtCore import QTimer, QtMsgType, qInstallMessageHandler

    def qt_messages(kind, context, message):
        if kind in (QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg):
            write(f"Qt {'fatal' if kind == QtMsgType.QtFatalMsg else 'critical'} message", message)

    qInstallMessageHandler(qt_messages)

    limit = FREEZE_SECONDS if freeze_seconds is None else freeze_seconds
    beat = [time.monotonic()]
    timer = QTimer(app)
    timer.setInterval(1000)
    timer.timeout.connect(lambda: beat.__setitem__(0, time.monotonic()))
    timer.start()
    app._nit_heartbeat = timer                        # keep the timer alive with the app

    def watch():
        frozen = False
        step = min(5.0, max(limit / 4, 0.25))
        while True:
            time.sleep(step)
            gap = time.monotonic() - beat[0]
            if not frozen and gap > limit:
                frozen = True
                _dump_stacks(f"Window not responding for {gap:.0f} s (or the computer slept); "
                             "stacks of all threads")
            elif frozen and gap < limit / 2:
                frozen = False
                write("Window responding again")

    threading.Thread(target=watch, name="nit-freeze-watch", daemon=True).start()
