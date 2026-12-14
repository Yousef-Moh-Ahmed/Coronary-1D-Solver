"""Long jobs, never on the UI thread.

ProcessJob: a command-line tool (converter, solver) run with QProcess -- a separate
  process, so a crash in a solve cannot take the GUI down. Output is read line by line
  through signals (the UI never waits on it). Cancel kills the whole process tree
  (taskkill /T on Windows: solve_native.py starts coronary_solve.exe as its own child).
ThreadJob: an in-process Python callable (save, report) on a QThread, with a cancel flag
  the callable polls and a progress callback.
"""
import os
import subprocess
import sys
import traceback

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QThread, Signal


class ProcessJob(QObject):
    line = Signal(str)
    finished = Signal(int, bool)          # exit code, cancelled

    def __init__(self, cmd, cwd, parent=None):
        super().__init__(parent)
        self.cmd, self.cwd = list(cmd), cwd
        self.cancelled = False
        self._buf = b""
        self.p = QProcess(self)
        self.p.setProcessChannelMode(QProcess.MergedChannels)
        self.p.setWorkingDirectory(cwd)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        self.p.setProcessEnvironment(env)
        self.p.readyReadStandardOutput.connect(self._read)
        self.p.finished.connect(self._done)
        self.p.errorOccurred.connect(self._error)
        self._ended = False

    def start(self):
        self.p.start(self.cmd[0], self.cmd[1:])

    def cancel(self):
        if self.p.state() == QProcess.NotRunning:
            return
        self.cancelled = True
        pid = self.p.processId()
        if os.name == "nt" and pid:
            # detached: the UI thread never waits for taskkill (it took ~0.9 s blocking)
            subprocess.Popen(["taskkill", "/T", "/F", "/PID", str(pid)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             creationflags=0x08000000)       # CREATE_NO_WINDOW
        else:
            self.p.kill()

    def _read(self):
        self._buf += bytes(self.p.readAllStandardOutput())
        *lines, self._buf = self._buf.split(b"\n")
        for ln in lines:
            self.line.emit(ln.decode("utf-8", "replace").rstrip("\r"))

    def _done(self, code, _status):
        if self._buf:
            self.line.emit(self._buf.decode("utf-8", "replace").rstrip("\r"))
            self._buf = b""
        if not self._ended:
            self._ended = True
            self.finished.emit(int(code), self.cancelled)

    def _error(self, err):
        if err == QProcess.FailedToStart and not self._ended:
            self._ended = True
            self.line.emit(f"error: could not start {self.cmd[0]}")
            self.finished.emit(-1, False)


class _Worker(QThread):
    progress = Signal(float, str)
    line = Signal(str)
    result = Signal(object, str)      # value, error text ('' = ok)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn
        self.cancelled = False
        # QThread's default stack is the platform's: 512 kB on macOS. Python 3.14 checks
        # the C stack, and the first `import trimesh` (trimesh -> scipy -> numpy.f2py ->
        # charset_normalizer) on such a thread failed with "RecursionError: Stack overflow
        # (used 501 kB)". 16 MiB is what CPython gives its own threads on macOS.
        self.setStackSize(16 * 1024 * 1024)

    def run(self):
        try:
            v = self.fn(self)
            self.result.emit(v, "")
        except Exception as e:                       # reported, never raised into Qt
            self.result.emit(None, f"{type(e).__name__}: {e}\n{traceback.format_exc()}")


class ThreadJob(QObject):
    """fn(job) runs on a worker thread; it may call job.progress.emit(fraction, text),
    job.line.emit(text) and should stop early when job.cancelled is True."""
    line = Signal(str)
    progress = Signal(float, str)
    finished = Signal(object, str, bool)   # value, error, cancelled

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.w = _Worker(fn, self)
        self.w.progress.connect(self.progress.emit)
        self.w.line.connect(self.line.emit)
        self.w.result.connect(lambda v, e: self.finished.emit(v, e, self.w.cancelled))

    def start(self):
        self.w.start()

    def cancel(self):
        self.w.cancelled = True


def python():
    return sys.executable
