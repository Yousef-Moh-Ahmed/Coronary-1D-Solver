"""Entry point: python run_gui.py [file.stl] [--demo]  (or python -m gui_app ...)."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # .../coronary1d
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stl", nargs="?", help="STL to open at start-up")
    ap.add_argument("--demo", action="store_true",
                    help="unlock all tabs and show test tools (sample tree, test job)")
    ap.add_argument("--screenshot", metavar="PNG",
                    help="(testing) save a picture of the window after start-up and quit")
    a = ap.parse_args(argv)
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("Coronary 1D FFR")
    from gui_app.main_window import MainWindow
    w = MainWindow(demo=a.demo)
    w.show()
    if a.stl:
        QTimer.singleShot(300, lambda: w.open_stl(a.stl))
    if a.screenshot:
        def shot():
            w.grab().save(a.screenshot)       # widgets; the VTK area is grabbed by Qt too
            w.close()
        QTimer.singleShot(2500, shot)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
