"""Start the ROI Labeler.

From Spyder (recommended): open this file and press F5. Best is
  Run > Configuration per file > "Execute in an external system terminal",
so the app runs in its own process. Running in the IPython console also works
when Preferences > IPython console > Graphics > Backend is "Qt5" (or Automatic).

From a terminal:  python run_labeler.py [image_folder output_folder]

Optional: set the two folders below to skip the folder dialogs.
"""
import os
import sys

IMAGE_FOLDER = ""      # e.g. r"C:\data\my_images"
OUTPUT_FOLDER = ""     # e.g. r"C:\data\my_images_labels"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_windows = []          # keeps the window alive when started from the IPython console


def _in_ipython():
    try:
        return get_ipython() is not None   # noqa: F821
    except NameError:
        return False


def _check_required():
    missing = []
    for mod, pkg in [("numpy", "numpy"), ("PIL", "pillow"), ("PyQt5", "PyQt5")]:
        try:
            __import__(mod)
        except Exception:
            missing.append(pkg)
    if missing:
        msg = ("ROI Labeler needs: " + ", ".join(missing) + "\n"
               "Type this in Spyder's IPython console, then restart the kernel:\n"
               "    %pip install " + " ".join(missing) + "\n"
               "(Python in use: " + sys.executable + ")")
        print(msg)
        raise SystemExit(1)


def main(image_folder=None, output_folder=None):
    _check_required()
    from PyQt5.QtWidgets import QApplication
    from PyQt5.QtCore import Qt
    from roi_labeler.gui import MainWindow

    app = QApplication.instance()
    existing = app is not None
    if app is None:
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        app = QApplication(sys.argv[:1])
    win = MainWindow(image_folder or IMAGE_FOLDER or None, output_folder or OUTPUT_FOLDER or None)
    win.show()
    win.raise_()
    _windows.append(win)

    if _in_ipython():
        # Inside Spyder's console: hook into its Qt event loop instead of blocking it.
        try:
            get_ipython().run_line_magic("gui", "qt5")   # noqa: F821
        except Exception:
            pass
        return win
    if not existing:
        sys.exit(app.exec_())
    return win


if __name__ == "__main__":
    args = sys.argv[1:]
    main(*(args[:2] if len(args) >= 2 else []))
