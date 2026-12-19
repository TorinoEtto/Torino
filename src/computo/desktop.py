"""Optional desktop entry point."""

import argparse
from pathlib import Path
import sys


def launch(paths=()):
    """Show the desktop and return its window when a PySide6 event loop exists."""
    from PySide6.QtWidgets import QApplication

    from .desktop_window import MainWindow

    existing = QApplication.instance()
    app = existing or QApplication(["computo-gui"])
    app.setApplicationName("CompuTO Features")
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    if paths:
        window.open_paths(paths)
    if existing is not None:
        return window
    return app.exec()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Open the CompuTO Features desktop.")
    parser.add_argument("scenes", nargs="*", type=Path)
    args = parser.parse_args(argv)
    try:
        return launch(args.scenes)
    except ImportError as error:
        print(
            f"Desktop startup failed: {error}. Install the desktop extra with "
            "'python -m pip install .[desktop]' in the same environment.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
