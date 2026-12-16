"""Qt desktop tests which do not require a graphics driver."""

from threading import Event
from time import sleep

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from torino_features.desktop_window import MainWindow
from torino_features.store import read_metadata


@pytest.fixture
def desktop(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    window = MainWindow(with_view=False)
    window.show()
    yield window
    window.close()
    window.pool.waitForDone(5_000)
    app.processEvents()


def await_state(condition):
    loop = QEventLoop()
    tick = QTimer()
    tick.setInterval(10)
    tick.timeout.connect(lambda: loop.quit() if condition() else None)
    deadline = QTimer()
    deadline.setSingleShot(True)
    deadline.timeout.connect(loop.quit)
    tick.start()
    deadline.start(5000)
    loop.exec()
    tick.stop()
    deadline.stop()
    assert condition(), "The Qt workflow did not reach the expected state."


def _source(tmp_path):
    path = tmp_path / "scene.ply"
    path.write_text(
        "ply\nformat ascii 1.0\nelement vertex 4\nproperty double x\nproperty double y\n"
        "property double z\nproperty int class\nend_header\n"
        "0 0 0 1\n.01 0 0 1\n0 .01 0 2\n.01 .01 0 2\n"
    )
    return path


def test_desktop_import_and_compute_use_current_scene(desktop, tmp_path):
    desktop.open_paths([_source(tmp_path)])
    await_state(lambda: desktop._job is None)
    assert desktop.library.count() == 1
    assert desktop.label_field.currentText() == "class"
    assert desktop.compute_button.isEnabled()
    desktop.compute_button.click()
    await_state(lambda: desktop._job is None)
    scene = desktop.current_scene()
    expected = "planarity__radius_0p02_coord"
    assert expected in read_metadata(scene.table)["features"]
    assert scene.table[expected].to_pylist() == pytest.approx([1.] * 4)


def test_desktop_cancels_worker_without_replacing_cache(desktop, tmp_path, monkeypatch):
    desktop.open_paths([_source(tmp_path)])
    await_state(lambda: desktop._job is None)
    scene = desktop.current_scene()
    original = scene.table
    started = Event()

    def cancelable(*args, cancelled, **kwargs):
        started.set()
        while not cancelled():
            sleep(.002)
        raise InterruptedError

    monkeypatch.setattr("torino_features.desktop_window.compute_features", cancelable)
    desktop.compute_button.click()
    await_state(started.is_set)
    desktop.cancel_button.click()
    await_state(lambda: desktop._job is None)
    assert scene.table is original
    assert desktop.statusBar().currentMessage() == "Cancelled"
    assert desktop.compute_button.isEnabled()
