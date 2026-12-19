"""Exercise a real Qt/VTK window using a local graphical display."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback

import laspy
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication

from computo.desktop_window import MainWindow
from computo.specification import build_dataset, create_dataset_specification
from computo.store import read_metadata, save_scene

VIEW_FEATURES = ("planarity__radius_0p02_m", "planarity__radius_0p03_m")


def _fixture(path):
    grid = np.arange(60) * .006
    x, y = np.meshgrid(grid, grid)
    points = laspy.create(point_format=3)
    points.header.scales = np.full(3, .00001)
    points.x, points.y = x.ravel(), y.ravel()
    points.z = (.004 * np.sin(x * 45) * np.cos(y * 32)).ravel()
    points.classification = (1 + (x.ravel() > .2)).astype(np.uint8)
    points.red = np.asarray(x.ravel() / grid[-1] * 65535, dtype=np.uint16)
    points.green = np.full(x.size, 33000, dtype=np.uint16)
    points.blue = np.asarray(y.ravel() / grid[-1] * 65535, dtype=np.uint16)
    points.write(path)


class SmokeWindow(MainWindow):
    def _failed(self, message):
        self._cleanup_job("Operation failed")
        print(f"Desktop workflow failed: {message}", flush=True)
        QApplication.exit(1)


def _exercise(scene, capture, dataset_path):
    app = QApplication([])
    app.setStyle("Fusion")
    window = SmokeWindow()
    window.resize(1440, 900)
    window.show()
    state = "opening"
    timer = QTimer()
    timer.setInterval(40)

    def advance():
        nonlocal state
        if window._job is not None:
            return
        try:
            if state == "opening":
                assert window.library.count() == 1
                assert window.current_scene().table.num_rows > 0
                state = "computing"
                window.unit.setText("m")
                if "attr__red" in window.current_scene().table.column_names:
                    item, = window.local_features.findItems("red_raw", Qt.MatchFlag.MatchExactly)
                    item.setCheckState(Qt.CheckState.Checked)
                window.compute_button.click()
            elif state == "computing":
                views = window.views
                for index, name in enumerate(VIEW_FEATURES):
                    selector = views.selectors[index]
                    assert selector.findText(name) >= 0
                    selector.setCurrentText(name)
                table = window.current_scene().table
                if "attr__red" in table.column_names:
                    assert read_metadata(table)["features"]["red_raw"]["neighborhood"] is None
                    assert views.selectors[0].findText("red_raw") >= 0
                a, b = [renderer.camera for renderer in views.plotter.renderers]
                assert a is b, "The renderers must share a camera."
                views._fit()
                state = "rendered"
            elif state == "rendered":
                views = window.views
                image = views.plotter.screenshot(return_img=True)
                assert image.ndim == 3 and np.ptp(image) > 40 and image.std() > 5, "The VTK views rendered a blank image."
                if capture:
                    capture.mkdir(parents=True, exist_ok=True)
                    views.save_snapshot(capture / "linked-views.png")
                    assert window.screen().grabWindow(window.winId()).save(str(capture / "desktop.png"))
                print("Opened a point cloud, computed two feature scales and rendered both with a shared camera.")
                table = window.current_scene().table
                save_scene(build_dataset(table, create_dataset_specification(table, VIEW_FEATURES)), dataset_path)
                state = "reopened"
                window.open_paths([dataset_path])
            elif state == "reopened":
                window.library.setCurrentRow(1)
                assert window.current_scene().geometry is None
                assert window.views.canvas.currentIndex() == 0
                assert window.link_action.isEnabled()
                state = "linked"
                window.link_geometry(scene)
            elif state == "linked":
                dataset = window.current_scene()
                assert dataset.table.column_names == ["point_id", *VIEW_FEATURES]
                assert dataset.geometry is not None
                assert window.views.canvas.currentIndex() == 1
                for selector, name in zip(window.views.selectors, VIEW_FEATURES):
                    assert selector.findText(name) >= 0
                    selector.setCurrentText(name)
                image = window.views.plotter.screenshot(return_img=True)
                assert image.ndim == 3 and np.ptp(image) > 40 and image.std() > 5
                if capture:
                    window.views.save_snapshot(capture / "parquet-linked-views.png")
                print("Reopened a Parquet dataset without XYZ and rendered its saved features using verified source geometry.")
                window.remove_scene_button.click()
                assert window.library.count() == 1 and window.current_scene().path == scene.resolve()
                window.remove_scene_button.click()
                assert window.library.count() == 0 and window.views.canvas.currentIndex() == 0
                assert window.views.points is None and dataset_path.is_file() and scene.is_file()
                print("Removed both scenes from the session and retained their source files.")
                timer.stop()
                window.close()
                app.exit(0)
        except Exception:
            traceback.print_exc()
            app.exit(1)

    timer.timeout.connect(advance)
    QTimer.singleShot(90_000, lambda: app.exit(2))
    window.open_paths([scene])
    timer.start()
    result = app.exec()
    timer.stop()
    window.pool.waitForDone(10_000)
    if result == 2:
        print("Desktop smoke check timed out.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="torino-desktop-") as directory:
        scene = args.scene
        if scene is None:
            scene = Path(directory) / "smoke.las"
            _fixture(scene)
        return _exercise(scene, args.capture, Path(directory) / "dataset.parquet")


if __name__ == "__main__":
    raise SystemExit(main())
