"""Linked point views for cached scene attributes and computed features."""

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton, QStackedWidget, QVBoxLayout, QWidget
import pyvista as pv
from pyvistaqt import QtInteractor

from .store import read_metadata

PREVIEW_LIMIT = 90_000
BACKGROUND = "#13212b"
POINT_COLOR = "#72c9bf"


def _sample(count):
    if count <= PREVIEW_LIMIT:
        return np.arange(count)
    return np.linspace(0, count - 1, PREVIEW_LIMIT, dtype=np.int64)


def _rgb_names(table):
    for names in (
        ("attr__red", "attr__green", "attr__blue"),
        ("attr__colorRed", "attr__colorGreen", "attr__colorBlue"),
        ("attr__r", "attr__g", "attr__b"),
        ("attr__R", "attr__G", "attr__B"),
    ):
        if all(name in table.column_names for name in names):
            return names
    return ()


def _rgb(table, names, sample):
    channels = [table[name].take(sample).to_numpy() for name in names]
    rgb = np.column_stack(channels).astype("float64")
    for index, channel in enumerate(channels):
        if channel.dtype.kind in "ui":
            divisor = np.iinfo(channel.dtype).max
            rgb[:, index] /= divisor
    missing = ~np.isfinite(rgb).all(axis=1)
    rgb[missing, :] = (.46, .52, .55)
    return np.clip(rgb, 0, 1)


def _limits(arrays):
    finite = np.concatenate([array[np.isfinite(array)] for array in arrays])
    if not len(finite):
        return None
    low, high = map(float, np.quantile(finite, (.02, .98)))
    if low == high:
        width = max(abs(low) * 1e-6, 1e-9)
        low -= width
        high += width
    return low, high


class LinkedViews(QWidget):
    """Two VTK renderers with shared cameras and a common color range for matching features."""

    def __init__(self):
        super().__init__()
        self.points = None
        self.table = None
        self.dataset = None
        self.label_field = None
        self.sample = None
        self._options = []
        self._cache = {}
        caption = QHBoxLayout()
        self.selectors = [QComboBox(), QComboBox()]
        for index, selector in enumerate(self.selectors):
            selector.setAccessibleName("Left view" if index == 0 else "Right view")
            selector.setMinimumContentsLength(12)
            selector.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            selector.currentIndexChanged.connect(self.render)
            caption.addWidget(selector, 1)
        self.reset = QPushButton("Fit views")
        self.reset.clicked.connect(self._fit)
        caption.addWidget(self.reset)

        container = QFrame()
        render_layout = QVBoxLayout(container)
        render_layout.setContentsMargins(0, 0, 0, 0)
        self.plotter = QtInteractor(container, shape=(1, 2), auto_update=False,
                                    line_smoothing=False, point_smoothing=False)
        render_layout.addWidget(self.plotter.interactor)
        self.plotter.link_views()
        self.message = QLabel("Open a point cloud to compare two views.")
        self.message.setWordWrap(True)
        self.message.setMargin(24)
        self.canvas = QStackedWidget()
        self.canvas.addWidget(self.message)
        self.canvas.addWidget(container)
        self.detail = QLabel()
        self.detail.setStyleSheet("color: #50636a")
        content = QVBoxLayout(self)
        content.setContentsMargins(0, 0, 0, 0)
        content.addLayout(caption)
        content.addWidget(self.canvas, 1)
        content.addWidget(self.detail)
        self._set_active(False)

    def _set_active(self, active):
        self.canvas.setCurrentIndex(int(active))
        for widget in (*self.selectors, self.reset):
            widget.setEnabled(active)

    def set_scene(self, table, dataset=None, label_field=None, *, geometry=None, reset_camera=True):
        self.table, self.dataset, self.label_field = table, dataset, label_field
        self._cache.clear()
        if geometry is None:
            self._set_active(False)
            self.points = None
            self.sample = None
            self._options.clear()
            self.plotter.clear()
            for selector in self.selectors:
                selector.clear()
            self.message.setText(
                "Open a point cloud to compare two views." if table is None
                else "Use Link source geometry to view this dataset with its original point cloud."
            )
            self.detail.clear()
            return
        self.sample = _sample(table.num_rows)
        xyz = np.column_stack([geometry[axis].take(self.sample).to_numpy() for axis in ("x", "y", "z")])
        self.origin = xyz[0]
        self.points = xyz - self.origin
        options = [("Geometry", "geometry", None)]
        rgb = _rgb_names(table)
        if rgb:
            options.append(("RGB", "rgb", rgb))
        if dataset is not None and "label" in dataset.column_names:
            options.append(("Mapped classes", "class", (dataset, "label")))
        if label_field in table.column_names:
            options.append(("Labels · " + label_field.removeprefix("attr__"), "class", (table, label_field)))
        for origin, source in (("feature_store", table), ("dataset", dataset)):
            if source is None or (origin == "dataset" and source is table):
                continue
            metadata = read_metadata(source)
            for name in source.column_names:
                definition = metadata["features"].get(name)
                if definition:
                    scale = definition["neighborhood"] or {}
                    label = f"{name} · dataset" if origin == "dataset" else name
                    options.append((label, "scalar", (source, name, definition["feature"], scale.get("unit"), origin)))
        previous = [selector.currentText() for selector in self.selectors]
        self._options = options
        for index, selector in enumerate(self.selectors):
            selector.blockSignals(True)
            selector.clear()
            selector.addItems([row[0] for row in options])
            retained = selector.findText(previous[index]) if not reset_camera else -1
            selector.setCurrentIndex(retained if retained >= 0 else min(index, len(options) - 1))
            selector.blockSignals(False)
        self.detail.setText(
            f"{len(self.sample):,} of {table.num_rows:,} points shown · linked cameras "
            "· continuous colors clipped to the 2nd–98th percentiles"
        )
        self._set_active(True)
        self.render()
        if reset_camera:
            self._fit()

    def _view_data(self, index):
        if index in self._cache:
            return self._cache[index]
        label, kind, payload = self._options[index]
        data = {"label": label, "kind": kind}
        if kind == "rgb":
            data["values"] = _rgb(self.table, payload, self.sample)
        elif kind == "scalar":
            source, name, feature, unit, origin = payload
            data["values"] = source[name].take(self.sample).to_numpy().astype("float64")
            data["scale_key"] = feature, unit, origin
        elif kind == "class":
            source, field = payload
            raw = source[field].take(self.sample).to_pylist()
            labels = sorted({str(value) for value in raw if value is not None})
            if len(labels) > 24:
                return {"label": f"{label} · more than 24 categories", "kind": "geometry"}
            ids = {key: i for i, key in enumerate(labels)}
            data["values"] = np.asarray([ids.get(str(value), np.nan) if value is not None else np.nan for value in raw])
            data["annotations"] = dict(enumerate(labels))
        self._cache[index] = data
        return data

    def render(self):
        if self.points is None or not self._options or self.canvas.currentIndex() == 0:
            return
        views = [self._view_data(selector.currentIndex()) for selector in self.selectors]
        common = None
        if all(view["kind"] == "scalar" for view in views) and views[0]["scale_key"] == views[1]["scale_key"]:
            common = _limits([view["values"] for view in views])
        self.plotter.clear()
        for index, view in enumerate(views):
            self.plotter.subplot(0, index)
            self.plotter.set_background(BACKGROUND)
            points = pv.PolyData(self.points)
            style = dict(point_size=4, render_points_as_spheres=False, reset_camera=False, render=False)
            kind = view["kind"]
            if kind == "rgb":
                self.plotter.add_mesh(points, scalars=view["values"], rgb=True, **style)
            elif kind in ("class", "scalar") and np.isfinite(view["values"]).any():
                if kind == "class":
                    annotations = view["annotations"]
                    self.plotter.add_mesh(
                        points, scalars=view["values"], cmap="tab20",
                        clim=(-.5, len(annotations) - .5), n_colors=len(annotations), annotations=annotations,
                        nan_color="#657680",
                        scalar_bar_args={"title": "Class" + " " * index, "n_labels": 0, "color": "white"},
                        **style,
                    )
                else:
                    self.plotter.add_mesh(
                        points, scalars=view["values"], cmap="viridis", clim=common or _limits([view["values"]]),
                        nan_color="#657680",
                        scalar_bar_args={"title": "Value" + " " * index, "color": "white"},
                        **style,
                    )
            else:
                self.plotter.add_mesh(points, color=POINT_COLOR, **style)
            self.plotter.add_text(view["label"].replace("__", " · "), font_size=10, color="white", render=False)
        self.plotter.render()

    def _fit(self):
        if self.points is None:
            return
        self.plotter.subplot(0, 0)
        centered = self.points - self.points.mean(axis=0)
        values, vectors = np.linalg.eigh(centered.T @ centered)
        if values[1] > 0 and values[0] < .08 * values[1]:
            normal = vectors[:, 0]
            if normal[np.argmax(np.abs(normal))] < 0:
                normal = -normal
            up = (0, 1, 0) if abs(normal[2]) > .9 else (0, 0, 1)
            self.plotter.view_vector(normal, viewup=up, render=False)
        else:
            self.plotter.view_isometric(render=False)
        self.plotter.reset_camera(render=False)
        for renderer in self.plotter.renderers:
            renderer.ResetCameraClippingRange()
        self.plotter.render()

    def save_snapshot(self, path: Path):
        """Save the current linked point views as a PNG."""
        self.plotter.screenshot(str(path))

    def close_view(self):
        self.plotter.close()
