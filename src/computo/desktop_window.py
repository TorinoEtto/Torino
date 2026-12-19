"""Desktop workflows built on the same core operations as the CLI."""

from dataclasses import dataclass
import json
from pathlib import Path
from threading import Event

import pyarrow as pa
from PySide6.QtCore import QObject, QRunnable, QSignalBlocker, Qt, QThreadPool, QUrl, Signal, Slot
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
    QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
    QProgressBar, QPushButton, QSpinBox, QSplitter, QStatusBar, QTableWidget, QTableWidgetItem,
    QToolBar, QVBoxLayout, QWidget,
)

from .cloud_export import export_cloud
from .compute import FEATURES, Neighborhood, compute_features
from .conformity import validate_dataset, matching_geometry
from .derived import OPERATIONS, derive_feature
from .feature_groups import GROUPS, feature_group
from .io import import_cloud
from .specification import (
    COORDINATES, build_dataset, create_dataset_specification, engine_change_message, load_dataset_specification, save_dataset_specification, validate_specification,
)
from .report import write_report
from .statistics import analyze
from .store import load_scene, read_metadata, save_scene, write_metadata

SCENE_FILTER = "Point clouds (*.las *.laz *.ply *.e57 *.parquet);;All files (*)"
FEATURE_DEFAULTS = ("planarity", "surface_variation", "number_of_neighbors")


def _load(path):
    return load_scene(path) if path.suffix.lower() == ".parquet" else import_cloud(path)


def _values(text):
    return text.replace(",", " ").split()


def _features(table):
    metadata = read_metadata(table)
    return [name for name in table.column_names if name in metadata["features"]]


def _label_fields(table):
    metadata = read_metadata(table)
    candidates = [name for name in metadata["label_candidates"] if name in table.column_names]
    return candidates + [
        field.name for field in table.schema
        if field.name.startswith("attr__") and field.name not in candidates
        and any(test(field.type) for test in (
            pa.types.is_integer, pa.types.is_floating, pa.types.is_string, pa.types.is_boolean,
        ))
    ]


@dataclass
class Scene:
    path: Path
    table: pa.Table
    label_field: str | None
    dataset: pa.Table | None = None
    linked_geometry: pa.Table | None = None

    @classmethod
    def from_table(cls, path, table):
        fields = _label_fields(table)
        dataset = table if "dataset" in read_metadata(table) else None
        return cls(path, table, fields[0] if fields else None, dataset)

    @property
    def name(self):
        return read_metadata(self.table)["source_name"]

    @property
    def display_name(self):
        return self.path.name if self.dataset is self.table else self.name

    @property
    def geometry(self):
        if self.linked_geometry is not None:
            return self.linked_geometry
        if all(axis in self.table.column_names for axis in COORDINATES):
            return self.table
        return None


class JobSignals(QObject):
    progress = Signal(int, int)
    completed = Signal(object)
    failed = Signal(str)
    cancelled = Signal()


class Job(QRunnable):
    def __init__(self, operation):
        super().__init__()
        self.operation = operation
        self.stop_requested = Event()
        self.signals = JobSignals()

    @Slot()
    def run(self):
        try:
            result = self.operation(self.signals.progress.emit, self.stop_requested.is_set)
        except InterruptedError:
            self.signals.cancelled.emit()
        except Exception as error:
            self.signals.failed.emit(str(error) or type(error).__name__)
        else:
            self.signals.completed.emit(result)


def _cancel_point(cancelled):
    if cancelled():
        raise InterruptedError


class RecipeDialog(QDialog):
    def __init__(self, parent, scene):
        super().__init__(parent)
        self.setWindowTitle("Create dataset specification")
        self.resize(540, 510)
        self.scene = scene
        self.label_spec = None
        self.columns = QListWidget()
        self.columns.setAccessibleName("Dataset specification column order")
        self.columns.setDragDropMode(QListWidget.DragDropMode.InternalMove)
        for name in _features(scene.table):
            item = QListWidgetItem(name, self.columns)
            item.setCheckState(Qt.CheckState.Checked)
        self.z_score_standardisation = QCheckBox("Fit z-score standardisation on this scene")
        self.coordinates = QCheckBox("Include X, Y and Z as model columns")
        self.attributes = QLineEdit()
        self.attributes.setPlaceholderText("For example, red, green, blue, intensity")
        self.mapping = QPushButton("Edit class mapping")
        self.mapping.setEnabled(scene.label_field is not None)
        self.mapping.clicked.connect(self._mapping_editor)
        self.mapping_status = QLabel("No label mapping selected")
        from_file = QPushButton("Load mapping JSON")
        from_file.clicked.connect(self._load_labels)
        labels = QHBoxLayout()
        labels.addWidget(self.mapping)
        labels.addWidget(from_file)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Select columns and drag them into export order."))
        layout.addWidget(self.columns, 1)
        layout.addWidget(self.z_score_standardisation)
        layout.addWidget(self.coordinates)
        form = QFormLayout()
        form.addRow("Source attributes", self.attributes)
        layout.addLayout(form)
        layout.addLayout(labels)
        layout.addWidget(self.mapping_status)
        layout.addWidget(buttons)

    def _mapping_editor(self):
        field = self.scene.label_field
        unique = self.scene.table[field].unique()
        if len(unique) > 250:
            QMessageBox.information(self, "Class mapping", "The selected field has more than 250 values. Load a mapping JSON file.")
            return
        values = [value for value in unique.to_pylist() if value is not None]
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Class mapping · {field}")
        dialog.resize(430, 340)
        grid = QTableWidget(len(values), 2)
        grid.setHorizontalHeaderLabels(["Source value", "Class name"])
        grid.horizontalHeader().setStretchLastSection(True)
        previous = {
            json.dumps(entry["value"]): entry["class"]
            for entry in (self.label_spec or {}).get("mapping", [])
        }
        for index, value in enumerate(values):
            raw = QTableWidgetItem(json.dumps(value, ensure_ascii=False))
            raw.setFlags(raw.flags() & ~Qt.ItemFlag.ItemIsEditable)
            grid.setItem(index, 0, raw)
            name = previous.get(json.dumps(value), str(value))
            grid.setItem(index, 1, QTableWidgetItem(name or ""))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("Leave a class name empty to ignore that value."))
        layout.addWidget(grid)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.label_spec = {"field": field, "mapping": [
                {"value": value, "class": grid.item(index, 1).text().strip() or None}
                for index, value in enumerate(values)
            ]}
            self.mapping_status.setText(f"Using {field.removeprefix('attr__')} as the label field")

    def _load_labels(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Load class mapping", "", "JSON (*.json)")
        if not filename:
            return
        try:
            value = json.loads(Path(filename).read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                raise ValueError("The mapping must be a JSON object.")
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Cannot load mapping", str(error))
            return
        self.label_spec = value
        self.mapping_status.setText(Path(filename).name)

    def selected_columns(self):
        return [
            self.columns.item(index).text() for index in range(self.columns.count())
            if self.columns.item(index).checkState() == Qt.CheckState.Checked
        ]


class MainWindow(QMainWindow):
    def __init__(self, *, with_view=True):
        super().__init__()
        self.setWindowTitle("CompuTO Features")
        self.resize(1330, 800)
        self.scenes = []
        self._job = None
        self._on_result = None
        self._closing = False
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.library = QListWidget()
        self.library.setAccessibleName("Scenes")
        self.library.currentRowChanged.connect(self._scene_changed)
        self.remove_scene_button = QPushButton("Remove selected scene")
        self.remove_scene_button.setToolTip("Remove the scene from this session and keep its files.")
        self.remove_scene_button.clicked.connect(self.remove_selected_scene)
        self.label_field = QComboBox()
        self.label_field.setAccessibleName("Scene label field")
        self.label_field.currentIndexChanged.connect(self._label_changed)
        self.scene_summary = QLabel("Open a point cloud to begin.")
        self.scene_summary.setWordWrap(True)
        self.local_features = QListWidget()
        self.local_features.setAccessibleName("Features to compute")
        self.feature_group = QComboBox()
        self.feature_group.setAccessibleName("Feature group")
        self.feature_group.addItem("All groups", None)
        for group in GROUPS:
            self.feature_group.addItem(group.capitalize(), group)
        self.feature_group.currentIndexChanged.connect(self._filter_features)
        display_order = [*FEATURE_DEFAULTS, *(name for name in sorted(FEATURES) if name not in FEATURE_DEFAULTS)]
        for name in display_order:
            item = QListWidgetItem(name, self.local_features)
            item.setCheckState(Qt.CheckState.Checked if name in FEATURE_DEFAULTS else Qt.CheckState.Unchecked)
        self.radii = QLineEdit("0.02, 0.03")
        self.radii.setPlaceholderText("0.02, 0.03")
        self.knn = QLineEdit()
        self.knn.setPlaceholderText("12, 24")
        self.unit = QLineEdit()
        self.unit.setPlaceholderText("Source coordinate unit")
        self.storage_dtype = QComboBox()
        self.storage_dtype.addItems(["float32", "float64"])
        self.workers = QSpinBox()
        self.workers.setRange(0, 1024)
        self.workers.setSpecialValueText("Automatic")
        self.offset = QLineEdit()
        self.offset.setPlaceholderText("Optional radius or k:32")
        self.compute_button = QPushButton("Compute selected features")
        self.compute_button.clicked.connect(self.compute_scene)
        self.derive_button = QPushButton("Derive from stored features")
        self.derive_button.clicked.connect(self._derive)

        sidebar = QWidget()
        left = QVBoxLayout(sidebar)
        left.setContentsMargins(12, 12, 12, 12)
        left.addWidget(QLabel("Scenes"))
        left.addWidget(self.library, 2)
        left.addWidget(self.remove_scene_button)
        left.addWidget(self.scene_summary)
        form = QFormLayout()
        form.addRow("Label field", self.label_field)
        form.addRow("Radii", self.radii)
        form.addRow("Neighbors (k)", self.knn)
        form.addRow("Radius unit", self.unit)
        form.addRow("Offset support", self.offset)
        form.addRow("Feature storage precision", self.storage_dtype)
        form.addRow("Calculation workers", self.workers)
        left.addLayout(form)
        left.addWidget(QLabel("Features"))
        left.addWidget(self.feature_group)
        left.addWidget(self.local_features, 3)
        left.addWidget(self.compute_button)
        left.addWidget(self.derive_button)

        if with_view:
            from .desktop_view import LinkedViews
            self.views = LinkedViews()
        else:
            self.views = QLabel("Preview unavailable")
        self.with_view = with_view
        splitter = QSplitter()
        splitter.addWidget(sidebar)
        splitter.addWidget(self.views)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([280, 1050])
        self.setCentralWidget(splitter)

        toolbar = QToolBar("Dataset actions", self)
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        self.open_action = self._action(toolbar, "Open scenes", self._open_dialog, QKeySequence.StandardKey.Open)
        self.save_action = self._action(toolbar, "Save feature store", self._save_feature_store, QKeySequence.StandardKey.Save)
        toolbar.addSeparator()
        self.specification_action = self._action(toolbar, "Create dataset specification", self._create_dataset_specification)
        self.build_action = self._action(toolbar, "Build dataset", self._build_dataset)
        self.validate_action = self._action(toolbar, "Validate dataset", self._validate_dataset)
        self.export_action = self._action(toolbar, "Export", self._export)
        toolbar.addSeparator()
        self.analyze_action = self._action(toolbar, "Analyze scenes", self._analyze)
        self.link_action = self._action(toolbar, "Link source geometry", self._choose_geometry)
        self.snapshot_action = self._action(toolbar, "Save view", self._save_view)

        self.progress = QProgressBar()
        self.progress.setFixedWidth(150)
        self.progress.hide()
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel_job)
        self.cancel_button.hide()
        status = QStatusBar()
        self.setStatusBar(status)
        status.addPermanentWidget(self.progress)
        status.addPermanentWidget(self.cancel_button)
        status.showMessage("Ready")
        self._refresh_actions()

    def _action(self, toolbar, label, callback, shortcut=None):
        action = QAction(label, self)
        action.triggered.connect(callback)
        if shortcut is not None:
            action.setShortcut(shortcut)
        toolbar.addAction(action)
        return action

    def current_scene(self):
        index = self.library.currentRow()
        return self.scenes[index] if 0 <= index < len(self.scenes) else None

    def remove_selected_scene(self):
        index = self.library.currentRow()
        if self._job is not None or not 0 <= index < len(self.scenes):
            return
        scene = self.scenes.pop(index)
        with QSignalBlocker(self.library):
            self.library.takeItem(index)
            self.library.setCurrentRow(min(index, len(self.scenes) - 1))
        self._scene_changed(self.library.currentRow())
        self.statusBar().showMessage(f"Removed {scene.display_name} from this session.")

    def _refresh_actions(self):
        scene = self.current_scene()
        available = self._job is None
        active = available and scene is not None
        self.library.setEnabled(available)
        self.remove_scene_button.setEnabled(active)
        self.open_action.setEnabled(available)
        self.label_field.setEnabled(active)
        for widget in (self.radii, self.knn, self.unit, self.offset, self.storage_dtype, self.workers, self.feature_group, self.local_features):
            widget.setEnabled(active)
        self.compute_button.setEnabled(active and all(axis in scene.table.column_names for axis in ("x", "y", "z"))
                                       and scene.dataset is not scene.table)
        self.save_action.setEnabled(active)
        has_features = active and bool(_features(scene.table))
        self.derive_button.setEnabled(has_features and scene.dataset is not scene.table)
        self.specification_action.setEnabled(has_features and scene.dataset is not scene.table)
        self.build_action.setEnabled(active and scene.dataset is not scene.table)
        self.analyze_action.setEnabled(active and (has_features or scene.dataset is not None))
        self.validate_action.setEnabled(active and scene.dataset is not None)
        self.export_action.setEnabled(active and (has_features or scene.dataset is not None))
        self.link_action.setEnabled(active and scene.dataset is scene.table
                                    and not all(axis in scene.table.column_names for axis in COORDINATES))
        self.snapshot_action.setEnabled(active and self.with_view and scene.geometry is not None)

    def _scene_changed(self, _index):
        scene = self.current_scene()
        self.label_field.blockSignals(True)
        self.label_field.clear()
        self.label_field.addItem("No labels", None)
        if scene is not None:
            for field in _label_fields(scene.table):
                self.label_field.addItem(field.removeprefix("attr__"), field)
            index = self.label_field.findData(scene.label_field)
            self.label_field.setCurrentIndex(max(0, index))
        self.label_field.blockSignals(False)
        self._refresh_scene(reset_camera=True)

    def _refresh_scene(self, *, reset_camera):
        scene = self.current_scene()
        if scene is not None:
            name = read_metadata(scene.table)["source_name"]
            count = len(_features(scene.table))
            summary = f"{name}\n{scene.table.num_rows:,} points · {count} stored features"
            if scene.dataset is not None:
                summary += " · Specification applied"
            if scene.linked_geometry is not None:
                summary += "\nSource geometry linked"
            self.scene_summary.setText(summary)
        else:
            self.scene_summary.setText("Open a point cloud to begin.")
        if self.with_view:
            if scene is None:
                self.views.set_scene(None)
            else:
                self.views.set_scene(scene.table, scene.dataset, scene.label_field,
                                     geometry=scene.geometry, reset_camera=reset_camera)
        self._refresh_actions()

    def _label_changed(self, _index):
        scene = self.current_scene()
        if scene is not None:
            scene.label_field = self.label_field.currentData()
            self._refresh_scene(reset_camera=False)

    def _filter_features(self, _index):
        group = self.feature_group.currentData()
        for index in range(self.local_features.count()):
            item = self.local_features.item(index)
            item.setHidden(group is not None and feature_group(item.text()) != group)

    def _choose_geometry(self):
        scene = self.current_scene()
        path, _ = QFileDialog.getOpenFileName(self, "Link original point cloud", str(scene.path.parent), SCENE_FILTER)
        if path:
            self.link_geometry(path)

    def link_geometry(self, path):
        """Associate verified coordinates with the selected dataset for the current session."""
        scene = self.current_scene()
        if scene is None or not self.link_action.isEnabled():
            return

        def verify(_progress, cancelled):
            source = _load(Path(path))
            if not all(axis in source.column_names for axis in COORDINATES):
                raise ValueError("Choose the original point cloud or a feature store with X, Y and Z.")
            _cancel_point(cancelled)
            xyz = matching_geometry(scene.table, source)
            columns = {"point_id": scene.table["point_id"], **dict(zip(COORDINATES, xyz.T))}
            _cancel_point(cancelled)
            return write_metadata(pa.table(columns), read_metadata(source))

        def linked(geometry):
            scene.linked_geometry = geometry
            self._refresh_scene(reset_camera=True)

        self._start("Verifying source geometry…", verify, linked)

    def _start(self, message, operation, completed=None):
        if self._job is not None:
            return
        self.statusBar().showMessage(message)
        self.progress.setRange(0, 0)
        self.progress.show()
        self.cancel_button.setEnabled(True)
        self.cancel_button.show()
        job = Job(operation)
        job.signals.progress.connect(self._progress)
        job.signals.completed.connect(self._finished)
        job.signals.failed.connect(self._failed)
        job.signals.cancelled.connect(self._cancelled)
        self._job = job
        self._on_result = completed
        self._refresh_actions()
        self.pool.start(job)

    @Slot(int, int)
    def _progress(self, completed, total):
        self.progress.setRange(0, max(1, total))
        self.progress.setValue(completed)

    def _cleanup_job(self, message):
        self._job = None
        callback, self._on_result = self._on_result, None
        self.progress.hide()
        self.cancel_button.hide()
        self.statusBar().showMessage(message)
        self._refresh_actions()
        return callback

    @Slot(object)
    def _finished(self, result):
        callback = self._cleanup_job("Done")
        if self._closing:
            self.close()
        elif callback is not None:
            callback(result)

    @Slot(str)
    def _failed(self, message):
        self._cleanup_job("Operation failed")
        if self._closing:
            self.close()
        else:
            QMessageBox.warning(self, "CompuTO Features", message)

    @Slot()
    def _cancelled(self):
        self._cleanup_job("Cancelled")
        if self._closing:
            self.close()

    def cancel_job(self):
        if self._job is not None:
            self._job.stop_requested.set()
            self.cancel_button.setEnabled(False)
            self.statusBar().showMessage("Cancelling…")

    def _open_dialog(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Open point clouds or Parquet scenes", "", SCENE_FILTER)
        if paths:
            self.open_paths(paths)

    def open_paths(self, paths):
        known = {scene.path for scene in self.scenes}
        paths = list(dict.fromkeys(Path(path).resolve() for path in paths))
        paths = [path for path in paths if path not in known]
        if not paths:
            return

        def load(progress, cancelled):
            results = []
            for index, path in enumerate(paths, 1):
                _cancel_point(cancelled)
                results.append(Scene.from_table(path, _load(path)))
                progress(index, len(paths))
            _cancel_point(cancelled)
            return results

        def loaded(scenes):
            for scene in scenes:
                self.scenes.append(scene)
                self.library.addItem(scene.display_name)
            self.library.setCurrentRow(len(self.scenes) - len(scenes))
            warnings = [message for scene in scenes for message in read_metadata(scene.table).get("import_warnings", ())]
            if warnings:
                QMessageBox.warning(self, "Input format", "\n".join(warnings))

        self._start("Opening scenes…", load, loaded)

    def compute_scene(self):
        scene = self.current_scene()
        if scene is None:
            return
        try:
            unit = self.unit.text().strip() or None
            scales = [Neighborhood("radius", value, unit) for value in _values(self.radii.text())]
            scales.extend(Neighborhood("knn", int(value)) for value in _values(self.knn.text()))
            selected = [
                self.local_features.item(i).text() for i in range(self.local_features.count())
                if self.local_features.item(i).checkState() == Qt.CheckState.Checked
                and not self.local_features.item(i).isHidden()
            ]
            support_text = self.offset.text().strip()
            support = None
            if support_text:
                support = (Neighborhood("knn", int(support_text[2:])) if support_text.startswith("k:")
                           else Neighborhood("radius", support_text, unit))
            if not selected:
                raise ValueError("Select at least one feature.")
        except ValueError as error:
            QMessageBox.warning(self, "Invalid calculation settings", str(error))
            return

        storage = self.storage_dtype.currentText()
        workers = self.workers.value() or None

        def compute(progress, cancelled):
            return compute_features(scene.table, scales, selected, offset_support=support, storage_dtype=storage,
                                    workers=workers, progress=progress, cancelled=cancelled)

        def completed(table):
            scene.table = table
            self._refresh_scene(reset_camera=False)

        self._start("Computing features…", compute, completed)

    def _derive(self):
        scene = self.current_scene()
        operation, accepted = QInputDialog.getItem(self, "Derive feature", "Operation", list(OPERATIONS), editable=False)
        if not accepted:
            return
        prompts = {
            "gradient": ("Smaller scale", "Larger scale"), "contrast": ("Source column",),
            "normal_change": ("nx column", "ny column", "nz column"),
            "normal_mean_angle": ("nx column", "ny column", "nz column"),
        }
        columns = []
        for prompt in prompts[operation]:
            column, accepted = QInputDialog.getItem(
                self, "Derive feature", prompt, _features(scene.table), editable=False,
            )
            if not accepted:
                return
            columns.append(column)

        neighborhood = None
        if operation == "contrast" and read_metadata(scene.table)["features"][columns[0]]["neighborhood"] is None:
            value, accepted = QInputDialog.getText(self, "Derive feature", "Neighborhood radius or k:32")
            if not accepted:
                return
            try:
                value = value.strip()
                unit = self.unit.text().strip() or None
                neighborhood = (Neighborhood("knn", int(value[2:])) if value.startswith("k:")
                                else Neighborhood("radius", value, unit))
            except ValueError as error:
                QMessageBox.warning(self, "Invalid neighborhood", str(error))
                return

        def completed(table):
            scene.table = table
            self._refresh_scene(reset_camera=False)

        storage = self.storage_dtype.currentText()
        self._start("Deriving feature…", lambda progress, cancelled: derive_feature(
            scene.table, operation, columns, neighborhood=neighborhood, storage_dtype=storage, progress=progress, cancelled=cancelled,
        ), completed)

    def _destination(self, title, filename, filters, default_suffix):
        chosen, selected_filter = QFileDialog.getSaveFileName(self, title, filename, filters)
        if not chosen:
            return None
        path = Path(chosen)
        if not path.suffix:
            extension = next((token[1:] for token in selected_filter.split() if token.startswith("*.")), "")
            path = path.with_suffix(extension.rstrip(");") if extension else default_suffix)
        if any(path.resolve() == scene.path for scene in self.scenes):
            QMessageBox.warning(self, title, "Choose an output path different from the open input file.")
            return None
        return path

    def _save_feature_store(self):
        scene = self.current_scene()
        path = self._destination("Save feature store", f"{Path(scene.name).stem}-feature-store.parquet",
                                 "Parquet (*.parquet)", ".parquet")
        if path:
            def save(_progress, cancelled):
                _cancel_point(cancelled)
                save_scene(scene.table, path)
            self._start("Saving feature store…", save)

    def _create_dataset_specification(self):
        scene = self.current_scene()
        dialog = RecipeDialog(self, scene)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        columns = dialog.selected_columns()
        attributes = _values(dialog.attributes.text())
        coordinates = dialog.coordinates.isChecked()
        z_score_standardisation = dialog.z_score_standardisation.isChecked()
        labels = dialog.label_spec
        path = self._destination("Save dataset specification", "dataset_spec.json", "JSON (*.json)", ".json")
        if path:
            def create(_progress, cancelled):
                specification = create_dataset_specification(scene.table, columns, attributes=attributes, coordinates=coordinates,
                                       labels=labels, z_score_standardisation=z_score_standardisation)
                _cancel_point(cancelled)
                save_dataset_specification(specification, path)
            self._start("Creating dataset specification…", create)

    def _build_dataset(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open dataset specification", "", "JSON (*.json)")
        if not path:
            return
        scene = self.current_scene()
        try:
            specification = load_dataset_specification(path)
        except (OSError, ValueError, KeyError) as error:
            QMessageBox.warning(self, "Invalid dataset specification", str(error))
            return
        modes = ["Use the specified class mapping", "Build as unlabeled"]
        index = 0 if scene.label_field or specification["labels"] is None else 1
        mode, accepted = QInputDialog.getItem(self, "Build dataset", "Labels", modes, index, False)
        if accepted:
            workers = self.workers.value() or None

            def applied(dataset):
                scene.dataset = dataset
                self._refresh_scene(reset_camera=False)

                changes = read_metadata(dataset)["dataset"].get("engine_changes", {})
                if changes:
                    QMessageBox.information(self, "Calculation engine changed", "\n".join(
                        engine_change_message(name, change) for name, change in changes.items()
                    ))

            self._start("Building dataset…", lambda progress, cancelled: build_dataset(
                scene.table, specification, unlabeled=mode == modes[1], workers=workers,
                progress=progress, cancelled=cancelled,
            ), applied)

    def _validate_dataset(self):
        scene = self.current_scene()
        candidates = [other for other in self.scenes if other is not scene and other.dataset is not None]
        against = None
        if candidates:
            labels = ["Validate this dataset only", *[f"{i}. {other.display_name}" for i, other in enumerate(candidates, 1)]]
            mode, accepted = QInputDialog.getItem(self, "Validate dataset", "Compare against", labels, editable=False)
            if not accepted:
                return
            if mode != labels[0]:
                against = candidates[labels.index(mode) - 1]

        def present(report):
            lines = []
            for result in (report, report.get("against")):
                if result:
                    for key in ("errors", "warnings", "skipped"):
                        lines.extend(f"{key.capitalize()} · {item}" for item in result[key])
            QMessageBox.information(
                self, "Dataset conformity", "\n".join(["Conformant" if report["ok"] else "Errors found", *lines]),
            )

        self._start("Validating dataset…", lambda _progress, _cancelled: validate_dataset(
            scene.dataset, against=against.dataset if against is not None else None,
            left_geometry=scene.geometry,
            right_geometry=against.geometry if against is not None else None,
        ), present)

    def _analyze(self):
        scenes = [self.current_scene()]
        if len(self.scenes) > 1:
            mode, accepted = QInputDialog.getItem(
                self, "Analyze scenes", "Use", ["All open scenes", "Current scene"], editable=False,
            )
            if not accepted:
                return
            if mode == "All open scenes":
                scenes = list(self.scenes)
        use_datasets = all(scene.dataset is not None for scene in scenes)
        fields = {scene.label_field for scene in scenes} if not use_datasets else {None}
        field = next(iter(fields)) if len(fields) == 1 else None
        tables = [scene.dataset if use_datasets else scene.table for scene in scenes]
        dialog = QDialog(self)
        dialog.setWindowTitle("Analysis settings")
        form = QFormLayout(dialog)
        unlabeled = QCheckBox("Distributions and correlations only")
        positive = QLineEdit()
        positive.setPlaceholderText("Optional class name")
        ignored = QLineEdit()
        ignored.setPlaceholderText("Optional comma-separated class names")
        leaving_labels_out = field is None and not use_datasets
        unlabeled.setChecked(leaving_labels_out)
        positive.setEnabled(not leaving_labels_out)
        ignored.setEnabled(not leaving_labels_out)
        unlabeled.toggled.connect(lambda checked: positive.setEnabled(not checked))
        unlabeled.toggled.connect(lambda checked: ignored.setEnabled(not checked))
        sample = QSpinBox()
        sample.setRange(2, 1_000_000)
        sample.setValue(20_000)
        all_points = QCheckBox("All points")
        all_points.toggled.connect(lambda checked: sample.setEnabled(not checked))
        groups = QComboBox()
        groups.addItem("All groups", None)
        for group in GROUPS:
            groups.addItem(group.capitalize(), group)
        cross = QCheckBox("Include cross-correlation between groups")
        groups.currentIndexChanged.connect(lambda index: cross.setEnabled(index == 0))
        mapping_path = QLineEdit()
        mapping_path.setPlaceholderText("Use the configured class mapping by default")
        browse_mapping = QPushButton("Browse…")

        def browse():
            path, _ = QFileDialog.getOpenFileName(dialog, "Open class mapping or specification", "", "JSON (*.json)")
            if path:
                mapping_path.setText(path)
                unlabeled.setChecked(False)

        browse_mapping.clicked.connect(browse)
        mapping_row = QHBoxLayout()
        mapping_row.addWidget(mapping_path)
        mapping_row.addWidget(browse_mapping)
        form.addRow("Unlabeled mode", unlabeled)
        form.addRow("Mapping or specification", mapping_row)
        form.addRow("Positive class", positive)
        form.addRow("Ignore classes", ignored)
        form.addRow("Maximum points per population", sample)
        form.addRow("", all_points)
        form.addRow("Feature group", groups)
        form.addRow("", cross)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        path = QFileDialog.getExistingDirectory(self, "Select report output directory")
        if not path:
            return
        if (Path(path) / "report.html").exists() and QMessageBox.question(
            self, "Replace report", "This directory already contains a report. Replace its outputs?",
        ) != QMessageBox.StandardButton.Yes:
            return
        only_distributions = unlabeled.isChecked()
        selected_positive = (positive.text().strip() or None) if not only_distributions else None
        ignored_classes = [key.strip() for key in ignored.text().split(",") if key.strip()] if not only_distributions else []
        sample_size = None if all_points.isChecked() else sample.value()
        group = groups.currentData()
        cross_correlation = group is None and cross.isChecked()
        label_file = mapping_path.text().strip()

        def report(progress, cancelled):
            config = json.loads(Path(label_file).read_text(encoding="utf-8")) if label_file and not only_distributions else None
            specification = validate_specification(config) if isinstance(config, dict) and {"specification_version", "recipe_version"} & config.keys() else None
            labels = config if specification is None else None
            if len(fields) > 1 and config is None and not only_distributions:
                raise ValueError("Choose a class mapping JSON or use the same label field for every scene.")
            result = analyze(
                tables, label_field=None if only_distributions else field, unlabeled=only_distributions,
                labels=labels, specification=specification,
                positive=selected_positive, ignore=ignored_classes, sample_size=sample_size,
                group=group, cross_correlation=cross_correlation,
                progress=progress, cancelled=cancelled,
            )
            _cancel_point(cancelled)
            return write_report(result, path)

        def show_report(result):
            url = QUrl.fromLocalFile(str(result))
            if not QDesktopServices.openUrl(url):
                QMessageBox.information(self, "Report saved", str(result))

        self._start("Analyzing features…", report, show_report)

    def _export(self):
        scene = self.current_scene()
        output = self._destination(
            "Export dataset" if scene.dataset is not None else "Export stored features",
            f"{Path(scene.name).stem}-export.parquet",
            "Parquet (*.parquet);;LAS (*.las);;LAZ (*.laz);;PLY (*.ply);;E57 (*.e57)", ".parquet",
        )
        if output is None:
            return
        table = scene.dataset if scene.dataset is not None else scene.table
        geometry = scene.geometry

        def export(_progress, cancelled):
            _cancel_point(cancelled)
            if output.suffix.lower() == ".parquet":
                save_scene(table, output)
                return None
            return export_cloud(table, output, geometry=geometry)

        def exported(manifest):
            if manifest and manifest.get("omitted_columns"):
                self.statusBar().showMessage("Export saved. The JSON sidecar lists attributes omitted by this format.")

        self._start("Exporting…", export, exported)

    def _save_view(self):
        path = self._destination("Save linked views", "linked-views.png", "PNG image (*.png)", ".png")
        if path:
            try:
                self.views.save_snapshot(path)
            except (OSError, ValueError, RuntimeError) as error:
                QMessageBox.warning(self, "Cannot save view", str(error))
            else:
                self.statusBar().showMessage(f"Saved {path.name}")

    def closeEvent(self, event):
        if self._job is not None:
            self._closing = True
            self.cancel_job()
            event.ignore()
        else:
            if self.with_view:
                self.views.close_view()
            super().closeEvent(event)
