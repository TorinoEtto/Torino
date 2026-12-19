# Desktop workflow

Install the Python package and desktop dependencies in the environment you want
to run, then open a point cloud or a saved Parquet feature store.

```sh
python -m pip install ".[desktop]"
computo-gui sample_data/SanFrancesco_scene11.las
```

You can also run `python -m computo.desktop`. On Linux with an X11
session, Qt needs the system XCB and OpenGL libraries. On Debian or Ubuntu,
`libxcb-cursor0`, `libxcb-shape0`, `libegl1` and `libgl1` cover additional libraries used
during validation. Windows and macOS use the native Qt platform plugins.
Select a Python build for which the optional desktop libraries provide wheels.

## From Spyder

Install the desktop extra into Spyder's configured console interpreter.
Launch a separate desktop process from the IPython console or from a script.

```python
import subprocess
import sys

subprocess.Popen([sys.executable, "-m", "computo.desktop"])
```

If you want to open a scene immediately, append its path to the command.
The separate process leaves Spyder's Qt binding and event loop available to
the IDE.

## Compare scales and prepare a dataset

1. Use **Open scenes** to select LAS, LAZ, PLY, E57 or Parquet files. Select
   a scene in the sidebar and confirm its label field if you need class
   displays or raw label statistics. **Remove selected scene** closes the
   selected scene in the current session and preserves its files. Save any
   computed feature store or built dataset you want to keep before closing it.
2. Enter one or more radii or neighbor counts. Use the radius unit that the
   source coordinates are expressed in. Raw color and intensity features
   such as `red_raw` need no radius or neighbor count and appear once.
   Use **Feature group** to show the geometric or radiometric features.
   Select features and click
   **Compute selected features**. To fit offset at a separate scale, select
   the offset feature and enter a support radius or a value such as `k:32`.
   **Feature storage precision** sets float32 or float64. **Calculation workers**
   controls the number of CPU workers used for neighborhood computation.
3. Pick one stored feature in each view selector. Pan, rotate or zoom on
   either side. **Fit views** restores the shared camera. Two scales of the
   same feature use one display range. RGB and mapped or raw labels are
   available when the scene contains them. The viewer shows up to 90,000
   sampled points. Calculations and dataset exports use the full scene.
4. Use **Save feature store** to keep computed columns. In **Create dataset specification**,
   choose and order the columns and select the optional z-score standardisation. Edit a
   class map or load a mapping JSON file. Use **Build dataset** on
   the active scene and choose labeled or unlabeled mode. Built datasets are
   kept separately from their untransformed feature stores.
5. Use **Validate dataset**, **Analyze scenes**, **Export**, or **Save view** to
   inspect conformity, write reports, export stored features, or capture the
   linked views. To compare several datasets with different source class
   conventions, build each dataset from the same specification.

The desktop runs import, feature computation, dataset construction and report
creation in a background worker. Progress is shown as point batches or statistical populations complete. Cancel during feature computation between blocks or
during analysis between groups of comparisons. File reads and final writes
finish their current operation before returning. An interrupted calculation
leaves the previous table available.

A Parquet training export that excludes XYZ still opens for validation.
To view its saved feature values, select the Parquet scene, click
**Link source geometry**, and choose the original point cloud or a source
Parquet feature store containing XYZ. CompuTO Features verifies the source fingerprint and point
IDs before displaying the saved features and labels. The link applies to the
current session. It also supplies coordinates for point-cloud export while
leaving the Parquet model columns unchanged.

The CLI calls the same JSON file a dataset specification. Existing JSON files can be
opened directly by **Build dataset**.

[Dataset specification and CLI examples](dataset-specifications.md) · [Analysis and report options](statistics.md)
