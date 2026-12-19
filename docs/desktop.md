# Desktop workflow

Install the Python package and desktop dependencies in the environment you want
to run, then open a point cloud or a saved Parquet cache.

```sh
python -m pip install ".[desktop]"
torino-gui sample_data/SanFrancesco_scene11.las
```

You can also run `python -m torino_features.desktop`. On Linux with an X11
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

subprocess.Popen([sys.executable, "-m", "torino_features.desktop"])
```

If you want to open a scene immediately, append its path to the command.
The separate process leaves Spyder's Qt binding and event loop available to
the IDE.

## Compare scales and prepare a dataset

1. Use **Open scenes** to select LAS, LAZ, PLY, E57 or Parquet files. Select
   a scene in the sidebar and confirm its label field if you need class
   displays or raw label statistics. **Remove selected scene** closes the
   selected scene in the current session and preserves its files. Save any
   computed cache or applied dataset you want to keep before closing it.
2. Enter one or more radii or neighbor counts. Use the radius unit that the
   source coordinates are expressed in. **Engine** defaults to Auto and uses
   the optional jakteristics engine for eligible radius features when installed.
   Use **Feature group** to show the geometric or radiometric features.
   Select features and click
   **Compute selected features**. To fit offset at a separate scale, select
   the offset feature and enter a support radius or a value such as `k:32`.
3. Pick one cached feature in each view selector. Pan, rotate or zoom on
   either side. **Fit views** restores the shared camera. Two scales of the
   same feature use one display range. RGB and mapped or raw labels are
   available when the scene contains them. The viewer shows up to 90,000
   sampled points. Calculations and dataset exports use the full scene.
4. Use **Save cache** to keep computed columns. In **Create dataset specification**,
   choose and order the columns and select the optional standardization. Edit a
   class map or load a mapping JSON file. Use **Apply dataset specification** on
   the active scene and choose labeled or unlabeled mode. Applied datasets are
   kept separately from their untransformed feature caches.
5. Use **Check dataset**, **Analyze scenes**, **Export**, or **Save view** to
   inspect conformity, write reports, export cached values, or capture the
   linked views. To compare several datasets with different source class
   conventions, apply the same dataset specification to each scene first.

The desktop runs import, feature computation, specification application and report
creation in a background worker. Progress is shown when the core has a
meaningful unit of work. Cancel during feature computation between blocks or
during analysis between groups of comparisons. File reads and final writes
finish their current operation before returning. An interrupted calculation
leaves the previous table available.

A Parquet training export that excludes XYZ still opens for dataset checks.
To view its saved feature values, select the Parquet scene, click
**Link source geometry**, and choose the original point cloud or a source
Parquet cache containing XYZ. Torino verifies the source fingerprint and point
IDs before displaying the saved features and labels. The link applies to the
current session. It also supplies coordinates for point-cloud export while
leaving the Parquet model columns unchanged.

The CLI calls the same JSON file a dataset recipe. Existing JSON files can be
opened directly by **Apply dataset specification**.

[Dataset specification and CLI examples](recipes.md) · [Analysis and report options](statistics.md)
