# Torino Features

Torino Features imports point clouds and computes geometric features at multiple
scales. Each Parquet file represents one scene and carries its source fingerprint,
attributes, and feature definitions in a JSON manifest in the Arrow schema metadata.

Install in a Python environment with `python -m pip install .`. To run the
development checks, install with `python -m pip install -e '.[test]'` and run
`python -m pytest`.

For the desktop app, install with `python -m pip install ".[desktop]"` and run
`torino-gui`. The [desktop tutorial](docs/desktop.md) covers linked 3D views,
recipes, reports and launching from Spyder.

## Import, compute and export

```sh
torino-features import scan.las scene.parquet
torino-features compute scene.parquet computed.parquet \
  --radius 0.015 --radius 0.02 --radius-unit m --knn 32 \
  --feature planarity --feature number_of_neighbors
torino-features inspect computed.parquet
torino-features export computed.parquet selected.parquet \
  --column planarity__radius_0p015_m --column number_of_neighbors__knn_32
```

The same commands are available through `python -m torino_features`. The
`torino_features` Python API exposes `import_cloud`, `compute_features`,
`Neighborhood` and `export_features`. The `torino_features.store` module loads
and saves Arrow tables as Parquet. The CLI writes a JSON run record to stderr on
success. Use `compute computed.parquet computed.parquet ...` to extend a
cache in place. A matching column is reused and updates are written atomically.

Import accepts LAS, LAZ, PLY (ASCII or binary, including CRLF headers) and E57.
Coordinate values keep their original scale. For formats without a declared unit,
`--radius-unit` documents the unit supplied by the user. E57 coordinates are in
metres. Every E57 scan is transformed by its pose into the file coordinate system.
Scan IDs and poses are retained, and unsupported E57 extension fields are listed
per scan. PLY vertex properties and LAS point dimensions are stored as source
attributes. Label detection suggests candidates in the manifest.

The [feature definitions](docs/geometry.md) cover the covariance descriptors,
normals, verticality, roughness, and multi-scale offset. Use a separate support
scale to measure the distance to a plane fitted at that scale:

```sh
torino-features compute scene.parquet features.parquet \
  --radius 0.02 --offset-radius 0.10 --radius-unit m \
  --feature planarity --feature offset
```

The offset column is `offset__radius_0p1_m`. The plane is fitted at 0.10 m
and uses coordinates only. A fixed support produces one column even if
several other scales are requested. The Python API takes an optional
`offset_support=Neighborhood("radius", "0.10", "m")`. Use `--offset-knn` or a kNN
neighborhood to specify a support size in points.

Torino computes all features with its own engine. Raw radiometric features
such as `red_raw` are computed once per point and need no neighborhood.
Median and IQR are computed at each requested scale.

The [CloudCompare validation](docs/cloudcompare-scene11.md) reports agreement
and limitations for the supplied Scene 11 reference.

Use [dataset recipes](docs/recipes.md) to freeze the model schema, class mappings
and training transformations, then apply them to validation or test clouds.
The conformity report covers schema, missing values, point spacing, distribution
shift and train/test overlap. The same guide describes export to LAS, LAZ, PLY
and E57 with JSON sidecars.

Analyze one or more scenes with the [statistics and reporting workflow](docs/statistics.md).
It produces a standalone interactive HTML file, CSV tables and PNG/SVG figures.

The computation uses one spatial index and processes queries in blocks. It retains
the scene and output feature columns in memory. See the [3-million-point
performance check](docs/performance.md) and [release guide](docs/release.md).

### Convert headerless ASCII point records

Use `convert-text` to describe a text file explicitly before importing the
resulting PLY. For ArCH with whitespace-separated coordinates, 8-bit RGB,
class codes and normals, use:

```sh
torino-features convert-text 9_SMV_chapel_10.txt chapel10.ply \
  --columns x:double,y:double,z:double,red:uchar,green:uchar,blue:uchar,class:uchar,nx:float,ny:float,nz:float
torino-features import chapel10.ply chapel10.parquet --coordinate-unit m
```

Use `--delimiter tab` or `--delimiter ,` for explicitly delimited files.
The input types determine the PLY property types. Direct point-cloud import
detects LAS, LAZ, PLY and E57 from the file header and warns when the extension
and detected format disagree.
