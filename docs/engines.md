# Geometric calculation engines

The default `--engine auto` uses jakteristics for radius-based covariance
descriptors and normals when it is installed, and Torino for other columns.
The Torino implementation supports kNN and radius neighborhoods and handles
roughness, offsets, curvature, densities, heights and point attributes.

```sh
python -m pip install ".[fast]"
torino-features compute scene.parquet features.parquet \
  --radius 0.03 --radius-unit m --knn 32 --engine auto --feature planarity
```

Set `--engine torino` to reproduce a reference-engine cache. An explicit
`--engine jakteristics` requires the dependency and accelerates only the
supported radius columns. The API takes `engine=` and the desktop exposes
the same selection. All choices use the same column names. A cached column
with a different engine or version must be recalculated from the source
scene or opened with the engine recorded in its metadata.

The adapter converts jakteristics sample covariance eigenvalues to the
population convention and uses Torino's formulas, including the zero limit of
the eigenentropy term. The query point is counted. Sparse neighborhoods
with fewer than three points have missing covariance features. Normals use
the same sign rule as Torino. When the smallest eigenvalues are close within
the upstream eigenvector-association threshold, the adapter uses the Torino
plane fit to avoid incorrect normal directions. Differences can remain
because jakteristics returns native eigenvalues in single precision and the
spatial indexes can handle points at the radius boundary differently.
jakteristics documents a neighbor cap. Torino rejects a radius calculation
if it would silently truncate any neighborhood beyond 50,000 points.
The optional engine checks for cancellation between radius calls and while
fitting the reference normals.

A dataset specification records the engine per column. When required
jakteristics is unavailable, application stops with an installation hint.
`apply --allow-engine-fallback` or `apply_recipe(...,
allow_engine_fallback=True)` explicitly requests Torino in that case.
Conformity reports the substituted engine as an error against the original
specification. The cross-engine validation is empirical, so it does not
grant a general equivalence tolerance.

## Comparison on San Francesco scene 11

Both engines ran on the same 39,328 coordinates. The [full table](engine-comparison-scene11.csv)
contains Pearson r, MAE and valid-pair counts for every feature and radius.
Across the four tested radii, minimum Pearson r was above 0.99988 for the
normal components and 0.99998 for planarity. The largest planarity MAE was
about 0.0000093. Neighbor counts stayed on the reference path.

```sh
python scripts/validate_engines.py sample_data/SanFrancesco_scene11.las \
  docs/engine-comparison-scene11.csv docs/engine-timings-scene11.json
```
