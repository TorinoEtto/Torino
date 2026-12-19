# Dataset recipes and conformity

A recipe freezes the order and types of model columns, exact feature and scale
definitions, engine versions, class mapping and optional standardization.
`point_id` identifies observations and `label` is the canonical class name.
The ordered `columns` array lists the model inputs. Coordinates are optional and
are excluded by default. Add `--coordinates` to include x, y and z or use
`--attribute red --attribute green --attribute blue --attribute intensity`
to include attributes with those source names. Attribute names and types must
match across splits.

New JSON specifications use version 2 and record the feature group on each
model column. Computed descriptors are geometric or radiometric. Raw XYZ and
color or intensity attributes have the corresponding group, while other
source attributes can be unclassified. Older version 1 specifications retain
their original meaning, column names and order. The current reader also
accepts existing Parquet files and cloud-export sidecars. No migration of
existing files is required to open them. Reapplying an older specification
can add overlap fingerprints to its new output.

Conformity warns when radiometric columns are part of the model inputs. Color
and intensity can vary with the lighting, instrument and surface conditions.
The warning applies to direct source attributes and derived features.

## Train on MiniLille and apply to unlabeled MiniDijon

Create `labels.json`:

```json
{
  "field": "class",
  "mapping": [
    {"value": 0, "class": null},
    {"value": 1, "class": "ground"},
    {"value": 2, "class": "building"},
    {"value": 3, "class": "pole"},
    {"value": 4, "class": "pedestrian"},
    {"value": 5, "class": "car"},
    {"value": 6, "class": "vegetation"}
  ]
}
```

```sh
torino-features import MiniLille1_crop.ply lille-scene.parquet
torino-features compute lille-scene.parquet lille-cache.parquet \
  --knn 12 --feature planarity --feature surface_variation
torino-features recipe lille-cache.parquet training-recipe.json \
  --column planarity__knn_12 --column surface_variation__knn_12 \
  --labels labels.json --standardize
torino-features apply lille-cache.parquet train.parquet --recipe training-recipe.json
torino-features apply MiniDijon9_crop.ply test.parquet \
  --recipe training-recipe.json --unlabeled
torino-features check train.parquet --recipe training-recipe.json --against test.parquet
```

Standardization uses the mean and population standard deviation of each selected
feature on the training scene, ignoring non-finite values. A constant feature
uses a scale of one. The fitted parameters are reused on each subsequent scene.
A cached feature with a matching definition is reused. Applying to a raw
point cloud computes the selected feature/scale pairs in one pass over the
spatial index. For a batch of files, apply the same recipe to each source scene
and keep the resulting Parquet files as separate partitions of a split.

Rows mapped to null remain present and are ignored by label-aware consumers.
A raw value such as `1` is distinct from the strings `"1"` and `"01"`.
Unknown raw labels cause application to fail with the values listed in the error.
An expected class absent from the source generates a conformity warning.
Provide a `scenes` object keyed by stable scene ID or by source filename to
override the default field and mapping. For the Gravina examples, the default
mapping can use `classification` with 0 = crack and 1 = intact, and the override
for `SanFrancesco_scene09_label1isCrack.ply` can use `label` with 1 = crack and
0 = intact. The optional `--unlabeled` flag preserves the nullable string label
column and marks class checks as skipped for that scene.

## Compatibility with Revision 1

Existing Parquet files and JSON recipes remain readable. Applying a recipe
made with jakteristics recomputes affected features and their dependents with
Torino. Application and conformity reports record the engine change.
Reapply the recipe to every split for consistent calculations. Existing
standardization parameters and column names are preserved. Recipes that
include legacy scale-suffixed raw radiometric columns also preserve those
names. Create a new recipe to use the unscaled names such as `red_raw`.

## Conformity and overlap

`check` uses the embedded recipe unless an explicit `--recipe` is supplied.
It emits JSON and exits with status 1 when it reports errors. The report
separately lists warnings and skipped checks. It shows missing fractions, warns
when a radius is below the median nearest-neighbor spacing or when the two
spacing medians differ by more than a factor of two, and compares feature
distributions with a two-sample KS distance. The default warning thresholds are
5% missing values and a KS distance of 0.2. Spacing and KS diagnostics use up to
8,192 rows per scene with a fixed seed of zero. A KS warning flags differences
for inspection without applying a significance threshold.

When both datasets share the exact same source file, overlap is checked by
point ID. For different files, `apply` embeds a 128-bit fingerprint per point
in the Parquet metadata. It describes XYZ rounded to a 0.1 mm grid. The check
uses these fingerprints by default, including after the files are moved.
Model columns and the visible Parquet schema are unaffected. Fingerprints cost
16 bytes per point. Rows within the same quantization cell are treated as
matches. Undeclared coordinate units are interpreted as metres for this
screening step. A match is a leakage error in a confirmed shared frame and a
strong warning otherwise. An unverified common frame is reported once, when
exact matches are found or the frame prevents a requested tolerance check.
Use `--strict` to promote overlap warnings to errors and return exit status 1.
Other warnings still use their usual severity.

Use `torino-features import INPUT SCENE.parquet --coordinate-unit m
--coordinate-frame gravina-local` for two inputs with a known common local
frame. Equivalent projected or geocentric CRS definitions can establish a
shared frame as well. The explicit frame identifier is retained when a
specification is applied. Use the same identifier only for sources known to
share a frame.

Earlier datasets remain readable. Apply their existing specification again
to attach fingerprints, or supply matching source scenes at check time.
Tolerance-based checking requires actual coordinates in a verified common
frame. For datasets that exclude XYZ, pass the matching Parquet scene or
original cloud for each side:

```sh
torino-features check train.parquet --against test.parquet \
  --left-geometry train-scene.parquet --right-geometry test-scene.parquet \
  --shared-frame --overlap-tolerance 0.001
```

The tolerance is in the shared coordinate unit. Near matches are warnings.
The report also warns if the model inputs include the raw coordinates.

## Interoperable export

```sh
torino-features export-cloud train.parquet train.laz --geometry lille-scene.parquet
torino-features export-cloud train.parquet train.ply --geometry lille-scene.parquet
```

Exports use the cached dataset columns. LAS, LAZ and PLY store scalar features
and encode canonical text labels as integer codes. The accompanying
`<filename>.json` records column aliases, class codes, null encodings and a SHA-256
fingerprint. The importer verifies the fingerprint when it finds a Torino
sidecar and exposes the manifest as source provenance. Parquet is the dataset
format for exact types, nullable text labels and direct conformity checks.

E57 exports coordinates in metres and representable standard RGB and intensity
into one scan in scene coordinates. The sidecar lists columns omitted by E57
and carries the original metadata. Keep the Parquet dataset for geometric
features and canonical labels. If the source coordinates are in metres and
the input has no declared unit, set it at import with
`torino-features import INPUT SCENE.parquet --coordinate-unit m`.

## Validation on the supplied data

The two-feature recipe above produced conformant datasets for MiniLille
(756,139 points) and unlabeled MiniDijon (950,869 points) with equal column
layouts. The report identified the expected absence of pedestrians in MiniLille
and a surface-variation distribution warning (KS distance 0.377). The
original comparison did not assert a shared coordinate frame.
A separate synthetic overlap check detected both exact matches and points
within a tolerance.

Applying the Gravina scene override produced 2,442 crack points in scene 05
and 8,102 in scene 09, matching the package documentation despite the reversed
label convention.


On the Gravina Scene 05 and 11 Parquet datasets (14,582 and 39,328 points),
the 0.1 mm check found zero coincident coordinates and produced no common-frame
warning. Comparing a separately saved every-other-point subset of Scene 05,
with both LAS files moved out of their original paths, identified 7,291
coincident points. The report warned once about the unverified frame and
returned exit status 1 with `--strict`. A Revision 1 recipe recomputed two
planarity columns with Torino on each scene, and the analysis showed each
of the seven raw radiometric features once at radii of 0.03 m and 0.04 m
used for the neighborhood features.
