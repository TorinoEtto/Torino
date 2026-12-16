# Dataset recipes and conformity

A recipe freezes the order and types of model columns, exact feature and scale
definitions, engine versions, class mapping and optional standardization.
`point_id` identifies observations and `label` is the canonical class name.
The ordered `columns` array lists the model inputs. Coordinates are optional and
are excluded by default. Add `--coordinates` to include x, y and z or use
`--attribute red --attribute green --attribute blue --attribute intensity`
to include attributes with those source names. Attribute names and types must
match across splits.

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
point ID even if coordinates were excluded. For different source files,
coordinate comparison requires compatible CRS information or an explicit
assertion that units and coordinate frame match. If the recipes exclude
coordinates, supply the matching Parquet scene or original cloud for each
side. The source fingerprint and point IDs link the coordinates to the dataset.

```sh
torino-features check train.parquet --against test.parquet \
  --left-geometry train-scene.parquet --right-geometry test-scene.parquet \
  --shared-frame --overlap-tolerance 0.001
```

Use `--shared-frame` only when the two sources are known to share a coordinate
system and units. The tolerance is in their coordinate units. Exact matches are
errors and near matches within the specified tolerance are warnings. The report
includes the count and up to five examples of each. With unavailable geometry or
an unverified common frame, the coordinate check is explicitly marked as skipped.
The report also warns if raw coordinates were included as model inputs.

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
and a surface-variation distribution warning (KS distance 0.377). Coordinate
overlap was skipped for this pair because a shared frame was not asserted.
A separate synthetic overlap check detected both exact matches and points
within a tolerance.

Applying the Gravina scene override produced 2,442 crack points in scene 05
and 8,102 in scene 09, matching the package documentation despite the reversed
label convention.
