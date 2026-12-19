# Dataset specifications and conformity

A dataset specification freezes the order and types of model columns, exact feature and scale
definitions, engine versions, class mapping and optional z-score standardisation.
`point_id` identifies observations and `label` is the canonical class name.
The ordered `columns` array lists the model inputs. Coordinates are optional and
are excluded by default. Add `--coordinates` to include x, y and z or use
`--attribute red --attribute green --attribute blue --attribute intensity`
to include attributes with those source names. Attribute names and types must
match across splits.

New JSON specifications use version 3 and record the feature group on each
model column. Computed descriptors are geometric or radiometric. Raw XYZ and
color or intensity attributes have the corresponding group, while other
source attributes can be unclassified. Version 1 and 2 specifications retain
their original meaning, column names and order. The current reader also
accepts existing Parquet files and cloud-export sidecars. No migration of
existing files is required to open them. Building a new dataset from an older specification adds updated metadata and
portable overlap fingerprints.

Conformity warns when radiometric columns are part of the model inputs. Color
and intensity can vary with the lighting, instrument and surface conditions.
The warning applies to direct source attributes and derived features.

## Training specification for MiniLille and unlabeled MiniDijon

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
computo import MiniLille1_crop.ply lille-scene.parquet
computo compute lille-scene.parquet lille-feature-store.parquet \
  --knn 12 --feature planarity --feature surface_variation
computo spec lille-feature-store.parquet dataset_spec.json \
  --column planarity__knn_12 --column surface_variation__knn_12 \
  --labels labels.json --z-score-standardisation
computo build lille-feature-store.parquet train.parquet --specification dataset_spec.json
computo build MiniDijon9_crop.ply test.parquet \
  --specification dataset_spec.json --unlabeled
computo validate train.parquet --specification dataset_spec.json --against test.parquet
```

Z-score standardisation uses `(x − μ) / σ`. Estimate the mean μ and
population standard deviation σ on finite training values. A constant feature
uses a scale of one. The fitted dimensionless transformation is reused on every
subsequent scene.
A stored feature with a matching definition is reused. Building from a raw
point cloud computes the selected feature/scale pairs in one pass over the
spatial index. For a batch of files, build from the same specification for each source scene
and keep the resulting Parquet files as separate partitions of a split.

Rows mapped to null remain present and are ignored by label-aware consumers.
A raw value such as `1` is distinct from the strings `"1"` and `"01"`.
Unknown raw labels cause dataset construction to fail with the values listed in the error.
An expected class absent from the source generates a conformity warning.
Provide a `scenes` object keyed by stable scene ID or by source filename to
override the default field and mapping. For the Gravina examples, the default
mapping can use `classification` with 0 = crack and 1 = intact, and the override
for `SanFrancesco_scene09_label1isCrack.ply` can use `label` with 1 = crack and
0 = intact. The optional `--unlabeled` flag preserves the nullable string label
column and marks class validation as skipped for that scene.

## Compatibility with revisions 1 and 2

Existing Parquet files and JSON specifications remain readable. Building from
a specification made with jakteristics recomputes those features and their
dependents with CompuTO Features. Build and conformity reports record that
engine change. A build retains the original z-score parameters, column names
and column order. This includes legacy scaled names for raw radiometric
columns. Create a new specification to use names such as `red_raw`.

During the transition release, legacy subcommands and options emit a deprecation
notice. The changelog lists their new spellings. Saving a legacy specification
or scene writes current metadata keys.

## Conformity and overlap

`validate` uses the embedded specification unless an explicit `--specification` is supplied.
It emits JSON and exits with status 1 when it reports errors. The report
separately lists warnings and skipped checks. It shows missing fractions, warns
when a radius is below the median nearest-neighbor spacing or when the two
spacing medians differ by more than a factor of two, and compares feature
distributions with a two-sample KS distance. The default warning thresholds are
5% missing values and a KS distance of 0.2. Spacing and KS diagnostics use up to
8,192 rows per scene with a fixed seed of zero. A KS warning flags differences
for inspection without applying a significance threshold.

When both datasets share the exact same source file, overlap is checked by
point ID. For different files, `build` embeds a 128-bit fingerprint per point
in the Parquet metadata. It describes XYZ rounded to a 0.1 mm grid. Validation
uses these fingerprints by default, including after the files are moved.
Model columns and the visible Parquet schema are unaffected. Fingerprints cost
16 bytes per point. Rows within the same quantization cell are treated as
matches. Undeclared coordinate units are interpreted as metres for this
screening step. A match is a leakage error in a confirmed shared frame and a
strong warning otherwise. An unverified common frame is reported once, when
exact matches are found or the frame prevents a requested tolerance check.
Use `--strict` to promote overlap warnings to errors and return exit status 1.
Other warnings still use their usual severity. By default, float32 and float64
are interchangeable for the same descriptor definition in validation. Use
`--strict-storage` to validate the declared widths as well.

Use `computo import INPUT SCENE.parquet --coordinate-unit m
--coordinate-frame gravina-local` for two inputs with a known common local
frame. Equivalent projected or geocentric CRS definitions can establish a
shared frame as well. The explicit frame identifier is retained when a
dataset is built. Use the same identifier only for sources known to
share a frame.

To attach fingerprints to earlier datasets, build them again from their
specifications or supply matching source scenes during validation.
Tolerance-based checking requires actual coordinates in a verified common
frame. For datasets that exclude XYZ, pass the matching Parquet scene or
original cloud for each side:

```sh
computo validate train.parquet --against test.parquet \
  --left-geometry train-scene.parquet --right-geometry test-scene.parquet \
  --shared-frame --overlap-tolerance 0.001
```

The tolerance is in the shared coordinate unit. Near matches are warnings.
The report also warns if the model inputs include the raw coordinates.

## Interoperable export

```sh
computo export-cloud train.parquet train.laz --geometry lille-scene.parquet
computo export-cloud train.parquet train.ply --geometry lille-scene.parquet
```

Exports use the built dataset columns. LAS, LAZ and PLY store scalar features
and encode canonical text labels as integer codes. The accompanying
`<filename>.json` records column aliases, class codes, null encodings and a SHA-256
fingerprint. The importer verifies the fingerprint in the export sidecar and exposes the manifest as source provenance. Parquet is the dataset
format for exact types, nullable text labels and direct conformity validations.

E57 exports coordinates in metres and representable standard RGB and intensity
into one scan in scene coordinates. The sidecar lists columns omitted by E57
and carries the original metadata. Keep the Parquet dataset for geometric
features and canonical labels. If the source coordinates are in metres and
the input has no declared unit, set it at import with
`computo import INPUT SCENE.parquet --coordinate-unit m`.

## Validation on the supplied data

The two-feature specification above produced conformant datasets for MiniLille
(756,139 points) and unlabeled MiniDijon (950,869 points) with equal column
layouts. The report identified the expected absence of pedestrians in MiniLille
and a surface-variation distribution warning (KS distance 0.377). The
original comparison did not assert a shared coordinate frame.
A separate synthetic overlap check detected both exact matches and points
within a tolerance.

The Gravina class-mapping override produced 2,442 crack points in scene 05
and 8,102 in scene 09, matching the package documentation despite the reversed
label convention.


On the Gravina Scene 05 and 11 Parquet datasets (14,582 and 39,328 points),
the 0.1 mm check found zero coincident coordinates and produced no common-frame
warning. Comparing a separately saved every-other-point subset of Scene 05,
with both LAS files moved out of their original paths, identified 7,291
coincident points. The report warned once about the unverified frame and
returned exit status 1 with `--strict`. A Revision 1 specification recomputed two
planarity columns with CompuTO Features on each scene, and the analysis showed each
of the seven raw radiometric features once at radii of 0.03 m and 0.04 m
used for the neighborhood features.

## Verify input format and analysis locally

When the TUM-FACADE file retains its distributed `.las` name, import it
directly. The command should warn that the extension differs from E57 and
write a Parquet scene whose metadata has `"format": "e57"`.

```sh
computo import DEBY_LOD2_4906972.las tum-source.parquet
computo inspect tum-source.parquet
```

For ArCH chapel 10, use the conversion example in the README and compute
the descriptors at 0.05, 0.10 and 0.20 m. Analyze the feature store with the
source `class` field. The first AUC panel in `arch-report/report.html` should
show the one-vs-rest overview.

```sh
python scripts/benchmark_scene.py chapel10.ply arch-features.parquet --radius 0.05 --radius 0.10 --radius 0.20
computo analyze arch-features.parquet --label-field class --output arch-report
```
