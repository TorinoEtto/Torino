# Changelog

## 0.3.0 — Revision 3

- Detect LAS, LAZ, PLY and E57 from the file header and warn when the extension differs.
- Store floating-point descriptors as float32 by default, with float64 computation
  and an explicit float64 storage option. Parallel processing preserves point
  order and feature values. `validate --strict-storage` requires matching storage types.
- Display pooled one-vs-rest ROC AUC and the best feature and scale per class by
  default in reports with three or more classes. Pairwise contrasts remain accessible.
- Convert declared, headerless text columns to PLY using `convert-text`.

| Previous name | Current name |
| --- | --- |
| Torino Features | CompuTO Features |
| Distribution `torino-features`, module `torino_features` | Distribution `computo-features`, module `computo` |
| Launcher `torino-features`, desktop `torino-gui` | Launcher `computo`, desktop `computo-gui` |
| CLI `recipe`, `apply`, `check` | CLI `spec`, `build`, `validate` |
| CLI `--recipe`, `--standardize` | CLI `--specification`, `--z-score-standardisation` |
| API `create_recipe`, `load_recipe`, `save_recipe` | `create_dataset_specification`, `load_dataset_specification`, `save_dataset_specification` |
| API `apply_recipe`, `check_conformity` | `build_dataset`, `validate_dataset` |
| Cache, cached feature | Feature store, stored feature |
| Recipe JSON, `recipe_version`, embedded `recipe` | Dataset specification JSON, `specification_version`, embedded `dataset_specification` |
| `standardization` | `z_score_standardisation` |
| Parquet metadata namespace `torino.*` | `computo.*` |
| `torino.scipy_ckdtree` engine identifier | `computo.scipy_ckdtree`, with the same numerical conventions |
| Export sidecar `torino_export_version` | `computo_export_version` |

For this transition release, `computo` accepts the old subcommands and
options with deprecation messages. Deprecated function names remain callable
from `computo`. Revision 1–2 JSON specifications, Parquet scene and dataset
files, and original export sidecars remain readable. The Python import and
launcher names changed with the distribution.

The first public release is planned as 1.0.0 after the scientific and
archival checks described in the release guide.
