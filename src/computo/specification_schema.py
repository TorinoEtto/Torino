"""Canonical names for dataset specifications and feature provenance."""

from .feature_groups import column_group, with_group

SPECIFICATION_VERSION = 3
ENGINE = "computo.scipy_ckdtree"
LEGACY_ENGINE = "torino.scipy_ckdtree"


def canonical_feature(definition):
    """Translate the legacy engine identifier through derived dependencies."""
    definition = with_group(definition)
    if definition.get("engine") == LEGACY_ENGINE:
        definition["engine"] = ENGINE
    if "dependencies" in definition:
        definition["dependencies"] = {
            name: canonical_feature(spec) for name, spec in definition["dependencies"].items()
        }
    return definition


def upgrade_specification(specification):
    """Translate the two legacy specification versions without changing model columns."""
    if not isinstance(specification, dict) or specification.get("recipe_version") not in (1, 2):
        return specification
    features = {
        name: canonical_feature(spec) for name, spec in specification["features"].items()
    }
    columns = []
    for entry in specification["columns"]:
        column = dict(entry)
        name = column["name"]
        if "standardization" in column:
            column["z_score_standardisation"] = column.pop("standardization")
        column.setdefault("group", features[name]["group"] if name in features else column_group(name))
        columns.append(column)
    return {
        **{key: value for key, value in specification.items() if key != "recipe_version"},
        "specification_version": SPECIFICATION_VERSION, "features": features, "columns": columns,
    }
