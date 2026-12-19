"""Feature group metadata and compatibility with earlier column definitions."""

from .local_features import LOCAL_FEATURES

GROUPS = ("geometric", "radiometric")
RADIOMETRIC_ATTRIBUTES = frozenset({
    "red", "green", "blue", "r", "g", "b", "rgb", "hsv", "hue", "saturation",
    "value", "intensity", "colorred", "colorgreen", "colorblue",
})


def feature_group(name):
    spec = LOCAL_FEATURES.get(name)
    return "radiometric" if spec is not None and spec.family == "attribute" else "geometric"


def column_group(name):
    if name in ("x", "y", "z"):
        return "geometric"
    if name.removeprefix("attr__").casefold() in RADIOMETRIC_ATTRIBUTES:
        return "radiometric"
    return None


def with_group(definition):
    """Infer an unstored group in legacy definitions, including derived inputs."""
    result = dict(definition)
    if "dependencies" in result:
        result["dependencies"] = {
            name: with_group(spec) for name, spec in result["dependencies"].items()
        }
        first = result["parameters"]["source_columns"][0]
        inferred = result["dependencies"][first]["group"]
    else:
        inferred = feature_group(result["feature"])
    result.setdefault("group", inferred)
    return result


def same_definition(left, right):
    return left is not None and right is not None and with_group(left) == with_group(right)
