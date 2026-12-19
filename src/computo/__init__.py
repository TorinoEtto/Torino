"""Public API for CompuTO Features."""

from functools import wraps
import warnings

from .cloud_export import export_cloud
from .compute import Neighborhood, compute_features
from .conformity import validate_dataset
from .derived import derive_feature
from .io import import_cloud
from .specification import build_dataset, create_dataset_specification, load_dataset_specification, save_dataset_specification
from .store import export_features
from .report import write_report
from .statistics import analyze
from .text_conversion import convert_text
from .io import FormatMismatchWarning

__all__ = [
    "FormatMismatchWarning", "Neighborhood", "convert_text", "analyze", "build_dataset", "validate_dataset", "compute_features",
    "create_dataset_specification", "derive_feature", "export_cloud", "export_features", "import_cloud",
    "load_dataset_specification", "save_dataset_specification", "write_report",
]


def _deprecated(old_name, function, **renamed_keywords):
    @wraps(function)
    def call(*args, **kwargs):
        warnings.warn(f"{old_name} is deprecated. Use {function.__name__}.", DeprecationWarning, stacklevel=2)
        for old, new in renamed_keywords.items():
            if old in kwargs:
                if new in kwargs:
                    raise TypeError(f"Specify {new!r} once.")
                kwargs[new] = kwargs.pop(old)
        return function(*args, **kwargs)
    return call


create_recipe = _deprecated("create_recipe", create_dataset_specification, standardize="z_score_standardisation")
apply_recipe = _deprecated("apply_recipe", build_dataset, recipe="specification")
load_recipe = _deprecated("load_recipe", load_dataset_specification)
save_recipe = _deprecated("save_recipe", save_dataset_specification, recipe="specification")
check_conformity = _deprecated("check_conformity", validate_dataset, recipe="specification")
