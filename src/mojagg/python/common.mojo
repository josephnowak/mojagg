"""Read dispatch configuration at the Python boundary."""

from std.python import PythonObject
from mojagg.core.dispatch import DispatchPolicy


def dispatch_policy_from_py(cfg: PythonObject) raises -> DispatchPolicy:
    return DispatchPolicy(
        Int(py=cfg.threads),
        Int(py=cfg.parallel_threshold),
        Int(py=cfg.parallel_min_groups),
        Bool(py=cfg.deterministic_serial),
    )
