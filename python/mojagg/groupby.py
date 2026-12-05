"""Grouped NaN-aware reductions.

The facade owns public validation, axis normalization, and label sizing.
The driver broadcasts the labels and allocates and initializes the outputs.
"""

from __future__ import annotations

from operator import index

import numpy as np

from mojagg import _native
from mojagg._ops import _parse_ddof, _require_dtype
from mojagg._reduce import _resolve_axes
from mojagg.config import get_config

_GROUP_VARIANCE_OPS = {"group_nanvar", "group_nanstd"}


def _normalize_group_axes(values: np.ndarray, labels: np.ndarray, axis) -> tuple[int, ...]:
    if axis is None:
        if values.shape != labels.shape:
            raise ValueError(
                "axis required if values and labels have different "
                f"shapes: {values.shape} vs {labels.shape}"
            )
        return tuple(range(values.ndim))

    axes = _resolve_axes(axis, values, sort_axes=False)
    expected = tuple(values.shape[d] for d in axes)
    if labels.shape != expected:
        raise ValueError(
            f"values must have same shape along axis as labels: {expected} vs {labels.shape}"
        )
    return axes


def _prepare_group_call(values, labels, axis, num_labels, op_name):
    values_arr = np.asarray(values)
    original_dtype = values_arr.dtype
    labels_arr = np.asarray(labels)
    if not values_arr.dtype.isnative or not labels_arr.dtype.isnative:
        raise TypeError("grouped operations require native-endian values and labels")
    if not np.issubdtype(labels_arr.dtype, np.integer):
        raise TypeError(f"group labels do not support dtype {labels_arr.dtype}; supported: integer")
    if labels_arr.dtype not in (np.dtype(np.int32), np.dtype(np.int64)):
        labels_arr = labels_arr.astype(np.int64)
    if values_arr.dtype == np.dtype(np.bool_):
        if op_name in _GROUP_VARIANCE_OPS:
            raise TypeError(
                f"{op_name} does not support boolean input. Convert to a numeric type first."
            )
        # numbagg converts supported boolean grouped inputs to int32 before
        # selecting the gufunc signature. Keep that conversion at the public
        # boundary so native kernels only handle their registered dtypes.
        values_arr = values_arr.astype(np.int32)
    if np.issubdtype(values_arr.dtype, np.integer):
        wide_unsigned = values_arr.dtype.kind == "u" and values_arr.dtype.itemsize >= 4
        if op_name in _GROUP_VARIANCE_OPS or (op_name == "group_nanmean" and not wide_unsigned):
            values_arr = values_arr.astype(np.float64)
        elif values_arr.dtype.itemsize < 4:
            values_arr = values_arr.astype(np.int32)
    _require_dtype(_native.groupby, op_name, values_arr.dtype)
    if values_arr.ndim == 0:
        values_arr = values_arr.reshape(1)
    if labels_arr.ndim == 0:
        labels_arr = labels_arr.reshape(1)
    axes = _normalize_group_axes(values_arr, labels_arr, axis)
    nlabels = _resolve_num_labels(labels_arr, num_labels)
    return values_arr, labels_arr, axes, nlabels, original_dtype


def _resolve_num_labels(labels: np.ndarray, num_labels) -> int:
    required = 0
    if labels.size:
        max_label = int(np.max(labels, initial=-1))
        if max_label >= 0:
            required = max_label + 1
    if num_labels is not None:
        try:
            result = index(num_labels)
        except TypeError:
            raise TypeError("num_labels must be an integer") from None
        if result < 0:
            raise ValueError("num_labels must be non-negative")
        if result < required:
            raise ValueError("num_labels must be greater than the maximum label")
        return result
    return required


def _group_reduce(op_name, values, labels, axis=None, num_labels=None, *, ddof=1):
    values_arr, labels_arr, axes, nlabels, original_dtype = _prepare_group_call(
        values, labels, axis, num_labels, op_name
    )
    label_axes = tuple(range(labels_arr.ndim))
    result = getattr(_native.groupby, op_name)(
        (values_arr, labels_arr),
        (axes, label_axes),
        (nlabels, ddof),
        get_config(),
    )
    if (
        op_name == "group_nanmean"
        and np.issubdtype(original_dtype, np.integer)
        and np.issubdtype(result.dtype, np.floating)
    ):
        integer_min = np.iinfo(original_dtype).min
        with np.errstate(invalid="ignore", over="ignore"):
            return np.where(np.isnan(result), integer_min, result).astype(original_dtype)
    return result


def group_nansum(values, labels, *, axis=None, num_labels=None):
    """Sum non-NaN values into dense, factorized groups."""
    return _group_reduce("group_nansum", values, labels, axis=axis, num_labels=num_labels)


def group_nanprod(values, labels, *, axis=None, num_labels=None):
    """Multiply non-NaN values into dense groups."""
    return _group_reduce("group_nanprod", values, labels, axis=axis, num_labels=num_labels)


def group_nancount(values, labels, *, axis=None, num_labels=None):
    """Count non-NaN values in each group."""
    return _group_reduce("group_nancount", values, labels, axis=axis, num_labels=num_labels)


def group_nanmean(values, labels, *, axis=None, num_labels=None):
    """Compute the mean of non-NaN values in each dense group."""
    return _group_reduce("group_nanmean", values, labels, axis=axis, num_labels=num_labels)


def group_nanmin(values, labels, *, axis=None, num_labels=None):
    """Compute the minimum of non-NaN values in each dense group."""
    return _group_reduce("group_nanmin", values, labels, axis=axis, num_labels=num_labels)


def group_nanmax(values, labels, *, axis=None, num_labels=None):
    """Compute the maximum of non-NaN values in each dense group."""
    return _group_reduce("group_nanmax", values, labels, axis=axis, num_labels=num_labels)


def group_nanargmin(values, labels, *, axis=None, num_labels=None):
    """Return the local flattened index of each group's minimum."""
    return _group_reduce("group_nanargmin", values, labels, axis=axis, num_labels=num_labels)


def group_nanargmax(values, labels, *, axis=None, num_labels=None):
    """Return the local flattened index of each group's maximum."""
    return _group_reduce("group_nanargmax", values, labels, axis=axis, num_labels=num_labels)


def group_nanfirst(values, labels, *, axis=None, num_labels=None):
    """Return the first non-NaN value in each dense group."""
    return _group_reduce("group_nanfirst", values, labels, axis=axis, num_labels=num_labels)


def group_nanlast(values, labels, *, axis=None, num_labels=None):
    """Return the last non-NaN value in each dense group."""
    return _group_reduce("group_nanlast", values, labels, axis=axis, num_labels=num_labels)


def group_nanany(values, labels, *, axis=None, num_labels=None):
    """Return whether any non-NaN value in each group is truthy."""
    return _group_reduce("group_nanany", values, labels, axis=axis, num_labels=num_labels)


def group_nanall(values, labels, *, axis=None, num_labels=None):
    """Return whether all non-NaN values in each group are truthy."""
    return _group_reduce("group_nanall", values, labels, axis=axis, num_labels=num_labels)


def group_nanvar(values, labels, *, ddof=1, axis=None, num_labels=None):
    """Compute grouped sample variance with the requested degrees of freedom."""
    return _group_reduce(
        "group_nanvar", values, labels, axis, num_labels, ddof=_parse_ddof(ddof, "group_nanvar")
    )


def group_nanstd(values, labels, *, ddof=1, axis=None, num_labels=None):
    """Compute grouped sample standard deviation with the requested ddof."""
    return _group_reduce(
        "group_nanstd", values, labels, axis, num_labels, ddof=_parse_ddof(ddof, "group_nanstd")
    )


def group_nansum_of_squares(values, labels, *, axis=None, num_labels=None):
    """Sum squares of non-NaN values into dense groups."""
    return _group_reduce(
        "group_nansum_of_squares",
        values,
        labels,
        axis=axis,
        num_labels=num_labels,
    )


# Match the metadata exposed by numbagg's ``groupndreduce`` wrappers.  The
# upstream grouped test suite uses these attributes during collection and for
# dtype capability checks.
for _group_function in (
    group_nanall,
    group_nanany,
    group_nanargmax,
    group_nanargmin,
    group_nancount,
    group_nanfirst,
    group_nanlast,
    group_nanmax,
    group_nanmean,
    group_nanmin,
    group_nanprod,
    group_nansum,
    group_nansum_of_squares,
):
    _group_function.supports_bool = True
    _group_function.supports_ints = True
    _group_function.supports_ddof = False

for _group_function in (group_nanvar, group_nanstd):
    _group_function.supports_bool = False
    _group_function.supports_ints = False
    _group_function.supports_ddof = True


__all__ = [
    "group_nansum",
    "group_nanmean",
    "group_nanprod",
    "group_nancount",
    "group_nanmin",
    "group_nanmax",
    "group_nanargmin",
    "group_nanargmax",
    "group_nanfirst",
    "group_nanlast",
    "group_nanany",
    "group_nanall",
    "group_nanvar",
    "group_nanstd",
    "group_nansum_of_squares",
]
