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
# numbagg ``sum_result``: bool and signed integers accumulate in int64,
# unsigned integers in uint64.
_GROUP_SUM_OPS = {"group_nansum", "group_nanprod", "group_nansum_of_squares"}
# Float-valued results: integers are reduced as float64 (``supports_ints=False``).
_GROUP_FLOAT_OPS = _GROUP_VARIANCE_OPS | {"group_nanmean"}
# Results in the values' dtype. Kernels cover 32- and 64-bit integers; narrower
# integers run on int32 and the result is cast back exactly.
_GROUP_SAME_DTYPE_OPS = {
    "group_nanmin",
    "group_nanmax",
    "group_nanfirst",
    "group_nanlast",
    "group_nanany",
    "group_nanall",
}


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


def _promote_group_values(values: np.ndarray, op_name: str) -> np.ndarray:
    if values.dtype == np.dtype(np.bool_):
        if op_name in _GROUP_VARIANCE_OPS:
            raise TypeError(
                f"{op_name} does not support boolean input. Convert to a numeric type first."
            )
        # numbagg converts supported boolean grouped inputs to int32 before
        # selecting the gufunc signature.
        values = values.astype(np.int32)
    if not np.issubdtype(values.dtype, np.integer):
        return values
    if op_name in _GROUP_FLOAT_OPS:
        return values.astype(np.float64)
    if op_name in _GROUP_SUM_OPS:
        target = np.uint64 if values.dtype.kind == "u" else np.int64
        return values if values.dtype == target else values.astype(target)
    if values.dtype.itemsize < 4:
        return values.astype(np.int32)
    return values


def _prepare_group_call(values, labels, axis, num_labels, op_name):
    values_arr = np.asarray(values)
    labels_arr = np.asarray(labels)
    if not values_arr.dtype.isnative or not labels_arr.dtype.isnative:
        raise TypeError("grouped operations require native-endian values and labels")
    if not np.issubdtype(labels_arr.dtype, np.integer):
        raise TypeError(f"group labels do not support dtype {labels_arr.dtype}; supported: integer")
    if labels_arr.dtype not in (np.dtype(np.int32), np.dtype(np.int64)):
        labels_arr = labels_arr.astype(np.int64)
    # bool presents as int32, as numbagg converts it before choosing a loop.
    result_dtype = np.dtype(np.int32) if values_arr.dtype == np.bool_ else values_arr.dtype
    values_arr = _promote_group_values(values_arr, op_name)
    _require_dtype(_native.groupby, op_name, values_arr.dtype)
    if values_arr.ndim == 0:
        values_arr = values_arr.reshape(1)
    if labels_arr.ndim == 0:
        labels_arr = labels_arr.reshape(1)
    axes = _normalize_group_axes(values_arr, labels_arr, axis)
    if not axes:
        # ``axis=()`` groups nothing: like numbagg, reduce over a fresh trailing
        # length-1 axis with a matching one-element label array.
        values_arr = values_arr.reshape(values_arr.shape + (1,))
        labels_arr = labels_arr.reshape((1,))
        axes = (values_arr.ndim - 1,)
    nlabels = _resolve_num_labels(labels_arr, num_labels)
    return values_arr, labels_arr, axes, nlabels, result_dtype


def _resolve_num_labels(labels: np.ndarray, num_labels) -> int:
    # Empty labels observe no group, so they stand in for a largest label of -1.
    max_label = int(np.max(labels)) if labels.size else -1
    required = max(max_label + 1, 0)
    if num_labels is not None:
        try:
            result = index(num_labels)
        except TypeError:
            raise TypeError("num_labels must be an integer") from None
        if result < 0:
            raise ValueError("num_labels must be non-negative")
        if max_label >= result:
            raise ValueError(
                f"num_labels ({result}) must be greater than the largest label ({max_label})"
            )
        return result
    return required


def _group_reduce(op_name, values, labels, axis=None, num_labels=None, *, ddof=1):
    values_arr, labels_arr, axes, nlabels, result_dtype = _prepare_group_call(
        values, labels, axis, num_labels, op_name
    )
    label_axes = tuple(range(labels_arr.ndim))
    result = getattr(_native.groupby, op_name)(
        (values_arr, labels_arr),
        (axes, label_axes),
        (nlabels, ddof),
        get_config(),
    )
    if op_name in _GROUP_SAME_DTYPE_OPS and result.dtype != result_dtype:
        with np.errstate(invalid="ignore", over="ignore"):
            return result.astype(result_dtype)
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

# numbagg reduces integer means as float64 (``supports_ints=False``) but still
# accepts bool, which it converts to int32 first.
group_nanmean.supports_ints = False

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
