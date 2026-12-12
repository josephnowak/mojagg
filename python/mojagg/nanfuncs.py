"""Public NaN-aware reductions."""

from __future__ import annotations

import numpy as np

from mojagg import _native
from mojagg._ops import _native_endian, _parse_ddof
from mojagg._reduce import (
    OpSpec,
    _append_unit_axis,
    _promote_nanmean_like,
    _promote_sum_like,
    _reduce,
    _resolve_axes,
)
from mojagg.config import get_config

_ALLNAN = OpSpec("allnan")
_ANYNAN = OpSpec("anynan")
_NANSUM = OpSpec("nansum", _promote_sum_like)
_NANMEAN = OpSpec("nanmean", _promote_nanmean_like)
_NANPROD = OpSpec("nanprod", _promote_sum_like)
_NANMIN = OpSpec(
    "nanmin",
    keep_dtype=True,
    empty_error="zero-size array to reduction operation fmin which has no identity",
)
_NANMAX = OpSpec(
    "nanmax",
    keep_dtype=True,
    empty_error="zero-size array to reduction operation fmax which has no identity",
)
_NANARGMIN = OpSpec(
    "nanargmin",
    invalid_output_error="All-NaN slice encountered",
    sort_axes=False,
)
_NANARGMAX = OpSpec(
    "nanargmax",
    invalid_output_error="All-NaN slice encountered",
    sort_axes=False,
)
_NANVAR = OpSpec("nanvar", _promote_nanmean_like)
_NANSTD = OpSpec("nanstd", _promote_nanmean_like)
_NANCOUNT = OpSpec("nancount")


def allnan(a, axis=None, **kwargs):
    """Return whether all elements along an axis are NaN (empty slices are true)."""
    return _reduce(_ALLNAN, a, axis)


def anynan(a, axis=None, **kwargs):
    """Return whether any element along an axis is NaN (empty slices are false)."""
    return _reduce(_ANYNAN, a, axis)


def nansum(a, axis=None, **kwargs):
    """Sum array elements along an axis, treating NaN as zero.

    Like numpy's sum, bool and signed integers return int64 and unsigned
    integers uint64.
    """
    return _reduce(_NANSUM, a, axis)


def nanmean(a, axis=None, **kwargs):
    """Mean of non-NaN elements along an axis.

    Empty and all-NaN slices return NaN. Float32 and float64 retain their result
    dtype, float16 returns float32, and bool and integers return float64.
    """
    return _reduce(_NANMEAN, a, axis)


def nanprod(a, axis=None, **kwargs):
    """Multiply array elements along an axis, treating NaN as one.

    This is a mojagg extension: numbagg has no standalone nanprod.
    """
    return _reduce(_NANPROD, a, axis)


def nanmin(a, axis=None, **kwargs):
    """Minimum of non-NaN elements along an axis, in the input dtype."""
    return _reduce(_NANMIN, a, axis)


def nanmax(a, axis=None, **kwargs):
    """Maximum of non-NaN elements along an axis, in the input dtype."""
    return _reduce(_NANMAX, a, axis)


def nanargmin(a, axis=None, **kwargs):
    """Index of the first minimum non-NaN element along an axis."""
    return _reduce(_NANARGMIN, a, axis)


def nanargmax(a, axis=None, **kwargs):
    """Index of the first maximum non-NaN element along an axis."""
    return _reduce(_NANARGMAX, a, axis)


def nanvar(a, axis=None, ddof=1, **kwargs):
    """Variance of non-NaN elements, with ddof=1 by default."""
    return _reduce(_NANVAR, a, axis, _parse_ddof(ddof, "nanvar"))


def nanstd(a, axis=None, ddof=1, **kwargs):
    """Standard deviation of non-NaN elements, with ddof=1 by default."""
    return _reduce(_NANSTD, a, axis, _parse_ddof(ddof, "nanstd"))


def nancount(a, axis=None, **kwargs):
    """Count non-NaN elements along an axis."""
    return _reduce(_NANCOUNT, a, axis)


count = nancount


def _selection_input(arr) -> np.ndarray:
    """Normalize supported numeric inputs for the f64 selection kernel."""
    a = _native_endian(np.asarray(arr))
    if a.dtype.kind not in "biuf":
        raise TypeError(f"nanquantile does not support dtype {a.dtype}; expected a numeric array")
    return a.astype(np.float64, copy=False)


def nanquantile(a, quantiles, axis=None, **kwargs):
    """Quantiles of non-NaN values using numbagg's linear interpolation."""
    # A 0-d array counts as a scalar, as in numpy.
    q_arr = np.asarray(quantiles, dtype=np.float64)
    squeeze = q_arr.ndim == 0
    q_arr = np.atleast_1d(q_arr)
    if q_arr.ndim != 1:
        raise ValueError("quantiles must be a scalar or one-dimensional")
    # Written so that a NaN quantile fails the check.
    if not np.all((q_arr >= 0) & (q_arr <= 1)):
        raise ValueError(f"quantiles must be in the range [0, 1], inclusive. Got {q_arr}.")

    arr_val = _selection_input(a)
    if arr_val.ndim == 0:
        arr_val = arr_val.reshape(1)

    axes = _resolve_axes(axis, arr_val)
    if not axes:
        arr_val, axes = _append_unit_axis(arr_val)
    out = _native.nanfuncs.nanquantile((arr_val, q_arr), (axes, (0,)), (), get_config())
    result = np.moveaxis(out, -1, 0)
    return result.squeeze(axis=0) if squeeze else result


def nanmedian(a, *, axis=None, **kwargs):
    """Median of non-NaN values using numbagg's quantile implementation."""
    return nanquantile(a, quantiles=0.5, axis=axis, **kwargs)
