"""Public dtype, axis, and result rules for native reductions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from mojagg import _native
from mojagg._ops import _axis_tuple, _native_endian, _require_dtype
from mojagg.config import get_config


def _promote_sum_like(a: np.ndarray) -> np.ndarray:
    """numbagg ``sum_result`` promotion (nansum, and mojagg's nanprod).

    Like numpy's sum, bool and signed integers reduce in int64 and unsigned
    integers in uint64, so sums of small integers do not wrap. float16 runs in
    float32; float32/float64 stay.
    """
    kind = a.dtype.kind
    if kind in "bi" and a.dtype != np.int64:
        return a.astype(np.int64)
    if kind == "u" and a.dtype != np.uint64:
        return a.astype(np.uint64)
    if a.dtype == np.float16:
        return a.astype(np.float32)
    return a


def _promote_extrema_like(a: np.ndarray) -> np.ndarray:
    """Promotion for reductions whose result keeps or ignores the input dtype
    (nanmin/max, nanargmin/max, nancount, allnan, anynan).

    Native kernels cover 32- and 64-bit integers; narrower integers and bool
    run on int32 and the facade casts value results back (exactly) to the
    input dtype. ``uint32`` runs on int64; float16 runs on float32.
    """
    dtype = a.dtype
    if dtype.kind in "biu" and dtype.itemsize < 4:
        return a.astype(np.int32)
    if dtype == np.uint32:
        return a.astype(np.int64)
    if dtype == np.float16:
        return a.astype(np.float32)
    return a


def _promote_nanmean_like(a: np.ndarray) -> np.ndarray:
    """numbagg ``float_result`` promotion for float-valued reductions
    (nanmean/var/std): bool and every integer dtype -> float64; float16 ->
    float32; float32/float64 stay. Unsupported dtypes reach the dtype error.
    """
    if a.dtype.kind in "biu":
        return a.astype(np.float64)
    if a.dtype == np.float16:
        return a.astype(np.float32)
    return a


@dataclass(frozen=True, slots=True)
class OpSpec:
    name: str
    promote: Callable[[np.ndarray], np.ndarray] = _promote_extrema_like
    # Cast integer value results back to the input dtype (nanmin/nanmax).
    keep_dtype: bool = False
    sort_axes: bool = True
    empty_error: str | None = None
    invalid_output_error: str | None = None


def _resolve_axes(axis, a: np.ndarray, *, sort_axes: bool = True) -> tuple[int, ...]:
    """Normalize ``axis`` to a validated, stride-sorted tuple.

    numbagg semantics: None -> all axes; any int-like -> 1-tuple; any sequence
    of int-likes (tuple, list, range, 1-d array) validated for duplicates and
    bounds. An empty sequence returns ``()``: numbagg reduces nothing, which
    callers express by appending a length-1 axis (see ``_append_unit_axis``).
    Value reductions sort axes by stride DESCENDING so the contiguous
    (stride-1) axis lands innermost; arg reductions preserve tuple order
    because their flat index is part of the public result.
    The Mojo driver only ever receives this tuple form.
    """
    if a.ndim == 0:
        return ()  # caller reshapes to (1,) first
    if axis is None:
        axes = tuple(range(a.ndim))
    else:
        axes = np.lib.array_utils.normalize_axis_tuple(_axis_tuple(axis), a.ndim)
    if not sort_axes or len(axes) < 2:
        return axes
    strides = a.strides
    return tuple(sorted(axes, key=lambda ax: -strides[ax]))


def _append_unit_axis(a: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    """``axis=()`` reduces nothing; like numpy and numbagg, reduce over a fresh
    trailing length-1 axis so the result keeps the input's shape."""
    a = a.reshape(a.shape + (1,))
    return a, (a.ndim - 1,)


def _reduce(spec: OpSpec, arr, axis, *params: int):
    a = _native_endian(np.asarray(arr))
    original_dtype = a.dtype
    a = spec.promote(a)
    if a.ndim == 0:
        a = a.reshape(1)  # view; numbagg reduces 0-d as a single element
        if axis is not None and not _axis_tuple(axis):
            axis = None  # reducing nothing of a scalar is the scalar

    _require_dtype(_native.nanfuncs, spec.name, a.dtype, sorted_names=True)
    axes = _resolve_axes(axis, a, sort_axes=spec.sort_axes)
    if not axes:
        a, axes = _append_unit_axis(a)
    # A zero outer extent gives an empty result, not an empty reduction.
    if (
        spec.empty_error is not None
        and a.size == 0
        and all(extent != 0 or d in axes for d, extent in enumerate(a.shape))
    ):
        raise ValueError(spec.empty_error)
    entry = getattr(_native.nanfuncs, spec.name)
    result = entry((a,), (axes,), params, get_config())
    # Narrow integers ran on int32/int64 and are cast back exactly; float16
    # keeps numbagg's float32 loop result.
    if spec.keep_dtype and original_dtype.kind in "biu" and result.dtype != original_dtype:
        result = result.astype(original_dtype)
    if spec.invalid_output_error is not None and result.size > 0 and np.any(result < 0):
        raise ValueError(spec.invalid_output_error)
    return result
