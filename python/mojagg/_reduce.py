"""Public dtype, axis, and result rules for native reductions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from mojagg import _native
from mojagg._ops import _native_endian, _require_dtype
from mojagg.config import get_config

_NANSUM_LIKE_PROMOTIONS = {
    np.dtype(np.float16): np.float32,
    np.dtype(np.bool_): np.int32,
    np.dtype(np.uint8): np.int32,
    np.dtype(np.int8): np.int32,
    np.dtype(np.int16): np.int32,
    np.dtype(np.uint16): np.int32,
    np.dtype(np.uint32): np.int64,
}


def _promote_nansum_like(a: np.ndarray) -> np.ndarray:
    """numbagg promotion for int-supporting reductions (nansum, nancount,
    nanmin/max, nanargmin/max, allnan, anynan).

    int64->int64, int32->int32, uint32->int64, small-int/bool->int32,
    f16->f32, f32/f64 stay.
    """
    dtype = _NANSUM_LIKE_PROMOTIONS.get(a.dtype)
    return a if dtype is None else a.astype(dtype)


def _promote_nanmean_like(a: np.ndarray) -> np.ndarray:
    """numbagg promotion for float-only reductions (nanmean/var/std).

    Match the reference gufunc's safe-casting order: float16, bool and small
    integers -> float32; int32/int64/uint32/uint64 -> float64. Unsupported
    nonnumeric or wider floating types reach the normal dtype error.
    """
    if a.dtype in (np.float32, np.float64):
        return a
    for dtype in (np.float32, np.float64):
        if np.can_cast(a.dtype, dtype, casting="safe"):
            return a.astype(dtype)
    return a


@dataclass(frozen=True, slots=True)
class OpSpec:
    name: str
    promote: Callable[[np.ndarray], np.ndarray] = _promote_nansum_like
    sort_axes: bool = True
    empty_error: str | None = None
    invalid_output_error: str | None = None


def _resolve_axes(axis, a: np.ndarray, *, sort_axes: bool = True) -> tuple[int, ...]:
    """Normalize axis (None/int/tuple) to a validated, stride-sorted tuple.

    numbagg semantics: None → all axes; int → 1-tuple; tuple validated for
    duplicates/bounds. Value reductions sort axes by stride DESCENDING so the
    contiguous (stride-1) axis lands innermost; arg reductions preserve tuple
    order because their flat index is part of the public result.
    The Mojo driver only ever receives this tuple form.
    """
    if a.ndim == 0:
        return ()  # caller reshapes to (1,) first
    if axis is None:
        axes = tuple(range(a.ndim))
    elif isinstance(axis, tuple):
        axes = np.lib.array_utils.normalize_axis_tuple(axis, a.ndim)
    else:
        axes = (np.lib.array_utils.normalize_axis_index(axis, a.ndim),)
    if len(axes) == 0:
        # numbagg quirk: axis=() flattens via move_axes and reduces
        # everything (its shape[:-0] slice is empty). Mirror it.
        axes = tuple(range(a.ndim))
    if not sort_axes or len(axes) < 2:
        return axes
    strides = a.strides
    return tuple(sorted(axes, key=lambda ax: -strides[ax]))


def _reduce(spec: OpSpec, arr, axis, *params: int):
    a = spec.promote(_native_endian(np.asarray(arr)))
    if a.ndim == 0:
        a = a.reshape(1)  # view; numbagg reduces 0-d as a single element

    _require_dtype(_native.nanfuncs, spec.name, a.dtype, sorted_names=True)
    axes = _resolve_axes(axis, a, sort_axes=spec.sort_axes)
    # A zero outer extent gives an empty result, not an empty reduction.
    if (
        spec.empty_error is not None
        and a.size == 0
        and all(extent != 0 or d in axes for d, extent in enumerate(a.shape))
    ):
        raise ValueError(spec.empty_error)
    entry = getattr(_native.nanfuncs, spec.name)
    result = entry((a,), (axes,), params, get_config())
    if spec.invalid_output_error is not None and result.size > 0 and np.any(result < 0):
        raise ValueError(spec.invalid_output_error)
    return result
