"""Forward and backward fill functions matching numbagg semantics."""

from __future__ import annotations

from operator import index
from typing import Any

import numpy as np

from mojagg import _native
from mojagg._ops import _axis_tuple
from mojagg.config import get_config


def _normalize_fill_axes(axis, ndim: int, name: str) -> tuple[int]:
    # Filling runs along a single axis, in any spelling numpy accepts.
    axes = _axis_tuple(axis)
    if len(axes) != 1:
        raise ValueError(f"exactly one axis can be passed to {name}; got {axis}")
    return (np.lib.array_utils.normalize_axis_index(axes[0], ndim),)


def _fill(
    arr: Any,
    limit: int | None = None,
    axis: int | tuple[int, ...] = -1,
    is_backward: bool = False,
) -> np.ndarray:
    a = np.asarray(arr)
    if not np.issubdtype(a.dtype, np.number):
        raise TypeError(f"Unsupported dtype for fill operation: {a.dtype}")

    axes = _normalize_fill_axes(axis, a.ndim, "bfill" if is_backward else "ffill")

    if limit is None:
        limit = int(np.prod([a.shape[axis] for axis in axes], dtype=np.int64))
    else:
        try:
            limit = index(limit)
        except TypeError:
            raise TypeError("`limit` must be an integer or None") from None
        if limit < 0:
            raise ValueError(f"`limit` must be positive: {limit}")

    if a.size == 0 or any(a.shape[axis] == 0 for axis in axes):
        return a.copy()

    # Integers cannot contain NaNs. Preserve numbagg's fresh-output behavior.
    if np.issubdtype(a.dtype, np.integer):
        return a.copy()
    if not np.issubdtype(a.dtype, np.floating):
        raise TypeError(f"Unsupported dtype for fill operation: {a.dtype}")

    orig_dtype = a.dtype
    if orig_dtype not in (np.float32, np.float64):
        target_dtype = np.float32 if orig_dtype.itemsize <= 4 else np.float64
        a = a.astype(target_dtype)

    kernel = _native.nanfuncs.bfill if is_backward else _native.nanfuncs.ffill
    out_execution = kernel((a,), (axes,), (limit,), get_config())
    output_axes = tuple(range(out_execution.ndim - len(axes), out_execution.ndim))
    out = np.moveaxis(out_execution, output_axes, axes)

    if out.dtype != orig_dtype:
        out = out.astype(orig_dtype)
    return out


def ffill(
    a: Any,
    limit: int | None = None,
    axis: int | tuple[int, ...] = -1,
    **kwargs,
) -> np.ndarray:
    """Forward fill missing values.

    Parameters
    ----------
    a : array_like
        Input array.
    limit : int, optional
        Maximum number of consecutive NaN values to forward fill.
        Defaults to the length of the axis.
    axis : int, default -1
        Axis along which to fill missing values.

    Returns
    -------
    ndarray
        Array with NaN values forward-filled.
    """
    return _fill(a, limit=limit, axis=axis, is_backward=False)


def bfill(
    a: Any,
    limit: int | None = None,
    axis: int | tuple[int, ...] = -1,
    **kwargs,
) -> np.ndarray:
    """Backward fill missing values.

    Parameters
    ----------
    a : array_like
        Input array.
    limit : int, optional
        Maximum number of consecutive NaN values to backward fill.
        Defaults to the length of the axis.
    axis : int, default -1
        Axis along which to fill missing values.

    Returns
    -------
    ndarray
        Array with NaN values backward-filled.
    """
    return _fill(a, limit=limit, axis=axis, is_backward=True)
