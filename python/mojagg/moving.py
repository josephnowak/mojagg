"""Numbagg-compatible moving-window operations."""

from __future__ import annotations

from typing import Any

import numpy as np

from mojagg import _native
from mojagg._ops import _axis_tuple, _parse_window_min_count, _prepare_moving_array
from mojagg.config import get_config
from mojagg.moving_matrix import move_corrmatrix, move_covmatrix


def _normalize_axis(
    axis: Any,
    ndim: int,
    op: str,
    n_arrays: int = 1,
    *,
    only_one: str = "only one axis can be passed",
) -> int | None:
    """Resolve a moving function's single axis, in any spelling numpy accepts.

    An empty axis means no window to move along, so the caller returns its
    input; ``None`` signals that case.
    """
    if axis is None:
        raise TypeError(f"{op} axis must be an integer")
    axes = _axis_tuple(axis)
    if not axes:
        if n_arrays > 1:
            raise ValueError(
                "`axis` cannot be empty when passing more than one array; "
                "since we default to returning the input."
            )
        return None
    if len(axes) != 1:
        raise ValueError(f"{only_one} to {op}; got {axis}")
    return int(np.lib.array_utils.normalize_axis_index(axes[0], ndim))


def _validate_window(a_arr: np.ndarray, window: int, axis: int) -> None:
    if not 0 < window <= a_arr.shape[axis]:
        raise ValueError(f"window not in valid range: {window}")


def _move_unary(
    a: Any,
    *,
    window: Any,
    min_count: Any,
    axis: Any,
    op: str,
) -> np.ndarray:
    a_arr = np.asarray(a)
    window_int, min_count_int = _parse_window_min_count(window, min_count)
    normalized_axis = _normalize_axis(axis, a_arr.ndim, op)
    if normalized_axis is None:
        return a_arr
    _validate_window(a_arr, window_int, normalized_axis)

    a_arr = _prepare_moving_array(a_arr, op)
    if op == "move_mean" and window_int == 1:
        if min_count_int <= 1:
            return a_arr.copy()
        return np.full_like(a_arr, np.nan, dtype=a_arr.dtype)
    out_moved = getattr(_native.moving, op)(
        (a_arr,),
        ((normalized_axis,),),
        (window_int, min_count_int),
        get_config(),
    )
    return np.moveaxis(out_moved, -1, normalized_axis)


def _move_binary(
    a: Any,
    b: Any,
    *,
    window: Any,
    min_count: Any,
    axis: Any,
    op: str,
) -> np.ndarray:
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)
    window_int, min_count_int = _parse_window_min_count(window, min_count)
    normalized_axis = _normalize_axis(axis, a_arr.ndim, op, n_arrays=2)
    if normalized_axis is None:
        return a_arr
    _validate_window(a_arr, window_int, normalized_axis)

    a_arr = _prepare_moving_array(a_arr, op)
    b_arr = _prepare_moving_array(b_arr, op)
    if a_arr.dtype != b_arr.dtype:
        raise TypeError(
            f"{op} requires inputs with the same dtype; got {a_arr.dtype} and {b_arr.dtype}"
        )

    requested_axis = _axis_tuple(axis)[0]
    b_axis = requested_axis if requested_axis < 0 else normalized_axis
    if a_arr.shape == b_arr.shape:
        # The planner can select both core axes directly without broadcasting.
        inputs = (a_arr, b_arr)
        axes = (normalized_axis,)
        output_axis = normalized_axis
    else:
        moved_a = np.moveaxis(a_arr, normalized_axis, -1)
        moved_b = np.moveaxis(b_arr, b_axis, -1)
        moved_a, moved_b = np.broadcast_arrays(moved_a, moved_b)
        if moved_a.shape[-1] != moved_b.shape[-1]:
            raise ValueError(
                f"{op} inputs must have the same length along axis {normalized_axis}; "
                f"got {moved_a.shape[-1]} and {moved_b.shape[-1]}"
            )
        inputs = (moved_a, moved_b)
        axes = (moved_a.ndim - 1,)
        output_axis = moved_a.ndim - a_arr.ndim + normalized_axis
    out_moved = getattr(_native.moving, op)(
        inputs,
        (axes, axes),
        (window_int, min_count_int),
        get_config(),
    )
    return np.moveaxis(out_moved, -1, output_axis)


def move_sum(
    a: Any,
    *,
    window: int,
    min_count: int | None = None,
    axis: int | tuple[int, ...] = -1,
    **kwargs: Any,
) -> np.ndarray:
    """Trailing NaN-aware moving sum.

    The result has the same shape and floating dtype as the input, except that
    float16 inputs promote to float32. Partial windows are emitted during
    warm-up; ``min_count`` controls when a value is valid and defaults to
    ``window``.
    """

    return _move_unary(
        a,
        window=window,
        min_count=min_count,
        axis=axis,
        op="move_sum",
    )


def move_mean(
    a: Any,
    *,
    window: int,
    min_count: int | None = None,
    axis: int | tuple[int, ...] = -1,
    **kwargs: Any,
) -> np.ndarray:
    """Trailing NaN-aware moving mean."""

    return _move_unary(
        a,
        window=window,
        min_count=min_count,
        axis=axis,
        op="move_mean",
    )


def move_var(
    a: Any,
    *,
    window: int,
    min_count: int | None = None,
    axis: int | tuple[int, ...] = -1,
    **kwargs: Any,
) -> np.ndarray:
    """Trailing NaN-aware moving sample variance."""

    return _move_unary(
        a,
        window=window,
        min_count=min_count,
        axis=axis,
        op="move_var",
    )


def move_std(
    a: Any,
    *,
    window: int,
    min_count: int | None = None,
    axis: int | tuple[int, ...] = -1,
    **kwargs: Any,
) -> np.ndarray:
    """Trailing NaN-aware moving sample standard deviation."""

    return _move_unary(
        a,
        window=window,
        min_count=min_count,
        axis=axis,
        op="move_std",
    )


def move_cov(
    a: Any,
    b: Any,
    *,
    window: int,
    min_count: int | None = None,
    axis: int | tuple[int, ...] = -1,
    **kwargs: Any,
) -> np.ndarray:
    """Trailing pairwise NaN-aware moving sample covariance."""

    return _move_binary(
        a,
        b,
        window=window,
        min_count=min_count,
        axis=axis,
        op="move_cov",
    )


def move_corr(
    a: Any,
    b: Any,
    *,
    window: int,
    min_count: int | None = None,
    axis: int | tuple[int, ...] = -1,
    **kwargs: Any,
) -> np.ndarray:
    """Trailing pairwise NaN-aware moving correlation."""

    return _move_binary(
        a,
        b,
        window=window,
        min_count=min_count,
        axis=axis,
        op="move_corr",
    )


__all__ = [
    "move_mean",
    "move_sum",
    "move_std",
    "move_var",
    "move_cov",
    "move_corr",
    "move_corrmatrix",
    "move_covmatrix",
]
