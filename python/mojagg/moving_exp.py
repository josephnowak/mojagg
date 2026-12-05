"""Numbagg-compatible exponentially weighted moving operations."""

from __future__ import annotations

from functools import update_wrapper
from typing import Any

import numpy as np

from mojagg import _native
from mojagg._ops import _min_weight, _prepare_alpha_dtype, _prepare_moving_array
from mojagg.config import get_config
from mojagg.moving import _normalize_axis


def _prepare_alpha(
    alpha: Any,
    shape: tuple[int, ...],
    axis: int,
    dtype: np.dtype,
    op: str,
) -> tuple[np.ndarray, tuple[int, ...]]:
    alpha_arr = _prepare_alpha_dtype(alpha, dtype, op)
    if alpha_arr.ndim == 0:
        return alpha_arr, ()
    if alpha_arr.ndim == 1:
        if alpha_arr.shape[0] != shape[axis]:
            raise ValueError(
                f"{op} alpha must have length {shape[axis]} along the moving axis; "
                f"got {alpha_arr.shape[0]}"
            )
        return alpha_arr, (0,)
    try:
        return np.broadcast_to(alpha_arr, shape), (axis,)
    except ValueError:
        raise ValueError(
            f"{op} alpha shape {alpha_arr.shape} cannot broadcast to {shape}"
        ) from None


def _move_exp_unary(
    a: Any,
    alpha: Any,
    *,
    min_weight: Any,
    axis: Any,
    op: str,
) -> np.ndarray:
    values = np.asarray(a)
    normalized_axis = _normalize_axis(axis, values.ndim, op)
    if normalized_axis is None:
        return values

    values = _prepare_moving_array(values, op)
    alpha_arr, alpha_axes = _prepare_alpha(
        alpha,
        values.shape,
        normalized_axis,
        values.dtype,
        op,
    )
    result = getattr(_native.moving, op)(
        (values, alpha_arr),
        ((normalized_axis,), alpha_axes),
        (_min_weight(min_weight, op),),
        get_config(),
    )
    return np.moveaxis(result, -1, normalized_axis)


def _move_exp_binary(
    a1: Any,
    a2: Any,
    alpha: Any,
    *,
    min_weight: Any,
    axis: Any,
    op: str,
) -> np.ndarray:
    values1 = np.asarray(a1)
    values2 = np.asarray(a2)
    normalized_axis = _normalize_axis(axis, values1.ndim, op, n_arrays=2)
    if normalized_axis is None:
        raise ValueError(
            "`axis` cannot be an empty tuple when passing more than one array; "
            "since we default to returning the input."
        )

    values1 = _prepare_moving_array(values1, op)
    values2 = _prepare_moving_array(values2, op)
    if values1.dtype != values2.dtype:
        raise TypeError(
            f"{op} requires inputs with the same dtype; got {values1.dtype} and {values2.dtype}"
        )

    requested_axis = axis[0] if isinstance(axis, tuple) else axis
    axis1 = normalized_axis
    axis2 = int(np.lib.array_utils.normalize_axis_index(requested_axis, values2.ndim))
    if values1.shape[axis1] != values2.shape[axis2]:
        raise ValueError(
            f"{op} inputs must have the same length along the moving axis; "
            f"got {values1.shape[axis1]} and {values2.shape[axis2]}"
        )

    values1_ndim = values1.ndim
    values1, values2 = np.broadcast_arrays(values1, values2)
    common_axis = values1.ndim - values1_ndim + normalized_axis
    alpha_arr, alpha_axes = _prepare_alpha(
        alpha,
        values1.shape,
        common_axis,
        values1.dtype,
        op,
    )
    axes = (common_axis,)
    result = getattr(_native.moving, op)(
        (values1, values2, alpha_arr),
        (axes, axes, alpha_axes),
        (_min_weight(min_weight, op),),
        get_config(),
    )
    return np.moveaxis(result, -1, common_axis)


def move_exp_nancount(
    a: Any,
    /,
    *,
    alpha: Any,
    min_weight: float = 0,
    axis: int | tuple[int, ...] = -1,
    **kwargs: Any,
) -> np.ndarray:
    """Exponentially weighted moving count of non-NaN values."""

    return _move_exp_unary(
        a,
        alpha,
        min_weight=min_weight,
        axis=axis,
        op="move_exp_nancount",
    )


def move_exp_nanmean(
    a: Any,
    /,
    *,
    alpha: Any,
    min_weight: float = 0,
    axis: int | tuple[int, ...] = -1,
    **kwargs: Any,
) -> np.ndarray:
    """Exponentially weighted moving mean ignoring NaN values."""

    return _move_exp_unary(
        a,
        alpha,
        min_weight=min_weight,
        axis=axis,
        op="move_exp_nanmean",
    )


def move_exp_nansum(
    a: Any,
    /,
    *,
    alpha: Any,
    min_weight: float = 0,
    axis: int | tuple[int, ...] = -1,
    **kwargs: Any,
) -> np.ndarray:
    """Exponentially weighted moving sum ignoring NaN values."""

    return _move_exp_unary(
        a,
        alpha,
        min_weight=min_weight,
        axis=axis,
        op="move_exp_nansum",
    )


def move_exp_nanvar(
    a: Any,
    /,
    *,
    alpha: Any,
    min_weight: float = 0,
    axis: int | tuple[int, ...] = -1,
    **kwargs: Any,
) -> np.ndarray:
    """Exponentially weighted moving sample variance ignoring NaNs."""

    return _move_exp_unary(
        a,
        alpha,
        min_weight=min_weight,
        axis=axis,
        op="move_exp_nanvar",
    )


def move_exp_nanstd(
    a: Any,
    /,
    *,
    alpha: Any,
    min_weight: float = 0,
    axis: int | tuple[int, ...] = -1,
    **kwargs: Any,
) -> np.ndarray:
    """Exponentially weighted moving sample standard deviation."""

    return _move_exp_unary(
        a,
        alpha,
        min_weight=min_weight,
        axis=axis,
        op="move_exp_nanstd",
    )


def move_exp_nancov(
    a1: Any,
    a2: Any,
    /,
    *,
    alpha: Any,
    min_weight: float = 0,
    axis: int | tuple[int, ...] = -1,
    **kwargs: Any,
) -> np.ndarray:
    """Exponentially weighted moving sample covariance."""

    return _move_exp_binary(
        a1,
        a2,
        alpha,
        min_weight=min_weight,
        axis=axis,
        op="move_exp_nancov",
    )


def move_exp_nancorr(
    a1: Any,
    a2: Any,
    /,
    *,
    alpha: Any,
    min_weight: float = 0,
    axis: int | tuple[int, ...] = -1,
    **kwargs: Any,
) -> np.ndarray:
    """Exponentially weighted moving correlation."""

    return _move_exp_binary(
        a1,
        a2,
        alpha,
        min_weight=min_weight,
        axis=axis,
        op="move_exp_nancorr",
    )


class _NumbaggFunction:
    """Callable metadata wrapper matching numbagg's function representation."""

    def __init__(self, function):
        self._function = function
        update_wrapper(self, function)

    def __call__(self, *args, **kwargs):
        return self._function(*args, **kwargs)

    def __repr__(self):
        return f"numbagg.{self.__name__}"


move_exp_nanmean = _NumbaggFunction(move_exp_nanmean)


__all__ = [
    "move_exp_nancorr",
    "move_exp_nancount",
    "move_exp_nancov",
    "move_exp_nanmean",
    "move_exp_nanstd",
    "move_exp_nansum",
    "move_exp_nanvar",
]
