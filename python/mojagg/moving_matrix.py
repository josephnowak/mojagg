"""Moving covariance and correlation matrices matching numbagg semantics."""

from __future__ import annotations

from typing import Any

import numpy as np

from mojagg import _native
from mojagg._ops import (
    _min_weight,
    _parse_window_min_count,
    _prepare_alpha_dtype,
    _prepare_moving_array,
)
from mojagg.config import get_config
from mojagg.matrix import nancorrmatrix, nancovmatrix


def _matrix_shape_error(a: np.ndarray, op: str) -> None:
    if a.ndim < 2:
        raise ValueError(f"{op} requires at least a 2D array with shape (..., obs, vars).")


def _validate_window(a: np.ndarray, window: int) -> None:
    if not 0 < window <= a.shape[-2]:
        raise ValueError(f"window not in valid range: {window}")


def _prepare_matrix_alpha(
    alpha: Any,
    shape: tuple[int, ...],
    dtype: np.dtype,
    op: str,
) -> np.ndarray:
    """Broadcast observation weights to the full ``(obs, vars)`` core.

    The native signature uses the same two dimensional core for values and
    weights.  Repeating an observation weight along ``vars`` preserves the
    upstream ``(m,n),(m),()->(m,n,n)`` gufunc contract while leaving outer
    broadcasting to the gufunc planner.
    """

    alpha_arr = _prepare_alpha_dtype(alpha, dtype, op)

    batch_shape = shape[:-2]
    observation_shape = batch_shape + (shape[-2],)
    if alpha_arr.ndim == 0:
        observation_alpha = np.broadcast_to(alpha_arr, observation_shape)
    elif alpha_arr.ndim == 1:
        if alpha_arr.shape[0] != shape[-2]:
            raise ValueError(
                f"{op} alpha must have length {shape[-2]} along the observation axis; "
                f"got {alpha_arr.shape[0]}"
            )
        alpha_shape = (1,) * len(batch_shape) + (shape[-2],)
        observation_alpha = np.broadcast_to(alpha_arr.reshape(alpha_shape), observation_shape)
    elif alpha_arr.ndim == len(shape) - 1:
        try:
            observation_alpha = np.broadcast_to(alpha_arr, observation_shape)
        except ValueError:
            raise ValueError(
                f"{op} alpha shape {alpha_arr.shape} cannot broadcast to {observation_shape}"
            ) from None
    else:
        try:
            return np.broadcast_to(alpha_arr, shape)
        except ValueError:
            raise ValueError(
                f"{op} alpha shape {alpha_arr.shape} cannot broadcast to {shape}"
            ) from None

    return np.broadcast_to(observation_alpha[..., None], shape)


def _move_matrix(
    a: Any,
    *,
    window: Any,
    min_count: Any,
    op: str,
) -> np.ndarray:
    values = np.asarray(a)
    _matrix_shape_error(values, op)
    window_int, min_count_int = _parse_window_min_count(window, min_count)
    _validate_window(values, window_int)
    values = _prepare_moving_array(values, op)
    axes = (values.ndim - 2, values.ndim - 1)
    result = getattr(_native.moving, op)(
        (values,),
        (axes,),
        (window_int, min_count_int),
        get_config(),
    )
    if window_int == values.shape[-2] and min_count_int == window_int:
        reference_input = np.swapaxes(values, -1, -2)
        if op == "move_corrmatrix":
            result[..., -1, :, :] = nancorrmatrix(reference_input)
        elif op == "move_covmatrix":
            result[..., -1, :, :] = nancovmatrix(reference_input)
    return result


def _move_exp_matrix(
    a: Any,
    alpha: Any,
    *,
    min_weight: Any,
    op: str,
) -> np.ndarray:
    values = np.asarray(a)
    _matrix_shape_error(values, op)
    values = _prepare_moving_array(values, op)
    alpha_arr = _prepare_matrix_alpha(alpha, values.shape, values.dtype, op)
    axes = (values.ndim - 2, values.ndim - 1)
    return getattr(_native.moving, op)(
        (values, alpha_arr),
        (axes, axes),
        (_min_weight(min_weight, op),),
        get_config(),
    )


def move_corrmatrix(
    a: Any,
    window: int,
    min_count: int | None = None,
    **kwargs: Any,
) -> np.ndarray:
    """Trailing NaN-aware moving correlation matrices."""

    return _move_matrix(
        a,
        window=window,
        min_count=min_count,
        op="move_corrmatrix",
    )


def move_covmatrix(
    a: Any,
    window: int,
    min_count: int | None = None,
    **kwargs: Any,
) -> np.ndarray:
    """Trailing NaN-aware moving covariance matrices."""

    return _move_matrix(
        a,
        window=window,
        min_count=min_count,
        op="move_covmatrix",
    )


def move_exp_nancorrmatrix(
    a: Any,
    alpha: Any,
    min_weight: float = 0,
    **kwargs: Any,
) -> np.ndarray:
    """Exponentially weighted moving correlation matrices."""

    return _move_exp_matrix(
        a,
        alpha,
        min_weight=min_weight,
        op="move_exp_nancorrmatrix",
    )


def move_exp_nancovmatrix(
    a: Any,
    alpha: Any,
    min_weight: float = 0,
    **kwargs: Any,
) -> np.ndarray:
    """Exponentially weighted moving covariance matrices."""

    return _move_exp_matrix(
        a,
        alpha,
        min_weight=min_weight,
        op="move_exp_nancovmatrix",
    )


__all__ = [
    "move_corrmatrix",
    "move_covmatrix",
    "move_exp_nancorrmatrix",
    "move_exp_nancovmatrix",
]
