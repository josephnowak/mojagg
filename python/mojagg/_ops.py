"""Shared validation for the native operation registry."""

from __future__ import annotations

from functools import cache
from operator import index
from types import ModuleType

import numpy as np

from mojagg import _native


def _native_endian(a: np.ndarray) -> np.ndarray:
    return a if a.dtype.isnative else a.byteswap().view(a.dtype.newbyteorder("="))


@cache
def _supported_dtype_set(module: ModuleType, name: str) -> frozenset[np.dtype]:
    return frozenset(map(np.dtype, module.supported_dtypes[name]))


def _require_dtype(
    module: ModuleType, name: str, dtype: np.dtype, *, sorted_names: bool = False
) -> None:
    if dtype not in _supported_dtype_set(module, name):
        supported = module.supported_dtypes[name]
        choices = str(sorted(supported)) if sorted_names else ", ".join(supported)
        raise TypeError(f"{name} does not support dtype {dtype}; supported: {choices}")


def _prepare_moving_array(a: np.ndarray, name: str) -> np.ndarray:
    a = _native_endian(a)
    if a.dtype == np.float16:
        a = a.astype(np.float32)
    elif np.issubdtype(a.dtype, np.integer) or a.dtype == np.bool_:
        a = a.astype(np.float64)
    _require_dtype(_native.moving, name, a.dtype)
    return a


def _axis_tuple(axis) -> tuple[int, ...]:
    """Normalize any axis spelling numpy accepts into a tuple of ints.

    numbagg (>=0.10) takes ``SupportsIndex | Sequence[SupportsIndex]``: a Python
    int, a numpy integer and a 0-d array are single axes, while a tuple, list,
    range or 1-d array is a set of them. Bounds are validated by the caller.
    """
    try:
        return (index(axis),)
    except TypeError:
        return tuple(index(ax) for ax in axis)


def _parse_window_min_count(window, min_count) -> tuple[int, int]:
    window = index(window)
    if min_count is None:
        return window, window
    min_count = index(min_count)
    if min_count < 0:
        raise ValueError(f"min_count must be positive: {min_count}")
    if min_count > window:
        # numbagg, pandas and bottleneck reject an unsatisfiable min_count rather
        # than returning an all-NaN result.
        raise ValueError(f"min_count ({min_count}) cannot be greater than window ({window})")
    return window, min_count


def _parse_ddof(ddof, name: str) -> int:
    try:
        return index(ddof)
    except TypeError:
        raise TypeError(f"{name}: ddof must be an integer") from None


def _prepare_alpha_dtype(alpha, dtype: np.dtype, name: str) -> np.ndarray:
    a = _native_endian(np.asarray(alpha))
    if not np.issubdtype(a.dtype, np.number) or np.issubdtype(a.dtype, np.complexfloating):
        supported = ", ".join(_native.moving.supported_dtypes[name])
        raise TypeError(f"{name} alpha does not support dtype {a.dtype}; supported: {supported}")
    return a.astype(dtype, copy=False)


def _min_weight(value, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        raise TypeError(f"{name} min_weight must be a real number") from None
