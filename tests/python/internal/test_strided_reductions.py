"""Parity for zero-copy and batched gufunc read cores."""

import numbagg
import numpy as np
import pytest

import mojagg


@pytest.fixture(scope="module", params=["anynan", "allnan", "nancount", "nansum", "nanmean"])
def reductions(request):
    name = request.param
    was_registered = mojagg.is_registered()
    mojagg.unregister()
    try:
        reference = getattr(numbagg, name)
    finally:
        if was_registered:
            mojagg.register()
    return getattr(mojagg, name), reference


def _check(reductions, values, axis):
    operation, reference = reductions
    with np.errstate(invalid="ignore"):
        actual = operation(values, axis=axis)
        expected = reference(values, axis=axis)
    assert actual.shape == np.shape(expected)
    assert actual.dtype == np.asarray(expected).dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_core_layouts(reductions, dtype):
    values = np.full((3, 5, 33), 1, dtype=dtype)
    values[0, 0, :] = np.nan
    values[1, 2, ::3] = np.nan
    values[2, :, -1] = np.nan
    values[1, 3, 1:3] = [-np.inf, np.inf]

    with mojagg.config(threads=1):
        for array, axis in (
            (values[..., ::2], -1),
            (values[..., ::-1], -1),
            (values[0].T, 0),
            (np.broadcast_to(values[:, :, :1], values.shape), -1),
            (values, (0, 1)),  # Uniformly strided flattened core.
            (values, (0, 2)),  # Non-affine flattened core still uses scratch.
            (values, (2, 0)),
            (values[::-1, :, ::-2], (1, 2)),
            (values, None),
            (values[:, :, :0], -1),
            (values[:0], -1),
        ):
            _check(reductions, array, axis)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_contiguous_tails_and_identities(reductions, dtype):
    values = np.zeros((3, 66), dtype=dtype)
    values[1, :] = np.nan
    for length in (0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65):
        if length:
            values[2, length - 1] = np.nan
        _check(reductions, values[:, :length], -1)
        if length:
            values[2, length - 1] = 0


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_interleaved_outer_runs(reductions, threads, dtype):
    # A three-worker split cuts through the 23-column runs, and the runs
    # have a scalar remainder after full SIMD groups.
    values = np.arange(4 * 129 * 23, dtype=dtype).reshape(4, 129, 23)
    values[:, :, ::5] = np.nan
    values[:, 65:, 1::5] = np.nan
    values[1, :32, 2::5] = np.nan
    with mojagg.config(threads=threads, parallel_threshold=1, parallel_min_groups=2):
        _check(reductions, values, axis=1)
        _check(reductions, values[::-1, :, ::-1], axis=1)


@pytest.mark.parametrize("name", ["nansum", "nanmean"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_interleaved_sums_preserve_contiguous_accumulation(name, dtype):
    rng = np.random.default_rng(42)
    values = rng.standard_normal((2, 193, 23)).astype(dtype)
    values[:, ::7, :] *= 1e8
    values[:, ::13, :] = np.nan
    values[:, :, -1] = np.nan

    operation = getattr(mojagg, name)
    contiguous = np.ascontiguousarray(values.swapaxes(1, 2))
    with mojagg.config(threads=3, parallel_threshold=1, parallel_min_groups=2):
        np.testing.assert_array_equal(operation(values, axis=1), operation(contiguous, axis=-1))


@pytest.mark.parametrize("slices", [23, 64])
def test_parallel_probe_and_late_matches(reductions, slices):
    values = np.zeros((129, slices), dtype=np.float64)
    if reductions[0].__name__ == "allnan":
        values[:] = np.nan
        values[0, :] = 0.0
    else:
        values[0, :] = np.nan
    with mojagg.config(threads=3, parallel_threshold=1, parallel_min_groups=2):
        _check(reductions, values, axis=0)
        values[[0, -1], -1] = values[[-1, 0], -1]
        _check(reductions, values, axis=0)


@pytest.mark.parametrize("dtype", [np.bool_, np.int16, np.int32, np.int64])
def test_integer_cores(reductions, dtype):
    values = np.ones((5, 8), dtype=dtype)[:, ::-2]
    with mojagg.config(threads=1):
        _check(reductions, values, axis=1)
        _check(reductions, values[:, :0], axis=1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_large_count_is_exact_with_and_without_core_splitting(dtype):
    a = np.ones((2, (1 << 21) + 17), dtype=dtype)
    a[0, ::7] = np.nan
    a[1, 3::11] = np.nan
    a[:, -1] = np.inf
    registered = mojagg.is_registered()
    mojagg.unregister()
    try:
        expected = numbagg.nancount(a, axis=1)
    finally:
        if registered:
            mojagg.register()

    for array in (a, a[::-1, ::-1]):
        with mojagg.config(threads=3, deterministic_serial=False):
            actual = mojagg.nancount(array, axis=1)
        with mojagg.config(threads=3, deterministic_serial=True):
            serial = mojagg.nancount(array, axis=1)
        np.testing.assert_array_equal(actual, serial, strict=True)
        reference = expected if array is a else expected[::-1]
        np.testing.assert_array_equal(actual, reference, strict=True)

    with mojagg.config(threads=3, deterministic_serial=False):
        np.testing.assert_equal(mojagg.nancount(a), expected.sum())
        np.testing.assert_equal(mojagg.nancount(np.broadcast_to(np.nan, a.shape)), 0)
        np.testing.assert_equal(mojagg.nancount(a[:0]), 0)
