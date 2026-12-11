from __future__ import annotations

import numpy as np
import pytest

import mojagg


def _numbagg_move(name, *arrays, **kwargs):
    import numbagg

    registered = mojagg.is_registered()
    mojagg.unregister()
    try:
        return getattr(numbagg, name)(*arrays, **kwargs)
    finally:
        if registered:
            mojagg.register()


def _assert_both_reject_min_count(name, *arrays, window, min_count):
    """numbagg >= 0.10 rejects an unsatisfiable ``min_count > window``."""
    with pytest.raises(ValueError, match="cannot be greater than window"):
        getattr(mojagg, name)(*arrays, window=window, min_count=min_count)
    with pytest.raises(ValueError, match="cannot be greater than window"):
        _numbagg_move(name, *arrays, window=window, min_count=min_count, axis=-1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("window", [1, 3, 8, 9])
@pytest.mark.parametrize("min_count", [None, 0, 1, 3])
def test_move_sum_matches_numbagg(dtype, window, min_count):
    values = np.arange(23, dtype=dtype) - dtype(7)
    values[[1, 8, 17]] = np.nan
    if min_count is not None and min_count > window:
        _assert_both_reject_min_count("move_sum", values, window=window, min_count=min_count)
        return

    actual = mojagg.move_sum(
        values,
        window=window,
        min_count=min_count,
    )
    expected = _numbagg_move(
        "move_sum",
        values,
        window=window,
        min_count=min_count,
        axis=-1,
    )

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_move_sum_axis_and_strided_input(axis):
    values = np.arange(3 * 19, dtype=np.float64).reshape(3, 19)
    values[0, 2] = np.nan
    values[2, 14] = np.nan
    if axis == -1:
        values = values[:, ::-1]

    actual = mojagg.move_sum(values, window=3, min_count=2, axis=axis)
    expected = _numbagg_move(
        "move_sum",
        values,
        window=3,
        min_count=2,
        axis=axis,
    )
    np.testing.assert_allclose(actual, expected, equal_nan=True)


def test_move_sum_axis_empty_returns_input():
    values = np.arange(5, dtype=np.float64)
    result = mojagg.move_sum(values, window=0, axis=())
    assert result is values


def test_move_sum_validates_window_and_min_count():
    values = np.ones(5, dtype=np.float64)
    with pytest.raises(ValueError, match="min_count"):
        mojagg.move_sum(values, window=3, min_count=-1)
    with pytest.raises(ValueError, match="window"):
        mojagg.move_sum(values, window=0)
    with pytest.raises(ValueError, match="window"):
        mojagg.move_sum(values, window=6)
    with pytest.raises(ValueError, match="one axis"):
        mojagg.move_sum(values, window=3, axis=(0, 0))
    with pytest.raises(ValueError, match=r"min_count \(4\) cannot be greater than window \(3\)"):
        mojagg.move_sum(values, window=3, min_count=4)


def test_move_sum_float32_repeated_window_matches_numbagg():
    random = np.random.RandomState(0)
    values = np.tile((random.rand(10) * 1e13).astype(np.float32), 100)
    result = mojagg.move_sum(values, window=10)
    expected = _numbagg_move(
        "move_sum",
        values,
        window=10,
        min_count=None,
        axis=-1,
    )
    np.testing.assert_allclose(result, expected, equal_nan=True)


def test_move_sum_float16_promotes_to_float32():
    values = np.arange(17, dtype=np.float16)
    values[[2, 11]] = np.nan
    actual = mojagg.move_sum(values, window=5, min_count=2)
    expected = _numbagg_move(
        "move_sum",
        values,
        window=5,
        min_count=2,
        axis=-1,
    )
    assert actual.dtype == np.dtype(np.float32)
    assert expected.dtype == np.dtype(np.float32)
    np.testing.assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize("name", ["move_mean", "move_var", "move_std"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("window", [1, 3, 8, 9])
@pytest.mark.parametrize("min_count", [None, 0, 1, 3])
def test_moving_unary_matches_numbagg(name, dtype, window, min_count):
    values = np.arange(23, dtype=dtype) - dtype(7)
    values[[1, 8, 17]] = np.nan
    if min_count is not None and min_count > window:
        _assert_both_reject_min_count(name, values, window=window, min_count=min_count)
        return

    actual = getattr(mojagg, name)(
        values,
        window=window,
        min_count=min_count,
    )
    expected = _numbagg_move(
        name,
        values,
        window=window,
        min_count=min_count,
        axis=-1,
    )

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    tolerance = (2e-5, 2e-6) if dtype == np.float32 else (1e-10, 1e-12)
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=tolerance[0],
        atol=tolerance[1],
        equal_nan=True,
    )


@pytest.mark.parametrize("name", ["move_cov", "move_corr"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("window", [1, 3, 8, 9])
@pytest.mark.parametrize("min_count", [None, 0, 1, 3])
def test_moving_binary_matches_numbagg(name, dtype, window, min_count):
    first = np.arange(23, dtype=dtype) - dtype(7)
    second = first * dtype(0.5) + dtype(3)
    first[[1, 8, 17]] = np.nan
    second[[4, 8, 19]] = np.nan
    if min_count is not None and min_count > window:
        _assert_both_reject_min_count(name, first, second, window=window, min_count=min_count)
        return

    actual = getattr(mojagg, name)(
        first,
        second,
        window=window,
        min_count=min_count,
    )
    expected = _numbagg_move(
        name,
        first,
        second,
        window=window,
        min_count=min_count,
        axis=-1,
    )

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    tolerance = (2e-5, 2e-6) if dtype == np.float32 else (1e-10, 1e-12)
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=tolerance[0],
        atol=tolerance[1],
        equal_nan=True,
    )


@pytest.mark.parametrize("name", ["move_mean", "move_var", "move_std"])
def test_moving_unary_axis_and_strided_input(name):
    values = np.arange(3 * 19, dtype=np.float64).reshape(3, 19)
    values[0, 2] = np.nan
    values[2, 14] = np.nan
    values = values[:, ::-1]

    actual = getattr(mojagg, name)(values, window=3, min_count=2, axis=1)
    expected = _numbagg_move(
        name,
        values,
        window=3,
        min_count=2,
        axis=1,
    )
    np.testing.assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize("name", ["move_cov", "move_corr"])
def test_moving_binary_broadcast_and_axis(name):
    first = np.arange(2 * 19, dtype=np.float64).reshape(2, 19)
    second = np.arange(19, dtype=np.float64) + 1
    first[0, 2] = np.nan
    second[14] = np.nan

    actual = getattr(mojagg, name)(
        first,
        second,
        window=3,
        min_count=2,
        axis=-1,
    )
    expected = _numbagg_move(
        name,
        first,
        second,
        window=3,
        min_count=2,
        axis=-1,
    )
    np.testing.assert_allclose(actual, expected, equal_nan=True)


def test_moving_binary_empty_axis_is_rejected():
    values = np.arange(5, dtype=np.float64)
    with pytest.raises(ValueError, match="cannot be empty"):
        mojagg.move_cov(values, values, window=3, axis=())


def test_move_corr_one_valid_pair_is_nan():
    a = np.array([0.3, np.nan, 0.7])
    b = np.array([0.7, 0.3, 0.2])
    kwargs = {"window": 3, "min_count": 1}
    expected = _numbagg_move("move_corr", a, b, **kwargs)
    assert np.isnan(expected[:2]).all()
    np.testing.assert_allclose(mojagg.move_corr(a, b, **kwargs), expected)


def _interleaved_values(dtype, columns):
    rng = np.random.default_rng(42)
    # Distinct values avoid near-zero variances from cancellation in float32.
    values = np.broadcast_to(np.arange(-17, 18)[None, :, None], (2, 35, columns))
    a = rng.permuted(values, axis=1).astype(dtype, order="C")
    b = rng.permuted(values, axis=1).astype(dtype, order="C")
    a[:, 1::7, ::3] = np.nan
    b[:, 3::5, 1::3] = np.nan
    a[:, :, 0] = np.nan
    return a, b


@pytest.mark.parametrize("name", ["move_var", "move_std", "move_cov", "move_corr"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("columns", [19, 24])
def test_rolling_interleaved_moments(name, dtype, columns):
    a, b = _interleaved_values(dtype, columns)
    operation = getattr(mojagg, name)
    with mojagg.config(threads=3, parallel_threshold=1, parallel_min_groups=2):
        for x, y in (
            (a, b),
            (a[:, ::-1], b[:, ::-1]),
            (a, np.broadcast_to(b[:, :, :1], a.shape)),
            (a[:, :, ::-1], b[:, :, ::-1]),
        ):
            arrays = (x, y) if name in {"move_cov", "move_corr"} else (x,)
            contiguous = tuple(np.ascontiguousarray(v.swapaxes(1, -1)) for v in arrays)
            for window, min_count in ((5, 3), (35, 35)):
                kwargs = {"window": window, "min_count": min_count}
                actual = operation(*arrays, axis=1, **kwargs)
                expected = _numbagg_move(name, *arrays, axis=1, **kwargs)
                assert actual.shape == expected.shape
                assert actual.dtype == expected.dtype
                np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
                np.testing.assert_array_equal(
                    actual, operation(*contiguous, axis=-1, **kwargs).swapaxes(1, -1)
                )


@pytest.mark.parametrize("name", ["move_var", "move_std", "move_cov", "move_corr"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("length", [128, 129])
def test_rolling_short_rows_match_single_core(name, dtype, length):
    rng = np.random.default_rng(42)
    a = rng.integers(-64, 64, size=(11, length)).astype(dtype)
    b = rng.integers(-64, 64, size=a.shape).astype(dtype)
    a[0] = np.nan
    a[:, ::13] = np.nan
    b[:, ::19] = np.nan
    operation = getattr(mojagg, name)
    arrays = (a, b) if name in {"move_cov", "move_corr"} else (a,)

    for min_count in (12, 23, 24):
        kwargs = {"window": 24, "min_count": min_count}
        expected = _numbagg_move(name, *arrays, axis=-1, **kwargs)
        with mojagg.config(threads=1):
            per_row = np.stack(
                [operation(*(array[i] for array in arrays), **kwargs) for i in range(len(a))]
            )
            batched = operation(*arrays, **kwargs)
        assert batched.shape == expected.shape
        assert batched.dtype == expected.dtype
        np.testing.assert_allclose(batched, expected, rtol=2e-5, atol=2e-6)
        np.testing.assert_array_equal(batched, per_row)
        with mojagg.config(threads=3, parallel_threshold=1, parallel_min_groups=2):
            np.testing.assert_array_equal(operation(*arrays, **kwargs), per_row)


@pytest.mark.parametrize("name", ["move_corr", "move_std"])
def test_rolling_short_rows_preserve_rounding_near_zero_variance(name):
    # Even small changes to product rounding can change the NaN mask here.
    rng = np.random.default_rng(42)
    a = 0.3 + rng.normal(0.0, 1e-9, size=(11, 128))
    b = np.full(a.shape, 0.3)
    a[:, ::13] = np.nan
    b[:, ::19] = np.nan
    arrays = (a, b) if name == "move_corr" else (a,)
    operation = getattr(mojagg, name)
    with mojagg.config(threads=1):
        kwargs = {"window": 24, "min_count": 12}
        per_row = np.stack(
            [operation(*(array[i] for array in arrays), **kwargs) for i in range(len(a))]
        )
        np.testing.assert_array_equal(operation(*arrays, **kwargs), per_row)


@pytest.mark.parametrize("name", ["move_var", "move_std", "move_cov", "move_corr"])
def test_rolling_moments_long_float32_recurrence(name):
    rng = np.random.default_rng(402)
    a, b = rng.normal(1, 0.25, size=(2, 200_000)).astype(np.float32)
    a[::31] = np.nan
    b[::23] = np.nan
    inputs = (a, b) if name in {"move_cov", "move_corr"} else (a,)
    kwargs = {"window": 32, "min_count": 16, "axis": 0}
    actual = getattr(mojagg, name)(*inputs, **kwargs)
    expected = _numbagg_move(name, *inputs, **kwargs)
    assert actual.dtype == expected.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("name", ["move_exp_nancount", "move_exp_nancov", "move_exp_nancorr"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("min_weight", [0.0, 0.4])
def test_exponential_interleaved_moments(name, dtype, min_weight):
    a, b = _interleaved_values(dtype, 24)
    operation = getattr(mojagg, name)
    # Exact binary decays keep the single-observation bias zero at warm-up.
    alpha = np.resize(np.array([0.125, 0.25, 0.375], dtype=dtype), a.shape[1])

    with mojagg.config(threads=3, parallel_threshold=1, parallel_min_groups=2):
        for x, y, weight in (
            (a, b, dtype(0.25)),
            (a[:, ::-1], b[:, ::-1], dtype(0.25)),
            (a, b, alpha[::-1]),
            (a[:, :0], b[:, :0], dtype(0.25)),
        ):
            inputs = (x,) if name == "move_exp_nancount" else (x, y)
            kwargs = {"alpha": weight, "min_weight": dtype(min_weight)}
            actual = operation(*inputs, axis=1, **kwargs)
            expected = _numbagg_move(name, *inputs, axis=1, **kwargs)
            assert actual.shape == expected.shape
            assert actual.dtype == expected.dtype
            np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=1e-5)
            contiguous = tuple(np.ascontiguousarray(v.swapaxes(1, -1)) for v in inputs)
            np.testing.assert_array_equal(
                actual, operation(*contiguous, axis=-1, **kwargs).swapaxes(1, -1)
            )


@pytest.mark.parametrize(
    "name",
    ["move_covmatrix", "move_corrmatrix", "move_exp_nancovmatrix", "move_exp_nancorrmatrix"],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_moving_matrix_parallel_pairs_match_serial_and_numbagg(name, dtype):
    rng = np.random.default_rng(519)
    values = rng.normal(size=(41, 7)).astype(dtype)
    values[::7, ::2] = np.nan
    values[:, 1] = np.nan
    exponential = name.startswith("move_exp")
    operation = getattr(mojagg, name)

    for data in (values, values[::-1, ::-1], np.stack((values, values[::-1]))):
        if exponential:
            weights = np.resize(np.array([0.125, 0.25, 0.375], dtype=dtype), data.shape[-2])
            kwargs = {"alpha": weights, "min_weight": dtype(0.125)}
        else:
            kwargs = {"window": 11, "min_count": 4}
        with mojagg.config(threads=1):
            serial = operation(data, **kwargs)
        expected = _numbagg_move(name, data, **kwargs)
        assert serial.shape == expected.shape == (*data.shape, data.shape[-1])
        assert serial.dtype == expected.dtype == dtype
        np.testing.assert_allclose(serial, expected, rtol=3e-4, atol=1e-5, equal_nan=True)
        with mojagg.config(threads=3, parallel_threshold=1, parallel_min_groups=2):
            np.testing.assert_array_equal(operation(data, **kwargs), serial)

    # Test the full-window finalizer for trailing kernels and an empty
    # observation axis for exponential kernels.
    if exponential:
        data, kwargs = values[:0], {"alpha": dtype(0.25)}
    else:
        data, kwargs = values, {"window": len(values), "min_count": len(values)}
    with mojagg.config(threads=1):
        serial = operation(data, **kwargs)
    with mojagg.config(threads=3, parallel_threshold=1):
        np.testing.assert_array_equal(operation(data, **kwargs), serial)
