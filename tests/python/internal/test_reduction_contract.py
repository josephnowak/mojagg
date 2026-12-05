"""SIMD masks/tails, dtype specializations and slice-local termination."""

import numpy as np
import pytest

import mojagg
from mojagg import _native
from mojagg._reduce import _resolve_axes
from mojagg.config import MojaggConfig


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_allnan_every_lane_and_tail(dtype):
    for n in (0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 129):
        a = np.full(n, np.nan, dtype=dtype)
        assert bool(mojagg.allnan(a))
        for i in range(n):
            for value in (0.0, np.inf, -np.inf):
                a[i] = value
                assert not bool(mojagg.allnan(a)), (dtype, n, i, value)
            a[i] = np.nan


@pytest.mark.parametrize(
    "float_dtype,uint_dtype,bits",
    [
        (
            np.float32,
            np.uint32,
            [0x7FC00001, 0xFFC00002, 0x7F800001, 0xFF800001],
        ),
        (
            np.float64,
            np.uint64,
            [
                0x7FF8000000000001,
                0xFFF8000000000002,
                0x7FF0000000000001,
                0xFFF0000000000001,
            ],
        ),
    ],
)
def test_nan_signs_and_payloads(float_dtype, uint_dtype, bits):
    a = np.tile(np.array(bits, dtype=uint_dtype).view(float_dtype), 33)
    assert bool(mojagg.allnan(a))
    assert mojagg.nansum(a) == 0
    a[-1] = np.inf
    assert not bool(mojagg.allnan(a))
    assert mojagg.nansum(a) == np.inf


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_sum_block_boundaries_and_strides(dtype):
    for n in range(130):
        a = (np.arange(n) % 13 - 6).astype(dtype)
        if np.issubdtype(dtype, np.floating):
            a[::7] = np.nan
        for view in (a, a[::2], a[::-1], a[::-3]):
            np.testing.assert_equal(mojagg.nansum(view), np.nansum(view))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
@pytest.mark.parametrize("threshold", [0, 2**60])
@pytest.mark.parametrize("strided", [False, True])
def test_multi_output_independence(dtype, threshold, strided):
    floating = np.issubdtype(dtype, np.floating)
    a = np.full((9, 32, 65), np.nan if floating else 1, dtype=dtype)
    if floating:
        a[0, ::3, 0] = np.inf
        a[-1, 1::3, -1] = -np.inf
    if strided:
        a = a[:, :, ::2]
    axes = _resolve_axes((0, 2), a)
    cfg = MojaggConfig(threads=3, parallel_threshold=threshold)
    result = _native.nanfuncs.allnan((a,), (axes,), (), cfg)
    np.testing.assert_array_equal(result, np.isnan(a).all(axis=(0, 2)))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
@pytest.mark.parametrize("shape", [(0, 3, 17), (4, 3, 0), (4, 0, 17)])
def test_empty_multi_slices(dtype, shape):
    a = np.empty(shape, dtype=dtype)
    for op, ref in (
        (mojagg.allnan, lambda x: np.isnan(x).all(axis=(0, 2))),
        (mojagg.nansum, lambda x: np.nansum(x, axis=(0, 2))),
    ):
        np.testing.assert_array_equal(op(a, axis=(0, 2)), ref(a))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_extrema_and_arg_extrema_first_occurrence_and_boundaries(dtype):

    floating = np.issubdtype(dtype, np.floating)

    for n in (1, 2, 7, 16, 17, 32, 64, 65, 128, 130):
        # Array with duplicate extrema at index 1 and index n - 1
        a = (np.arange(n) + 10).astype(dtype)
        if n > 1:
            a[1] = 5
            a[-1] = 5
            # nanargmin must pick index 1 (first occurrence)
            assert mojagg.nanargmin(a) == 1
            assert mojagg.nanmin(a) == 5

            a[1] = 1000
            a[-1] = 1000
            # nanargmax must pick index 1 (first occurrence)
            assert mojagg.nanargmax(a) == 1
            assert mojagg.nanmax(a) == 1000

        # Boundary infinities
        if floating:
            # All +inf
            inf_arr = np.full(n, np.inf, dtype=dtype)
            assert mojagg.nanargmin(inf_arr) == 0
            assert mojagg.nanmin(inf_arr) == np.inf

            # All -inf
            ninf_arr = np.full(n, -np.inf, dtype=dtype)
            assert mojagg.nanargmax(ninf_arr) == 0
            assert mojagg.nanmax(ninf_arr) == -np.inf

            # All NaN
            nan_arr = np.full(n, np.nan, dtype=dtype)
            assert np.isnan(mojagg.nanmin(nan_arr))
            assert np.isnan(mojagg.nanmax(nan_arr))
            with pytest.raises(ValueError, match="All-NaN slice"):
                mojagg.nanargmin(nan_arr)
            with pytest.raises(ValueError, match="All-NaN slice"):
                mojagg.nanargmax(nan_arr)
        else:
            # Integer min / max
            info = np.iinfo(dtype)
            min_arr = np.full(n, info.min, dtype=dtype)
            assert mojagg.nanargmin(min_arr) == 0
            assert mojagg.nanmin(min_arr) == info.min

            max_arr = np.full(n, info.max, dtype=dtype)
            assert mojagg.nanargmax(max_arr) == 0
            assert mojagg.nanmax(max_arr) == info.max
