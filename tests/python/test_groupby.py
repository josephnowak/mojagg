from __future__ import annotations

from math import prod

import numpy as np
import pytest

import mojagg


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
@pytest.mark.parametrize("n", [0, 1, 3, 7, 16, 31, 32, 33, 65])
def test_group_nansum_dense_labels(dtype, n):
    values = np.arange(n, dtype=dtype)
    labels = (np.arange(n, dtype=np.int64) % 3).astype(np.int32)
    if np.issubdtype(dtype, np.floating) and n:
        values[::5] = np.nan

    expected = np.zeros(3, dtype=dtype)
    if np.issubdtype(dtype, np.floating):
        np.add.at(expected, labels, np.nan_to_num(values, nan=0))
    else:
        np.add.at(expected, labels, values)

    np.testing.assert_equal(mojagg.group_nansum(values, labels, num_labels=3), expected)


@pytest.mark.parametrize(
    "function_name",
    [
        "group_nansum",
        "group_nanprod",
        "group_nancount",
        "group_nansum_of_squares",
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
@pytest.mark.parametrize("label_dtype", [np.int32, np.int64])
def test_group_identity_and_count_parity(function_name, dtype, label_dtype):
    import numbagg

    values = np.array([1, 2, -3, 4, 5, 6], dtype=dtype)
    if np.issubdtype(dtype, np.floating):
        values[[1, 4]] = np.nan
    labels = np.array([0, 0, 1, -1, 2, 1], dtype=label_dtype)
    function = getattr(mojagg, function_name)

    actual = function(values, labels, num_labels=4)
    registered = mojagg.is_registered()
    mojagg.unregister()
    try:
        expected = getattr(numbagg, function_name)(values, labels, num_labels=4)
    finally:
        if registered:
            mojagg.register()

    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize(
    "function_name",
    [
        "group_nansum",
        "group_nanprod",
        "group_nancount",
        "group_nansum_of_squares",
    ],
)
def test_group_identity_and_count_empty_groups(function_name):
    import numbagg

    values = np.array([np.nan, np.nan], dtype=np.float64)
    labels = np.array([0, 1], dtype=np.int32)
    function = getattr(mojagg, function_name)

    actual = function(values, labels, num_labels=4)
    registered = mojagg.is_registered()
    mojagg.unregister()
    try:
        expected = getattr(numbagg, function_name)(values, labels, num_labels=4)
    finally:
        if registered:
            mojagg.register()

    np.testing.assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize(
    "function_name",
    [
        "group_nansum",
        "group_nanprod",
        "group_nancount",
        "group_nansum_of_squares",
    ],
)
def test_group_identity_and_count_axis_strided_parity(function_name):
    import numbagg

    values = np.arange(2 * 3 * 8, dtype=np.float64).reshape(2, 3, 8)
    values[0, 1, 3] = np.nan
    labels = np.array([0, 1, 2, 0, 1, 2, 0, 1], dtype=np.int64)
    function = getattr(mojagg, function_name)
    strided_values = values[..., ::-1]
    strided_labels = labels[::-1]

    actual = function(
        strided_values,
        strided_labels,
        axis=-1,
        num_labels=4,
    )
    registered = mojagg.is_registered()
    mojagg.unregister()
    try:
        expected = getattr(numbagg, function_name)(
            strided_values,
            strided_labels,
            axis=-1,
            num_labels=4,
        )
    finally:
        if registered:
            mojagg.register()

    np.testing.assert_allclose(actual, expected, equal_nan=True)


def test_group_nansum_axis():
    values = np.arange(48.0).reshape(2, 3, 8)
    values[0, 1, 3] = np.nan
    labels = np.array([0, 1, 2, 0, 1, 2, 0, 1], dtype=np.int32)

    grouped = mojagg.group_nansum(values, labels, axis=-1)
    expected = np.stack(
        [
            np.nansum(values[..., 0::3], axis=-1),
            np.nansum(values[..., 1::3], axis=-1),
            np.nansum(values[..., 2::3], axis=-1),
        ],
        axis=-1,
    )
    np.testing.assert_allclose(grouped, expected, equal_nan=True)


@pytest.mark.parametrize("shape", [(2, 4, 3), (3, 4, 3)])
def test_group_nansum_reversed_axis_order(shape):
    import numbagg

    values = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    values[0, 1, 0] = np.nan
    labels = (np.arange(shape[2] * shape[0]) % 4).reshape(shape[2], shape[0])
    kwargs = {"axis": (2, 0), "num_labels": 4}
    actual = mojagg.group_nansum(values, labels, **kwargs)
    registered = mojagg.is_registered()
    mojagg.unregister()
    try:
        expected = numbagg.group_nansum(values, labels, **kwargs)
    finally:
        if registered:
            mojagg.register()

    assert actual.shape == expected.shape == (shape[1], 4)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def test_group_nansum_multiaxis_and_strided():
    values = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4)
    labels = np.array([[0, 1, 0], [1, 0, 1]], dtype=np.int64)
    expected = np.zeros((4, 2), dtype=np.float64)
    for i in range(2):
        for j in range(3):
            expected[:, labels[i, j]] += values[i, j, :]

    result = mojagg.group_nansum(values, labels, axis=(0, 1))
    np.testing.assert_equal(result, expected)

    strided_values = values[:, :, ::-1]
    strided_labels = np.array([0, 1, 0, 1], dtype=np.int32)
    expected_strided = np.stack(
        [
            np.nansum(strided_values[..., 0::2], axis=-1),
            np.nansum(strided_values[..., 1::2], axis=-1),
        ],
        axis=-1,
    )
    np.testing.assert_allclose(
        mojagg.group_nansum(strided_values, strided_labels, axis=-1),
        expected_strided,
        equal_nan=True,
    )


def test_group_nansum_accepts_integer_label_widths():
    values = np.ones(4, dtype=np.float64)
    labels = np.array([0, 1, 2, 3], dtype=np.int16)
    np.testing.assert_allclose(mojagg.group_nansum(values, labels), values)


def test_group_nansum_skips_negative_labels():
    values = np.ones(3)
    labels = np.array([0, -1, 2])
    np.testing.assert_equal(
        mojagg.group_nansum(values, labels),
        np.array([1.0, 0.0, 1.0]),
    )


def test_group_nansum_rejects_undersized_output():
    with pytest.raises(
        ValueError, match=r"num_labels \(3\) must be greater than the largest label \(3\)"
    ):
        mojagg.group_nansum(np.ones(2), np.array([0, 3]), num_labels=3)


def test_group_nansum_empty_labels():
    result = mojagg.group_nansum(np.empty(0), np.empty(0, dtype=np.int64))
    assert result.shape == (0,)


def test_group_nansum_empty_outer_axis_preserves_group_count():
    result = mojagg.group_nansum(np.empty((0, 3)), np.array([0, 2, 1]), axis=-1)
    assert result.shape == (0, 3)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("label_dtype", [np.int32, np.int64])
def test_group_nansum_repeated_labels_parity(dtype, label_dtype):
    import numbagg

    values = np.arange(130, dtype=dtype).reshape(2, 65)[:, ::-1]
    values[:, ::7] = np.nan
    labels = (np.arange(65) % 3).astype(label_dtype)
    actual = mojagg.group_nansum(values, labels, axis=-1, num_labels=5)
    registered = mojagg.is_registered()
    mojagg.unregister()
    try:
        expected = numbagg.group_nansum(values, labels, axis=-1, num_labels=5)
    finally:
        if registered:
            mojagg.register()
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, equal_nan=True)


GROUPED_REST_FUNCTIONS = [
    "group_nanmean",
    "group_nanmin",
    "group_nanmax",
    "group_nanargmin",
    "group_nanargmax",
    "group_nanfirst",
    "group_nanlast",
    "group_nanany",
    "group_nanall",
    "group_nanvar",
    "group_nanstd",
]

GROUPED_BOOL_FUNCTIONS = [
    "group_nansum",
    "group_nanprod",
    "group_nancount",
    "group_nansum_of_squares",
    "group_nanmean",
    "group_nanmin",
    "group_nanmax",
    "group_nanargmin",
    "group_nanargmax",
    "group_nanfirst",
    "group_nanlast",
    "group_nanany",
    "group_nanall",
]

GROUPED_BOOL_UNSUPPORTED_FUNCTIONS = [
    "group_nanvar",
    "group_nanstd",
]


def _numbagg_group_result(function_name, values, labels, **kwargs):
    import numbagg

    registered = mojagg.is_registered()
    mojagg.unregister()
    try:
        return getattr(numbagg, function_name)(values, labels, **kwargs)
    finally:
        if registered:
            mojagg.register()


@pytest.mark.parametrize("function_name", GROUPED_REST_FUNCTIONS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
@pytest.mark.parametrize("label_dtype", [np.int32, np.int64])
def test_group_remaining_functions_parity(function_name, dtype, label_dtype):
    if np.issubdtype(dtype, np.floating):
        values = np.array([3, np.nan, -2, 4, np.nan, 1], dtype=dtype)
    else:
        values = np.array([3, 2, -2, 4, 5, 1], dtype=dtype)
    labels = np.array([0, 0, 1, -1, 2, 1], dtype=label_dtype)
    # Numbagg's NaN-to-integer sentinel for unseen groups is
    # platform-dependent. Keep every integer group populated for parity.
    num_labels = 3 if np.issubdtype(dtype, np.integer) else 4
    kwargs = {"num_labels": num_labels}
    if function_name in {"group_nanvar", "group_nanstd"}:
        kwargs["ddof"] = 1

    actual = getattr(mojagg, function_name)(values, labels, **kwargs)
    expected = _numbagg_group_result(function_name, values, labels, **kwargs)

    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize("function_name", [fn.__name__ for fn in mojagg.GROUPED_FUNCS])
@pytest.mark.parametrize("dtype", [np.uint32, np.uint64])
def test_group_wide_unsigned_parity(function_name, dtype):
    # Cross the signed boundary, but keep the extrema exactly representable in
    # float64 since numbagg tracks integer extrema in floating-point storage.
    high = 1 << (np.iinfo(dtype).bits - 1)
    values = np.array([high + 4096, 4096, high, high - 4096, high * 2 - 4096, 8192], dtype=dtype)
    labels = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
    actual = getattr(mojagg, function_name)(values, labels)
    expected = _numbagg_group_result(function_name, values, labels)

    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def test_group_uint64_preserves_bits_above_float64_precision():
    high = 1 << 63
    maximum = (1 << 64) - 1
    values = np.array([high, high + 1, maximum, 2, maximum], dtype=np.uint64)
    labels = np.array([0, 0, 1, 1, 2], dtype=np.int64)
    for function, expected in (
        (mojagg.group_nansum, [1, 1, maximum]),
        (mojagg.group_nanmin, [high, 2, maximum]),
        (mojagg.group_nanmax, [high + 1, maximum, maximum]),
    ):
        np.testing.assert_array_equal(function(values, labels), np.array(expected, dtype=np.uint64))
    # Positions are int64 whatever the values' dtype.
    np.testing.assert_array_equal(
        mojagg.group_nanargmax(values, labels), np.array([1, 2, 4], dtype=np.int64)
    )


@pytest.mark.parametrize(
    ("name", "reduce"),
    [
        ("group_nansum", sum),
        ("group_nansum_of_squares", lambda xs: sum(x * x for x in xs)),
        ("group_nanprod", prod),
        ("group_nancount", len),
        ("group_nanfirst", lambda xs: xs[0] if xs else 0),
        ("group_nanlast", lambda xs: xs[-1] if xs else 0),
        ("group_nanany", any),
        ("group_nanall", all),
    ],
)
@pytest.mark.parametrize("dtype", [np.uint32, np.uint64])
@pytest.mark.parametrize("label_dtype", [np.int32, np.int64])
@pytest.mark.parametrize("layout", ["contiguous", "interleaved", "reversed", "broadcast", "empty"])
def test_group_unsigned_shared_kernels(name, reduce, dtype, label_dtype, layout):
    high = 1 << (np.iinfo(dtype).bits - 1)
    maximum = high * 2 - 1
    labels = np.array([0, 0, 1, -1, 1, 2, 2, 3, 4], dtype=label_dtype)
    row = np.array([high - 1, high - 3, maximum, 23, 3, 0, high, 0, high + 1], dtype=dtype)
    values = np.tile(row, (32, 1))
    if layout == "interleaved":
        values = np.asfortranarray(values)
    elif layout == "reversed":
        values = values[::-2, ::-1]
        labels = labels[::-1]
    elif layout == "broadcast":
        values = np.broadcast_to(values[:, :1], values.shape)
    elif layout == "empty":
        values = values[:, :0]
        labels = labels[:0]

    num_labels = 6
    # Sums accumulate in uint64 and counts are int64 (numbagg >= 0.10); the
    # other operations keep the values' dtype.
    if name in {"group_nansum", "group_nansum_of_squares", "group_nanprod"}:
        result_dtype = np.dtype(np.uint64)
    elif name == "group_nancount":
        result_dtype = np.dtype(np.int64)
    else:
        result_dtype = np.dtype(dtype)
    mask = (1 << (result_dtype.itemsize * 8)) - 1
    expected = np.array(
        [
            [reduce([int(x) for x in row[labels == g]]) & mask for g in range(num_labels)]
            for row in values
        ],
        dtype=result_dtype,
    )
    with mojagg.config(threads=2, parallel_threshold=1, parallel_min_groups=1):
        actual = getattr(mojagg, name)(values, labels, axis=-1, num_labels=num_labels)

    assert actual.dtype == expected.dtype
    assert actual.flags.owndata
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [np.uint32, np.uint64])
def test_group_unsigned_native_rejects_non_native_byte_order(dtype):
    from mojagg import _native

    values = np.array([1, 2], dtype=np.dtype(dtype).newbyteorder("S"))
    labels = np.array([0, 1], dtype=np.int32)
    with pytest.raises(Exception, match=f"expected native-endian dtype {values.dtype.name}"):
        _native.groupby.group_nanfirst((values, labels), ((0,), (0,)), (2, 1), mojagg.get_config())


@pytest.mark.parametrize("function_name", GROUPED_REST_FUNCTIONS)
def test_group_remaining_functions_axis_and_empty_groups(function_name):
    values = np.array(
        [[3.0, np.nan, -2.0, 4.0], [5.0, 1.0, np.nan, -6.0]],
        dtype=np.float64,
    )
    labels = np.array([0, 1, 0, 2], dtype=np.int64)
    kwargs = {"axis": -1, "num_labels": 4}
    if function_name in {"group_nanvar", "group_nanstd"}:
        kwargs["ddof"] = 1

    actual = getattr(mojagg, function_name)(values, labels, **kwargs)
    expected = _numbagg_group_result(function_name, values, labels, **kwargs)

    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize("function_name", GROUPED_REST_FUNCTIONS)
def test_group_remaining_functions_empty_input(function_name):
    values = np.empty(0, dtype=np.float64)
    labels = np.empty(0, dtype=np.int32)
    kwargs = {"num_labels": 3}
    if function_name in {"group_nanvar", "group_nanstd"}:
        kwargs["ddof"] = 1

    actual = getattr(mojagg, function_name)(values, labels, **kwargs)
    expected = _numbagg_group_result(function_name, values, labels, **kwargs)

    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize("function_name", GROUPED_REST_FUNCTIONS)
def test_group_remaining_functions_multiaxis_parity(function_name):
    values = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4)
    values[0, 0, 1] = np.nan
    values[1, 2, 3] = np.nan
    labels = (np.arange(3 * 4, dtype=np.int64).reshape(3, 4) % 3).copy()
    labels[0, 2] = -1
    kwargs = {"axis": (1, 2), "num_labels": 4}
    if function_name in {"group_nanvar", "group_nanstd"}:
        kwargs["ddof"] = 0

    actual = getattr(mojagg, function_name)(values, labels, **kwargs)
    expected = _numbagg_group_result(function_name, values, labels, **kwargs)

    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize("function_name", GROUPED_BOOL_FUNCTIONS)
def test_group_boolean_input_parity(function_name):
    values = np.array([True, False, True, False, True], dtype=np.bool_)
    # numbagg leaves empty integer-group outputs undefined; keep every
    # non-negative group populated so the parity comparison is deterministic.
    labels = np.array([0, 1, -1, 2, 3], dtype=np.int32)

    actual = getattr(mojagg, function_name)(values, labels, num_labels=4)
    expected = _numbagg_group_result(
        function_name,
        values,
        labels,
        num_labels=4,
    )

    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize("function_name", GROUPED_BOOL_UNSUPPORTED_FUNCTIONS)
def test_group_boolean_input_rejected_for_float_only_functions(function_name):
    values = np.array([True, False], dtype=np.bool_)
    labels = np.array([0, 1], dtype=np.int32)

    with pytest.raises(TypeError, match="does not support boolean input"):
        getattr(mojagg, function_name)(values, labels, num_labels=2)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_group_nanmean_integer_input_matches_numbagg(dtype):
    values = np.array([3, 2, -2, 5, 1], dtype=dtype)
    labels = np.array([0, 0, 1, 1, 2], dtype=np.int32)

    actual = mojagg.group_nanmean(values, labels, num_labels=4)
    expected = _numbagg_group_result("group_nanmean", values, labels, num_labels=4)

    # numbagg reduces integer means as float64, NaN for an empty group.
    assert actual.dtype == expected.dtype == np.float64
    np.testing.assert_array_equal(actual, np.array([2.5, 1.5, 1.0, np.nan]))
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "function_name",
    [
        "group_nanmin",
        "group_nanmax",
        "group_nanargmin",
        "group_nanargmax",
    ],
)
def test_group_extrema_ties_and_all_nan_parity(function_name):
    values = np.array([5.0, 5.0, np.nan, -1.0, np.nan, 2.0])
    labels = np.array([0, 0, 1, 1, 2, 3], dtype=np.int64)

    actual = getattr(mojagg, function_name)(values, labels, num_labels=4)
    expected = _numbagg_group_result(
        function_name,
        values,
        labels,
        num_labels=4,
    )

    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize("function_name", ["group_nanargmin", "group_nanargmax"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_group_arg_extrema_nan_and_infinity_parity(function_name, dtype):
    values = np.array(
        [np.nan, np.inf, -np.inf, np.inf, -np.inf, 3.0, np.nan],
        dtype=dtype,
    )
    labels = np.array([0, 0, 0, 1, 1, 1, 2], dtype=np.int32)

    actual = getattr(mojagg, function_name)(values, labels, num_labels=3)
    expected = _numbagg_group_result(
        function_name,
        values,
        labels,
        num_labels=3,
    )

    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize("function_name", ["group_nanfirst", "group_nanlast"])
def test_group_first_last_skip_nan_and_negative_labels(function_name):
    values = np.array([np.nan, 4.0, 2.0, np.nan, 7.0])
    labels = np.array([0, 0, 0, -1, 2], dtype=np.int32)

    actual = getattr(mojagg, function_name)(values, labels, num_labels=4)
    expected = _numbagg_group_result(
        function_name,
        values,
        labels,
        num_labels=4,
    )

    np.testing.assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize("function_name", ["group_nanfirst", "group_nanlast"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_group_first_last_strided_cores(function_name, dtype):
    values = np.arange(6 * 5 * 4, dtype=dtype).reshape(6, 5, 4)
    values[0, :, :] = np.nan
    values[2, ::2, -1] = np.nan
    labels = np.array([0, 1, 0, -1, 2, 1], dtype=np.int32)
    cases = (
        (values, labels, 0, 3),
        (values[::-1, :, ::2], labels[::-1], 0, 4),
        (values, np.broadcast_to(labels[:, None], (6, 4)), (0, 2), 4),
    )
    with mojagg.config(threads=3, parallel_threshold=1, parallel_min_groups=2):
        for array, groups, axis, num_labels in cases:
            actual = getattr(mojagg, function_name)(array, groups, axis=axis, num_labels=num_labels)
            expected = _numbagg_group_result(
                function_name, array, groups, axis=axis, num_labels=num_labels
            )
            assert actual.shape == expected.shape
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("function_name", ["group_nanany", "group_nanall"])
def test_group_any_all_nan_and_empty_group_parity(function_name):
    values = np.array([np.nan, 0.0, 1.0, np.nan])
    labels = np.array([0, 1, 1, 2], dtype=np.int64)

    actual = getattr(mojagg, function_name)(values, labels, num_labels=4)
    expected = _numbagg_group_result(
        function_name,
        values,
        labels,
        num_labels=4,
    )

    np.testing.assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize("name", ["group_nanany", "group_nanall", "group_nancount"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("columns", [19, 24])
def test_group_interleaved_shared_labels(name, dtype, columns):
    values = np.ones((2, 35, columns), dtype=dtype)
    label_storage = np.repeat(np.arange(35, dtype=np.int32) % 4, 2)
    labels = label_storage[::2]
    labels[3::7] = -1
    values[:, :, 0] = np.nan
    values[0, ::5, 1::3] = -0.0
    values[1, 2::6, 2::3] = np.nan
    values[0, -1, 1] = -np.inf
    with mojagg.config(threads=3, parallel_threshold=1, parallel_min_groups=2):
        cases = (
            (values, labels, 4),  # All groups can resolve in some columns.
            (values[:, ::-1], labels[::-1], 6),  # Signed steps and empty groups.
            (values[:, :, ::-2], labels, 6),  # No interleaved fast path.
            (values[:, :0], labels[:0], 4),
            (values, np.broadcast_to(labels[1], labels.shape), 4),
            (values, np.broadcast_to(labels[3], labels.shape), 0),
        )
        for array, groups, num_labels in cases:
            kwargs = {"axis": 1, "num_labels": num_labels}
            actual = getattr(mojagg, name)(array, groups, **kwargs)
            expected = _numbagg_group_result(name, array, groups, **kwargs)
            assert actual.shape == expected.shape
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("ddof", [0, 1, np.int32(2), 4])
@pytest.mark.parametrize("function_name", ["group_nanvar", "group_nanstd"])
def test_group_variance_ddof_boundaries_parity(function_name, ddof):
    values = np.array([1.0, 3.0, np.nan, 8.0, 10.0])
    labels = np.array([0, 0, 1, 1, 2], dtype=np.int32)

    actual = getattr(mojagg, function_name)(
        values,
        labels,
        ddof=ddof,
        num_labels=4,
    )
    expected = _numbagg_group_result(
        function_name,
        values,
        labels,
        ddof=ddof,
        num_labels=4,
    )

    np.testing.assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize("ddof", [1.5, 1.0, "1"])
@pytest.mark.parametrize("function_name", ["group_nanvar", "group_nanstd"])
def test_group_variance_rejects_non_integer_ddof(function_name, ddof):
    values = np.array([1.0, 3.0])
    labels = np.array([0, 0], dtype=np.int32)
    with pytest.raises(TypeError):
        _numbagg_group_result(function_name, values, labels, ddof=ddof)
    with pytest.raises(TypeError, match=f"{function_name}: ddof must be an integer"):
        getattr(mojagg, function_name)(values, labels, ddof=ddof)
