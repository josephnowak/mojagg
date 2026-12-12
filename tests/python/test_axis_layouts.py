from __future__ import annotations

import numpy as np
import pytest

import mojagg


@pytest.mark.parametrize("shape", [(3, 5), (2, 3, 5)])
def test_reductions_on_fortran_arrays(shape):
    import numbagg

    values = np.arange(np.prod(shape), dtype=np.float64).reshape(shape).copy(order="F")
    values.ravel(order="F")[::5] = np.nan
    registered = mojagg.is_registered()
    mojagg.unregister()
    try:
        for axis in range(values.ndim):
            for name in ("nansum", "nancount", "nanmean", "anynan", "allnan"):
                actual = getattr(mojagg, name)(values, axis=axis)
                expected = getattr(numbagg, name)(values, axis=axis)
                assert actual.dtype == expected.dtype
                assert actual.shape == expected.shape
                np.testing.assert_array_equal(actual, expected)
    finally:
        if registered:
            mojagg.register()


def test_matrix_places_selected_core_at_the_end():
    values = np.arange(2 * 4 * 3, dtype=np.float64).reshape(2, 4, 3)

    actual = mojagg.nancovmatrix(values, axis=(0, 2))
    moved = np.moveaxis(values, (0, 2), (-2, -1))
    expected = np.stack(
        [np.cov(moved[outer], rowvar=True, ddof=1) for outer in range(4)],
        axis=0,
    )

    np.testing.assert_allclose(actual, expected, equal_nan=True)
    assert actual.shape == (4, 2, 2)


def test_fill_rejects_multiple_selected_axes():
    # numbagg >= 0.10 fills along exactly one axis.
    values = np.zeros((2, 2, 4))
    with pytest.raises(ValueError, match="exactly one axis can be passed to ffill"):
        mojagg.ffill(values, axis=(0, 2))
