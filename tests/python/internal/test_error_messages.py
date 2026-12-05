import numpy as np
import pytest

import mojagg


@pytest.mark.parametrize(
    ("operation", "args", "kwargs", "error", "message"),
    [
        (
            mojagg.nansum,
            (["x"],),
            {},
            TypeError,
            "nansum does not support dtype <U1; supported: "
            "['float32', 'float64', 'int32', 'int64']",
        ),
        (
            mojagg.move_sum,
            (["x"],),
            {"window": 1},
            TypeError,
            "move_sum does not support dtype <U1; supported: float64, float32",
        ),
        (
            mojagg.group_nansum,
            (["x"], [0]),
            {},
            TypeError,
            "group_nansum does not support dtype <U1; supported: "
            "float64, float32, int64, int32, uint64, uint32",
        ),
        (
            mojagg.nansum,
            ([1],),
            {"axis": 2},
            np.exceptions.AxisError,
            "axis 2 is out of bounds for array of dimension 1",
        ),
        (
            mojagg.group_nansum,
            ([[1, 2]], [0]),
            {"axis": -1},
            ValueError,
            "values must have same shape along axis as labels: (2,) vs (1,)",
        ),
        (
            mojagg.group_nansum,
            ([1, 2], [0, 1]),
            {"num_labels": 1},
            ValueError,
            "num_labels must be greater than the maximum label",
        ),
    ],
)
def test_public_validation_messages(operation, args, kwargs, error, message):
    with pytest.raises(error) as caught:
        operation(*args, **kwargs)
    assert caught.type is error
    assert str(caught.value) == message
