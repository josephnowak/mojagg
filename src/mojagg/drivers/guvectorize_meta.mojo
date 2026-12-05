"""Runtime inputs to signature planning, independent of operand dtype."""

from mojagg.drivers.guvectorize_layout import DimArray
from mojagg.drivers.guvectorize_spec import AxisSpec, BoolArray


@fieldwise_init
struct OperandMeta(Copyable):
    var shape: DimArray
    var stride: DimArray
    var ndim: Int
    var address: Int
    var bound: Bool
    var axes: AxisSpec

    @staticmethod
    def empty() -> Self:
        return Self(
            DimArray(fill=0), DimArray(fill=0), 0, 0, False, AxisSpec.empty()
        )


@fieldwise_init
struct OperandSpec(Copyable):
    var is_output: Bool
    var accepts_strided_core: Bool
    var core_rank: Int
    var core_values: DimArray
    var core_fixed: BoolArray
    var flat: Bool

    @staticmethod
    def empty() -> Self:
        return Self(
            False, False, 0, DimArray(fill=0), BoolArray(fill=False), False
        )


def contiguous_strides(shape: DimArray, ndim: Int) -> DimArray:
    var stride = DimArray(fill=0)
    var step = 1
    for axis in range(ndim - 1, -1, -1):
        stride[axis] = step
        step *= shape[axis]
    return stride^


def element_count(shape: DimArray, ndim: Int) -> Int:
    var total = 1
    for axis in range(ndim):
        total *= shape[axis]
    return total
