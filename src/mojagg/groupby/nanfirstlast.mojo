"""Grouped NaN-aware first and last kernels."""

from std.math import isnan

from mojagg.core.preallocated import Preallocated
from mojagg.drivers.guvectorize import (
    CoreSpec,
    Dim,
    Flat,
    CoreView,
    OutputInit,
)
from mojagg.drivers.guvectorize_spec import GUFuncKernel
from mojagg.groupby.group_schedule import GroupSchedule


struct GroupNanFirstLast[
    value_t: DType,
    label_t: DType,
    backward: Bool,
](GUFuncKernel, ImplicitlyCopyable):
    """Write the nearest valid value from the selected end of each core."""

    comptime Schedule = GroupSchedule
    comptime Signature = Tuple[
        CoreView[Self.value_t, False, CoreSpec[Flat[Dim[0]]], True],
        CoreView[Self.label_t, False, CoreSpec[Flat[Dim[0]]], True],
        CoreView[Self.value_t, True, CoreSpec[Dim[1]]],
    ]

    var seen: Preallocated[DType.bool]

    @staticmethod
    def output_init(index: Int) -> OutputInit:
        return OutputInit.NAN_OR_ZERO

    def __init__(out self):
        self.seen = Preallocated[DType.bool]()

    def __init__(out self, *, copy: Self):
        self.seen = Preallocated[DType.bool](copy=copy.seen)

    @always_inline
    def __call__(mut self, tensors: Self.Signature):
        var values, labels, output = tensors
        var remaining = output.length
        var n = values.length
        if remaining == 0 or n == 0:
            return

        var value_ptr = values.read_ptr()
        var label_ptr = labels.read_ptr()
        var destination = output.write_ptr()
        var seen = self.seen.get_ptr(remaining, False)
        var label_offset = 0
        var label_step = labels.core_step
        comptime if Self.backward:
            label_offset = (n - 1) * label_step
            label_step = -label_step

        for i in range(n):
            var label = Int(label_ptr[unsafe_offset=label_offset])
            label_offset += label_step
            if label < 0 or seen[unsafe_offset=label]:
                continue
            var index = n - 1 - i if Self.backward else i
            var value = value_ptr[unsafe_offset=index * values.core_step]
            comptime if Self.value_t.is_floating_point():
                if isnan(value):
                    continue
            destination[unsafe_offset=label] = value
            seen[unsafe_offset=label] = True
            remaining -= 1
            if remaining == 0:
                return


comptime GroupNanFirst[value_t: DType, label_t: DType] = GroupNanFirstLast[
    value_t, label_t, False
]

comptime GroupNanLast[value_t: DType, label_t: DType] = GroupNanFirstLast[
    value_t, label_t, True
]
