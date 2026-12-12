"""Grouped NaN-aware argmin and argmax kernels."""

from std.collections import Span
from std.math import isnan

from mojagg.core.numeric import (
    load_block_or_identity,
    neg_inf_or_min,
    pos_inf_or_max,
)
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


struct GroupNanArgMinMax[
    value_t: DType,
    label_t: DType,
    is_max: Bool,
](GUFuncKernel, ImplicitlyCopyable):
    """Track the best value and its local flattened index per group."""

    comptime Schedule = GroupSchedule
    comptime Signature = Tuple[
        CoreView[Self.value_t, False, CoreSpec[Flat[Dim[0]]]],
        CoreView[Self.label_t, False, CoreSpec[Flat[Dim[0]]]],
        # Positions are int64, -1 for a group with no value (numbagg >= 0.10).
        CoreView[DType.int64, True, CoreSpec[Dim[1]]],
    ]

    @staticmethod
    def output_init(index: Int) -> OutputInit:
        return OutputInit.NAN_OR_NEG_ONE

    var preallocated: Preallocated[Self.value_t]

    def __init__(out self):
        self.preallocated = Preallocated[Self.value_t]()

    def __init__(out self, *, copy: Self):
        self.preallocated = Preallocated[Self.value_t]()

    @always_inline
    @staticmethod
    def _identity() -> Scalar[Self.value_t]:
        comptime if Self.value_t == DType.bool:
            return Scalar[Self.value_t](False if Self.is_max else True)
        else:
            return neg_inf_or_min[
                Self.value_t
            ]() if Self.is_max else pos_inf_or_max[Self.value_t]()

    @always_inline
    def get_best_ptr(
        mut self,
        destination: Span[mut=True, Int64, _],
    ) -> Pointer[mut=True, Scalar[Self.value_t], MutUntrackedOrigin]:
        return self.preallocated.get_ptr(len(destination), Self._identity())

    @always_inline
    @staticmethod
    def _update_lane(
        destination: Pointer[mut=True, Int64, _],
        best_values: Pointer[mut=True, Scalar[Self.value_t], _],
        label_value: Scalar[Self.label_t],
        value: Scalar[Self.value_t],
        flat_index: Int,
    ):
        var label = Int(label_value)
        var current = best_values[unsafe_offset=label]

        var should_update: Bool
        comptime if Self.is_max:
            should_update = value >= current
        else:
            should_update = value <= current

        if should_update:
            destination[unsafe_offset=label] = Int64(flat_index)
            best_values[unsafe_offset=label] = value

    @always_inline
    def __call__(mut self, tensors: Self.Signature):
        var value_input, label_input, output = tensors
        var values = value_input.read_span()
        var labels = label_input.read_span()
        var destination = output.write_span()
        var best_ptr = self.get_best_ptr(destination)

        comptime width = 2
        var value_ptr = values.unsafe_ptr()
        var label_ptr = labels.unsafe_ptr()
        var destination_ptr = destination.unsafe_ptr()

        def step[
            vector_width: Int
        ](i: Int, evl: Int) {
            imm value_ptr,
            imm label_ptr,
            imm destination_ptr,
            imm best_ptr,
        }:
            var value_block = load_block_or_identity[Self.value_t, width](
                value_ptr, i, evl, Scalar[Self.value_t](0)
            )
            var label_block = load_block_or_identity[Self.label_t, width](
                label_ptr, i, evl, Scalar[Self.label_t](-1)
            )
            comptime for lane in range(width - 1, -1, -1):
                var label = label_block[lane]
                if label < 0:
                    continue
                Self._update_lane(
                    destination_ptr,
                    best_ptr,
                    label,
                    value_block[lane],
                    i + lane,
                )

        var n = len(values)
        var tail = n % width
        var tail_start = n - tail

        if tail > 0:
            step[width](tail_start, tail)

        for i in range(tail_start - width, -1, -width):
            step[width](i, width)
