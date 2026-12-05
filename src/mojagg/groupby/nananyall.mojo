"""Grouped NaN-aware boolean reductions."""

from std.math import isnan
from std.sys.info import simd_width_of

from mojagg.core.vectorize import vectorize_no_evl
from mojagg.drivers.guvectorize import (
    CoreBatch,
    CoreSpec,
    Dim,
    Flat,
    CoreView,
    OutputInit,
)
from mojagg.drivers.guvectorize_spec import GUFuncKernel
from mojagg.groupby.group_schedule import GroupSchedule


@fieldwise_init
struct GroupNanAnyAll[
    value_t: DType,
    label_t: DType,
    is_all: Bool,
](GUFuncKernel, ImplicitlyCopyable):
    """Write the absorbing truth value only for decisive observations."""

    comptime Schedule = GroupSchedule
    comptime Signature = Tuple[
        CoreView[Self.value_t, False, CoreSpec[Flat[Dim[0]]], True],
        CoreView[Self.label_t, False, CoreSpec[Flat[Dim[0]]], True],
        CoreView[Self.value_t, True, CoreSpec[Dim[1]]],
    ]
    comptime result = Scalar[Self.value_t](0 if Self.is_all else 1)

    @staticmethod
    def output_init(index: Int) -> OutputInit:
        return OutputInit.ONE if Self.is_all else OutputInit.ZERO

    @staticmethod
    @always_inline
    def decisive[
        width: Int
    ](values: SIMD[Self.value_t, width],) -> SIMD[DType.bool, width]:
        var zero = values.eq(SIMD[Self.value_t, width](0))
        comptime if Self.is_all:
            return zero
        elif Self.value_t.is_floating_point():
            return ~(zero | isnan(values))
        else:
            return ~zero

    @always_inline
    def __call__(mut self, tensors: Self.Signature):
        var values, labels, output = tensors
        var source = values.read_ptr()
        var label_ptr = labels.read_ptr()
        var destination = output.write_ptr()
        var label_step = labels.core_step
        comptime if not Self.is_all:
            var remaining = output.length
            if remaining == 0:
                return
            for i in range(values.length):
                var label = Int(label_ptr[unsafe_offset=i * label_step])
                if label < 0 or destination[unsafe_offset=label] != 0:
                    continue
                if Self.decisive[1](source[unsafe_offset=i * values.core_step]):
                    destination[unsafe_offset=label] = Self.result
                    remaining -= 1
                    if remaining == 0:
                        return
            return

        if values.core_step == 1:
            comptime width = simd_width_of[Self.value_t]()

            def step[
                lanes: Int
            ](i: Int, _evl: Int) {
                imm source, imm label_ptr, imm destination, imm label_step
            }:
                var hits = Self.decisive[lanes](
                    source.unsafe_load[width=lanes](i)
                )
                if not hits.reduce_or():
                    return
                comptime for lane in range(lanes):
                    if hits[lane]:
                        var label = Int(
                            label_ptr[unsafe_offset=(i + lane) * label_step]
                        )
                        if label >= 0:
                            destination[unsafe_offset=label] = Self.result

            vectorize_no_evl[width](values.length, step)
        else:
            var offset = 0
            for i in range(values.length):
                if Self.decisive[1](source[unsafe_offset=offset]):
                    var label = Int(label_ptr[unsafe_offset=i * label_step])
                    if label >= 0:
                        destination[unsafe_offset=label] = Self.result
                offset += values.core_step

    @staticmethod
    def preferred_batch_multiple() -> Int:
        return simd_width_of[Self.value_t]()

    def run_batch[N: Int](mut self, batch: CoreBatch[Self.Signature, N]) -> Int:
        var values, labels, output = batch.first
        comptime width = simd_width_of[Self.value_t]()
        var consumed = batch.adjacent_tiles(
            width, values.core_step, output.length
        )
        if consumed == 0 or batch.outer_step[1] != 0:
            return 0
        var source = values.read_ptr()
        var label_ptr = labels.read_ptr()
        var destination = output.write_ptr()
        if output.length == 0:
            return consumed
        for column in range(0, consumed, width):
            var remaining = output.length * width
            var offset = column
            for i in range(values.length):
                var hits = Self.decisive[width](
                    source.unsafe_load[width=width](offset)
                )
                if hits.reduce_or():
                    var label = Int(
                        label_ptr[unsafe_offset=i * labels.core_step]
                    )
                    if label >= 0:
                        comptime for lane in range(width):
                            if hits[lane]:
                                var index = (
                                    column + lane
                                ) * output.length + label
                                comptime if not Self.is_all:
                                    if destination[unsafe_offset=index] != 0:
                                        continue
                                    remaining -= 1
                                destination[unsafe_offset=index] = Self.result
                        comptime if not Self.is_all:
                            if remaining == 0:
                                break
                offset += values.core_step
        return consumed
