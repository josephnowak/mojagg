"""Grouped NaN-aware count over aligned values and labels."""

from std.math import isnan
from std.sys import size_of
from std.sys.info import simd_width_of

from mojagg.core.vectorize import vectorize_no_evl
from mojagg.drivers.core_batch import adjacent_tiles
from mojagg.drivers.guvectorize import (
    CoreBatch,
    CoreSpec,
    CoreView,
    Dim,
    Flat,
    GUVectorizePlan,
    OutputInit,
)
from mojagg.drivers.output_init import initialize_core
from mojagg.drivers.guvectorize_spec import GUFuncKernel
from mojagg.groupby.group_schedule import GroupSchedule


struct GroupNanCount[value_t: DType, label_t: DType](
    GUFuncKernel,
    ImplicitlyCopyable,
):
    comptime Schedule = GroupSchedule
    comptime Signature = Tuple[
        CoreView[Self.value_t, False, CoreSpec[Flat[Dim[0]]], True],
        CoreView[Self.label_t, False, CoreSpec[Flat[Dim[0]]], True],
        # Counts are int64 whatever the values' dtype (numbagg >= 0.10).
        CoreView[DType.int64, True, CoreSpec[Dim[1]]],
    ]

    @staticmethod
    def output_init(index: Int) -> OutputInit:
        return OutputInit.ZERO

    var counts_address: Int

    def __init__(out self):
        self.counts_address = 0

    @staticmethod
    def workspace_bytes[N: Int](plan: GUVectorizePlan[N]) -> Int:
        comptime width = Self.preferred_batch_multiple()
        comptime if width > 1:
            var groups = plan.operands[2].core_length
            if (
                not plan.operands[0].core_requires_copy
                and not plan.operands[1].core_requires_copy
                and plan.inner_step(1) == 0
                and adjacent_tiles(
                    plan.inner_extent(),
                    width,
                    plan.operands[0].core_step,
                    plan.inner_step(0),
                    plan.inner_step(2),
                    groups,
                )
                > 0
            ):
                return groups * width * size_of[Int64]()
        return 0

    def bind_workspace(mut self, address: Int):
        self.counts_address = address

    @staticmethod
    @always_inline
    def increments[
        width: Int
    ](values: SIMD[Self.value_t, width],) -> SIMD[DType.int64, width]:
        comptime if Self.value_t.is_floating_point():
            return isnan(values).select(
                SIMD[DType.int64, width](0), SIMD[DType.int64, width](1)
            )
        else:
            return SIMD[DType.int64, width](1)

    @always_inline
    def __call__(mut self, tensors: Self.Signature):
        var values, labels, output = tensors
        var source = values.read_ptr()
        var label_ptr = labels.read_ptr()
        var destination = output.write_ptr()
        var label_step = labels.core_step
        comptime width = simd_width_of[Self.value_t]()
        if values.core_step == 1:

            def step[
                lanes: Int
            ](i: Int, _evl: Int) {
                imm source, imm label_ptr, imm destination, imm label_step
            }:
                var increments = SIMD[DType.int64, lanes](1)
                comptime if Self.value_t.is_floating_point():
                    increments = Self.increments[lanes](
                        source.unsafe_load[width=lanes](i)
                    )
                comptime for lane in range(lanes):
                    var label = Int(
                        label_ptr[unsafe_offset=(i + lane) * label_step]
                    )
                    if label >= 0:
                        destination[unsafe_offset=label] += increments[lane]

            vectorize_no_evl[width](values.length, step)
        else:
            var offset = 0
            for i in range(values.length):
                var label = Int(label_ptr[unsafe_offset=i * label_step])
                if label >= 0:
                    var increment = Int64(1)
                    comptime if Self.value_t.is_floating_point():
                        increment = Self.increments[1](
                            source[unsafe_offset=offset]
                        )
                    destination[unsafe_offset=label] += increment
                offset += values.core_step

    @staticmethod
    def preferred_batch_multiple() -> Int:
        return simd_width_of[
            Self.value_t
        ]() if Self.value_t.is_floating_point() else 0

    def run_batch[N: Int](mut self, batch: CoreBatch[Self.Signature, N]) -> Int:
        var values, labels, output = batch.first
        comptime width = simd_width_of[Self.value_t]()
        var groups = output.length
        var consumed = batch.adjacent_tiles(width, values.core_step, groups)
        if consumed == 0 or batch.outer_step[1] != 0:
            return 0
        if groups == 0:
            return consumed
        if self.counts_address == 0:
            return 0
        var source = values.read_ptr()
        var label_ptr = labels.read_ptr()
        var destination = output.write_ptr()
        var counts = Pointer[mut=True, Int64, MutUntrackedOrigin](
            unsafe_from_address=self.counts_address
        )
        for column in range(0, consumed, width):
            # Keep each label's lane counts adjacent while scattering.
            initialize_core[DType.int64, OutputInit.ZERO](
                self.counts_address, groups * width
            )
            var offset = column
            for i in range(values.length):
                var label = Int(label_ptr[unsafe_offset=i * labels.core_step])
                if label >= 0:
                    var increment = Self.increments[width](
                        source.unsafe_load[width=width](offset)
                    )
                    var previous = counts.unsafe_load[width=width](
                        label * width
                    )
                    counts.unsafe_store[width=width](
                        label * width, previous + increment
                    )
                offset += values.core_step
            for label in range(groups):
                var result = counts.unsafe_load[width=width](label * width)
                comptime for lane in range(width):
                    destination[
                        unsafe_offset=(column + lane) * groups + label
                    ] = result[lane]
        return consumed
