"""Grouped NaN-aware product over aligned values and labels."""

from std.math import isnan
from std.sys.info import simd_width_of

from mojagg.core.vectorize import vectorize_no_evl
from mojagg.drivers.guvectorize import (
    CoreSpec,
    Dim,
    Flat,
    CoreView,
    OutputInit,
)
from mojagg.drivers.guvectorize_spec import GUFuncKernel
from mojagg.groupby.group_schedule import GroupSchedule


@fieldwise_init
struct GroupNanProd[
    value_t: DType,
    label_t: DType,
](GUFuncKernel, ImplicitlyCopyable):
    """Multiply valid values into dense groups, using one as the identity."""

    comptime Schedule = GroupSchedule
    comptime Signature = Tuple[
        CoreView[Self.value_t, False, CoreSpec[Flat[Dim[0]]]],
        CoreView[Self.label_t, False, CoreSpec[Flat[Dim[0]]]],
        CoreView[Self.value_t, True, CoreSpec[Dim[1]]],
    ]

    @staticmethod
    def output_init(index: Int) -> OutputInit:
        return OutputInit.ONE

    @always_inline
    @staticmethod
    def _multiply_lane(
        destination: Pointer[mut=True, Scalar[Self.value_t], _],
        label_value: Scalar[Self.label_t],
        value: Scalar[Self.value_t],
    ):
        var label = Int(label_value)
        comptime identity = Scalar[Self.value_t](1)

        comptime if Self.value_t.is_floating_point():
            destination[unsafe_offset=label] *= isnan(value).select(
                identity, value
            )
        else:
            destination[unsafe_offset=label] *= value

    @always_inline
    def __call__(mut self, tensors: Self.Signature):
        var value_input, label_input, output = tensors
        var values = value_input.read_span()
        var labels = label_input.read_span()
        var destination = output.write_span()
        var destination_ptr = destination.unsafe_ptr()

        comptime width = 2
        var value_ptr = values.unsafe_ptr()
        var label_ptr = labels.unsafe_ptr()

        def step[
            vector_width: Int
        ](i: Int, _evl: Int) {
            imm value_ptr,
            imm label_ptr,
            imm destination_ptr,
        }:
            var value_block = value_ptr.unsafe_load[width=vector_width](i)
            var label_block = label_ptr.unsafe_load[width=vector_width](i)
            comptime for lane in range(vector_width):
                var label = label_block[lane]
                if label < 0:
                    continue
                Self._multiply_lane(
                    destination_ptr,
                    label,
                    value_block[lane],
                )

        vectorize_no_evl[width, unroll_factor=8](len(values), step)
