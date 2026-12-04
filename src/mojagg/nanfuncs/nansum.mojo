"""NaN-aware sum and shared sum/count accumulators for ``guvectorize``."""

from std.algorithm import vectorize
from std.collections import Array
from std.math import isnan
from std.sys.info import simd_width_of

from mojagg.core.numeric import load_block_or_identity, nan_or_zero
from mojagg.drivers.guvectorize import (
    CoreBatch,
    CoreSpec,
    Dim,
    Flat,
    CoreView,
    GUFuncKernel,
)

comptime SumInput[dtype: DType] = CoreView[
    dtype, False, CoreSpec[Flat[Dim[0]]], True
]
comptime SumOutput[dtype: DType] = CoreView[dtype, True, CoreSpec[]]


@always_inline
def nan_sum_powered_block[
    dtype: DType,
    power: Int,
    width: Int,
](values: SIMD[dtype, width]) -> SIMD[dtype, width]:
    """Raise a full SIMD block to a non-negative compile-time power."""

    comptime if power == 0:
        return SIMD[dtype, width](1)
    elif power == 1:
        return values
    else:
        var result = values
        comptime for _ in range(power - 1):
            result *= values
        return result


@always_inline
def _accumulate_block[
    dtype: DType,
    width: Int,
    power: Int,
    count_valid: Bool,
](
    values: SIMD[dtype, width],
    mut total: SIMD[dtype, width],
    mut count: SIMD[DType.int64, width],
):
    var block = nan_sum_powered_block[dtype, power, width](values)
    comptime if dtype.is_floating_point():
        var missing = isnan(block)
        total += missing.select(SIMD[dtype, width](0), block)
        comptime if count_valid:
            count += (~missing).cast[DType.int64]()
    else:
        total += block


@always_inline
def sum_core[
    dtype: DType,
    power: Int,
    count_valid: Bool,
    strided: Bool = False,
](
    pointer: Pointer[mut=False, Scalar[dtype], ImmUntrackedOrigin],
    length: Int,
    stride: Int = 1,
) -> Tuple[Scalar[dtype], Int64]:
    """Accumulate one core with the same lanes for contiguous and strided reads.
    """
    comptime width = simd_width_of[dtype]()
    var total = SIMD[dtype, width](0)
    var count = SIMD[DType.int64, width](0)
    var identity = nan_or_zero[dtype]() if count_valid else Scalar[dtype](0)

    def step[
        vector_width: Int
    ](i: Int, evl: Int) {
        imm pointer, imm stride, imm identity, mut total, mut count
    }:
        var block: SIMD[dtype, width]
        comptime if strided:
            block = SIMD[dtype, width](identity)
            comptime for lane in range(width):
                if lane < evl:
                    block[lane] = pointer[unsafe_offset=(i + lane) * stride]
        else:
            block = load_block_or_identity[dtype, width](
                pointer, i, evl, identity
            )
        _accumulate_block[dtype, width, power, count_valid](block, total, count)

    vectorize[width, unroll_factor=1](length, step)
    return (total.reduce_add(), count.reduce_add())


@always_inline
def sum_input[
    dtype: DType,
    power: Int,
    count_valid: Bool,
](values: SumInput[dtype]) -> Tuple[Scalar[dtype], Int64]:
    if values.core_step == 1:
        return sum_core[dtype, power, count_valid](
            values.read_ptr(), values.length
        )
    return sum_core[dtype, power, count_valid, True](
        values.read_ptr(), values.length, values.core_step
    )


@always_inline
def sum_interleaved[
    dtype: DType,
    power: Int,
    mean: Bool,
](values: SumInput[dtype], mut output: SumOutput[dtype], cores: Int) -> Int:
    """Accumulate adjoining cores without gathering or copying full columns."""
    comptime lanes = simd_width_of[dtype]()
    comptime columns = simd_width_of[dtype]()
    var consumed = cores - cores % columns
    var source = values.read_ptr()
    var destination = output.write_ptr()
    var stride = values.core_step
    var aligned_length = values.length - values.length % lanes
    for column in range(0, consumed, columns):
        # Keep each core's original lane assignment and horizontal reduction.
        # A single running total per column would change accumulation order.
        var totals = Array[SIMD[dtype, columns], lanes](
            fill=SIMD[dtype, columns](0)
        )
        var count = SIMD[DType.int64, columns](0)
        var offset = column
        for _ in range(0, aligned_length, lanes):
            comptime for lane in range(lanes):
                var block = source.unsafe_load[width=columns](
                    offset + lane * stride
                )
                _accumulate_block[dtype, columns, power, mean](
                    block, totals[lane], count
                )
            offset += lanes * stride
        comptime for lane in range(lanes):
            if aligned_length + lane < values.length:
                var block = source.unsafe_load[width=columns](
                    offset + lane * stride
                )
                _accumulate_block[dtype, columns, power, mean](
                    block, totals[lane], count
                )
        var sums = SIMD[dtype, columns](0)
        comptime for col in range(columns):
            var partial = SIMD[dtype, lanes](0)
            comptime for lane in range(lanes):
                partial[lane] = totals[lane][col]
            sums[col] = partial.reduce_add()
        comptime if mean:
            sums = count.eq(SIMD[DType.int64, columns](0)).select(
                SIMD[dtype, columns](nan_or_zero[dtype]()),
                sums / count.cast[dtype](),
            )
        destination.unsafe_store[width=columns](column, sums)
    return consumed


@fieldwise_init
struct NanSum[dtype: DType, power: Int = 1](GUFuncKernel, ImplicitlyCopyable):
    """SIMD ``(n) -> ()`` nansum operation."""

    comptime Signature = Tuple[SumInput[Self.dtype], SumOutput[Self.dtype]]

    @always_inline
    def __call__(mut self, tensors: Self.Signature):
        var input, output = tensors
        output.write_ptr()[] = sum_input[Self.dtype, Self.power, False](input)[
            0
        ]

    @staticmethod
    def preferred_batch_multiple() -> Int:
        return simd_width_of[Self.dtype]() if Self.power != 0 else 0

    @always_inline
    def run_batch[N: Int](mut self, batch: CoreBatch[Self.Signature, N]) -> Int:
        comptime if Self.power == 0:
            return 0
        else:
            var input, output = batch.first
            var cores = batch.adjacent_tiles(
                Self.preferred_batch_multiple(), input.core_step, output.length
            )
            if cores == 0:
                return 0
            return sum_interleaved[Self.dtype, Self.power, False](
                input, output, cores
            )
