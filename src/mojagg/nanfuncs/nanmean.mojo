"""NaN-aware mean operation for the guvectorize driver."""

from std.collections import Span
from std.sys.info import simd_width_of

from mojagg.core.numeric import nan_or_zero
from mojagg.drivers.guvectorize import CoreBatch, GUFuncKernel
from mojagg.nanfuncs.nansum import (
    SumInput,
    SumOutput,
    sum_core,
    sum_input,
    sum_interleaved,
)


@always_inline
def nan_mean_contiguous[
    dtype: DType
](values: Span[Scalar[dtype], ImmUntrackedOrigin]) -> Tuple[
    Scalar[dtype], Scalar[DType.int64]
]:
    """Accumulate a contiguous core with dtype-native sum and integer count."""

    return sum_core[dtype, 1, True](values.unsafe_ptr(), len(values))


@fieldwise_init
struct NanMean[dtype: DType](GUFuncKernel, ImplicitlyCopyable):
    """Accumulate and write the result in the requested dtype."""

    comptime Signature = Tuple[SumInput[Self.dtype], SumOutput[Self.dtype]]

    @always_inline
    def __call__(mut self, tensors: Self.Signature):
        var input, output = tensors
        var state = sum_input[Self.dtype, 1, True](input)
        var total = state[0]
        var count = state[1]
        if count == 0:
            output.write_ptr()[] = nan_or_zero[Self.dtype]()
        else:
            output.write_ptr()[] = total / Scalar[Self.dtype](count)

    @staticmethod
    def preferred_batch_multiple() -> Int:
        return simd_width_of[Self.dtype]()

    @always_inline
    def run_batch[N: Int](mut self, batch: CoreBatch[Self.Signature, N]) -> Int:
        var input, output = batch.first
        var cores = batch.adjacent_tiles(
            Self.preferred_batch_multiple(), input.core_step, output.length
        )
        if cores == 0:
            return 0
        return sum_interleaved[Self.dtype, 1, True](input, output, cores)
