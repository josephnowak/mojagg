"""NaN-aware variance and standard deviation operations for guvectorize."""

from std.algorithm import vectorize
from std.collections import Span
from std.math import isnan, sqrt
from std.sys.info import simd_width_of

from mojagg.core.numeric import load_block_or_identity, nan_or_zero
from mojagg.drivers.guvectorize import (
    CoreSpec,
    Dim,
    Flat,
    CoreView,
    GUFuncKernel,
)
from mojagg.nanfuncs.nanmean import nan_mean_contiguous


@always_inline
def nan_squared_deviation_contiguous[
    dtype: DType
](
    values: Span[Scalar[dtype], ImmUntrackedOrigin],
    mean: Scalar[dtype],
) -> Scalar[dtype]:
    """Accumulate squared deviations with a dtype-native SIMD accumulator."""
    comptime width = simd_width_of[dtype]()
    var squared = SIMD[dtype, width](0.0)
    var zero = SIMD[dtype, width](0.0)
    var mean_vector = SIMD[dtype, width](mean)
    var pointer = values.unsafe_ptr()

    def step[
        vector_width: Int
    ](i: Int, evl: Int) {imm pointer, mut squared, imm zero, imm mean_vector}:
        var block = load_block_or_identity[dtype, width](
            pointer, i, evl, nan_or_zero[dtype]()
        )
        var delta = block - mean_vector
        squared += isnan(block).select(zero, delta * delta)

    vectorize[width, unroll_factor=1](len(values), step)
    return squared.reduce_add()


struct NanVar[
    dtype: DType,
    take_sqrt: Bool = False,
](GUFuncKernel, ImplicitlyCopyable):
    """Compute a two-pass dtype-native accumulation over one prepared core."""

    comptime value_dtype = Self.dtype
    comptime out_dtype = Self.dtype
    comptime Signature = Tuple[
        CoreView[Self.value_dtype, False, CoreSpec[Flat[Dim[0]]]],
        CoreView[Self.out_dtype, True, CoreSpec[]],
    ]

    var ddof: Int

    def __init__(out self, ddof: Int = 1):
        self.ddof = ddof

    @always_inline
    def __call__(mut self, tensors: Self.Signature):
        var input, output = tensors
        var values = input.read_span()
        var state = nan_mean_contiguous[Self.dtype](values)
        var total = state[0]
        var count = state[1]

        if count <= Scalar[DType.int64](self.ddof):
            output.write_span()[0] = nan_or_zero[Self.dtype]()
            return

        var mean = total / Scalar[Self.dtype](count)
        var squared = nan_squared_deviation_contiguous[Self.dtype](values, mean)

        var variance = squared / Scalar[Self.dtype](
            count - Scalar[DType.int64](self.ddof)
        )
        if variance < 0.0:
            variance = 0.0
        comptime if Self.take_sqrt:
            output.write_span()[0] = sqrt(variance)
        else:
            output.write_span()[0] = variance
