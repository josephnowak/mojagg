"""NaN-aware minimum and maximum operations for the guvectorize driver."""

from std.algorithm import vectorize
from std.collections import Span
from std.sys.info import simd_width_of

from mojagg.core.numeric import (
    load_block_or_identity,
    nan_or_zero,
    neg_inf_or_min,
    pos_inf_or_max,
)
from mojagg.drivers.guvectorize import (
    CoreSpec,
    Dim,
    Flat,
    CoreView,
    GUFuncKernel,
)


@always_inline
def nan_extreme_contiguous[
    dtype: DType,
    is_min: Bool,
](values: Span[Scalar[dtype], ImmUntrackedOrigin],) -> Scalar[dtype]:
    """Reduce one contiguous core with pure SIMD relational selection.

    Note on Hardware NaN Discrepancies:
    Standard min/max instructions and math library functions behave inconsistently
    across CPU architectures and parameter orderings in the presence of NaNs
    (e.g., x86 minps vs ARM fminnm, or min(a, b) vs min(b, a)). Using pure
    relational SIMD comparisons (< and >) with .select() eliminates this entire
    class of discrepancies, because IEEE 754 guarantees that relational comparisons
    with NaN always evaluate to False in hardware across all architectures.
    This also unifies integer and floating-point implementations with zero
    runtime branching or dtype-specific logic.
    """

    comptime width = simd_width_of[dtype]()
    var identity = pos_inf_or_max[dtype]() if is_min else neg_inf_or_min[
        dtype
    ]()
    var pad_val = nan_or_zero[
        dtype
    ]() if dtype.is_floating_point() else identity

    var accumulator = SIMD[dtype, width](identity)
    var has_valid_mask = SIMD[DType.bool, width](fill=False)
    var pointer = values.unsafe_ptr()

    def step[
        vector_width: Int
    ](i: Int, evl: Int) {
        imm pointer, mut accumulator, imm pad_val, mut has_valid_mask
    }:
        var block = load_block_or_identity[dtype, width](
            pointer, i, evl, pad_val
        )
        # We equal comparison to detect inf cases as not nan
        var is_better: SIMD[DType.bool, width]
        comptime if is_min:
            is_better = block.le(accumulator)
        else:
            is_better = block.ge(accumulator)

        if evl < width:
            comptime for lane in range(width):
                if lane >= evl:
                    is_better[lane] = False

        accumulator = is_better.select(block, accumulator)
        # It is impossible to detect the all NaNs and all inf cases without
        # an additional bitmask.
        comptime if dtype.is_floating_point():
            has_valid_mask |= is_better

    vectorize[width, unroll_factor=1](len(values), step)
    var result = (
        accumulator.reduce_min() if is_min else accumulator.reduce_max()
    )

    comptime if dtype.is_floating_point():
        var any_valid = has_valid_mask.reduce_or()
        if not any_valid:
            result = nan_or_zero[dtype]()
        elif result == 0:
            # Equal values keep the first occurrence (numbagg >= 0.10), so the
            # sign of a zero tie follows input order. Lanes and the horizontal
            # reduction may pick either zero; only zeros compare equal while
            # differing in bits, so rescan just for them.
            for i in range(len(values)):
                if values[i] == 0:
                    result = values[i]
                    break
    return result


@fieldwise_init
struct NanExtrema[
    dtype: DType,
    is_min: Bool,
    result_dtype: DType = dtype,
](GUFuncKernel, ImplicitlyCopyable):
    """Select the first finite minimum or maximum in one prepared core."""

    comptime value_dtype = Self.dtype
    comptime out_dtype = Self.result_dtype
    comptime Signature = Tuple[
        CoreView[Self.value_dtype, False, CoreSpec[Flat[Dim[0]]]],
        CoreView[Self.out_dtype, True, CoreSpec[]],
    ]

    @always_inline
    def __call__(mut self, tensors: Self.Signature):
        var input, output = tensors
        var values = input.read_span()
        var result = nan_extreme_contiguous[Self.dtype, Self.is_min](values)
        output.write_span()[0] = Scalar[Self.out_dtype](result)


comptime NanMin[
    dtype: DType,
    result_dtype: DType = dtype,
] = NanExtrema[dtype, True, result_dtype]
