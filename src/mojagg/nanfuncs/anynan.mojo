"""NaN-aware any predicate for one prepared core."""

from std.sys.info import simd_width_of

from mojagg.drivers.guvectorize import (
    CoreBatch,
    CoreSpec,
    Dim,
    Flat,
    CoreView,
    GUFuncKernel,
)
from mojagg.nanfuncs.nanpredicate import (
    match_extent,
    PredicateSchedule,
    predicate_interleaved,
)


@fieldwise_init
struct AnyNan[dtype: DType](GUFuncKernel, ImplicitlyCopyable):
    """Write whether at least one value in the active core is NaN."""

    comptime Signature = Tuple[
        CoreView[Self.dtype, False, CoreSpec[Flat[Dim[0]]], True],
        CoreView[DType.bool, True, CoreSpec[]],
    ]
    comptime Schedule = PredicateSchedule[Self.dtype, True]

    @always_inline
    def __call__(mut self, tensors: Self.Signature):
        var input, output = tensors
        output.write_ptr()[] = Scalar[DType.bool](
            match_extent[Self.dtype, True](
                input.read_ptr(), input.length, input.core_step
            )
            != 0
        )

    @staticmethod
    def preferred_batch_multiple() -> Int:
        return simd_width_of[
            Self.dtype
        ]() if Self.dtype.is_floating_point() else 0

    @always_inline
    def run_batch[N: Int](mut self, batch: CoreBatch[Self.Signature, N]) -> Int:
        var input, output = batch.first
        var cores = batch.adjacent_tiles(
            simd_width_of[Self.dtype](), input.core_step, output.length
        )
        if cores == 0:
            return 0
        return predicate_interleaved[Self.dtype, True](input, output, cores)
