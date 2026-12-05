"""NaN-aware count operation for the guvectorize driver."""

from std.math import isnan
from std.sys.info import simd_width_of

from mojagg.drivers.guvectorize import (
    CoreBatch,
    CoreSplit,
    CoreSpec,
    Dim,
    Flat,
    CoreView,
    GUFuncKernel,
)


comptime CountInput[dtype: DType] = CoreView[
    dtype, False, CoreSpec[Flat[Dim[0]]], True
]
comptime CountOutput = CoreView[DType.int64, True, CoreSpec[]]


struct CountSplit[dtype: DType](CoreSplit):
    comptime Input = CountInput[Self.dtype]
    comptime Output = CountOutput
    comptime Partial = Int64
    comptime block_elements = (1 << 16) if Self.dtype.is_floating_point() else 0
    comptime min_elements = 1 << 21

    @staticmethod
    @always_inline
    def accumulate(input: Self.Input) -> Int64:
        var n = input.length
        comptime if not Self.dtype.is_floating_point():
            return Int64(n)

        var pointer = input.read_ptr()
        var step = input.core_step
        if step != 1:
            var valid = Int64(0)
            if step == 0:
                if n != 0 and not isnan(pointer[]):
                    valid = Int64(n)
            else:
                var offset = 0
                for _ in range(n):
                    valid += Int64(not isnan(pointer[unsafe_offset=offset]))
                    offset += step
            return valid

        comptime width = simd_width_of[Self.dtype]() * 4
        var missing = SIMD[DType.int64, width](0)
        var vector_end = n - n % width
        for i in range(0, vector_end, width):
            var block = pointer.unsafe_load[width=width](i)
            missing += isnan(block).cast[DType.int64]()
        var valid = Int64(n) - missing.reduce_add()
        for i in range(vector_end, n):
            valid -= Int64(isnan(pointer[unsafe_offset=i]))
        return valid

    @staticmethod
    @always_inline
    def merge(left: Int64, right: Int64) -> Int64:
        return left + right

    @staticmethod
    @always_inline
    def finalize(partial: Int64, mut destination: Self.Output):
        destination.write_ptr()[] = partial


@fieldwise_init
struct NanCount[dtype: DType](GUFuncKernel, ImplicitlyCopyable):
    """Count non-NaN values and write one int64 result."""

    comptime Signature = Tuple[CountInput[Self.dtype], CountOutput]
    comptime Split = CountSplit[Self.dtype]

    @always_inline
    def __call__(mut self, tensors: Self.Signature):
        var input, output = tensors
        output.write_ptr()[] = Self.Split.accumulate(input)

    @staticmethod
    def preferred_batch_multiple() -> Int:
        return simd_width_of[
            Self.dtype
        ]() if Self.dtype.is_floating_point() else 0

    @always_inline
    def run_batch[N: Int](mut self, batch: CoreBatch[Self.Signature, N]) -> Int:
        comptime if not Self.dtype.is_floating_point():
            return 0
        else:
            var input, output = batch.first
            comptime width = simd_width_of[Self.dtype]()
            var consumed = batch.adjacent_tiles(
                width, input.core_step, output.length
            )
            if consumed == 0:
                return 0
            var source = input.read_ptr()
            var destination = output.write_ptr()
            var length = SIMD[DType.int64, width](from_int=input.length)
            for column in range(0, consumed, width):
                var missing = SIMD[DType.int64, width](0)
                var offset = column
                for _ in range(input.length):
                    missing += isnan(
                        source.unsafe_load[width=width](offset)
                    ).cast[DType.int64]()
                    offset += input.core_step
                destination.unsafe_store[width=width](column, length - missing)
            return consumed
