"""Forward and backward fill along a logical core."""

from std.math import isnan
from std.memory import unsafe_memcpy

from mojagg.core.numeric import nan_or_zero
from mojagg.drivers.guvectorize import (
    CoreBatch,
    CoreSpec,
    CoreView,
    Dim,
    Flat,
    GUFuncKernel,
)


struct FillKernel[
    dtype: DType,
    backward: Bool = False,
](GUFuncKernel, ImplicitlyCopyable):
    """Fill NaN runs in traversal order, with independent SIMD lanes across cores.

    ``limit < 0`` permits an unlimited run after a valid value. A nonnegative
    limit permits at most that many missing values to inherit the last valid
    value. Leading missing values remain NaN for floating point input.
    """

    comptime Input = CoreView[
        Self.dtype,
        False,
        CoreSpec[Flat[Dim[0]]],
        Self.dtype.is_floating_point(),
    ]
    comptime Output = CoreView[Self.dtype, True, CoreSpec[Flat[Dim[0]]]]
    comptime Signature = Tuple[Self.Input, Self.Output]
    # Pairs still batch when a narrow outer dimension is split among workers.
    comptime tile_width = 2

    var limit: Int

    def __init__(out self, limit: Int = -1):
        self.limit = limit

    @always_inline
    def _apply_step(
        self,
        value: Scalar[Self.dtype],
        mut current: Scalar[Self.dtype],
        mut remaining: Int,
        allowed: Int,
    ) -> Scalar[Self.dtype]:
        """Internal recurrence step updating state and returning output."""
        if isnan(value):
            if remaining <= 0:
                current = nan_or_zero[Self.dtype]()
            remaining -= 1
        else:
            current = value
            remaining = allowed
        return current

    @always_inline
    def _fill_ordered[
        contiguous: Bool
    ](self, source: Self.Input, mut destination: Self.Output):
        var n = source.length
        var current = nan_or_zero[Self.dtype]()
        var allowed = self.limit if self.limit >= 0 else n
        var remaining = allowed
        var src_ptr = source.read_ptr()
        var dest_ptr = destination.write_ptr()
        var step = 1 if contiguous else source.core_step

        comptime if Self.backward:
            var i = n - 1
            while i >= 0:
                dest_ptr[unsafe_offset=i] = self._apply_step(
                    src_ptr[unsafe_offset=i * step],
                    current,
                    remaining,
                    allowed,
                )
                i -= 1
        else:
            for i in range(n):
                dest_ptr[unsafe_offset=i] = self._apply_step(
                    src_ptr[unsafe_offset=i * step],
                    current,
                    remaining,
                    allowed,
                )

    @always_inline
    def __call__(mut self, tensors: Self.Signature):
        var source, destination = tensors
        if source.length <= 0:
            return
        comptime if not Self.dtype.is_floating_point():
            unsafe_memcpy(
                dest=destination.write_ptr(),
                src=source.read_ptr(),
                count=source.length,
            )
        else:
            if source.core_step == 1:
                self._fill_ordered[True](source, destination)
            else:
                self._fill_ordered[False](source, destination)

    @staticmethod
    def preferred_batch_multiple() -> Int:
        return Self.tile_width if Self.dtype.is_floating_point() else 0

    @always_inline
    def _fill_interleaved[
        bounded: Bool, adjacent: Bool
    ](
        self,
        source: Self.Input,
        mut destination: Self.Output,
        cores: Int,
        column_step: Int,
    ):
        comptime width = Self.tile_width
        comptime Values = SIMD[Self.dtype, width]
        comptime Counts = SIMD[DType.int64, width]
        comptime direction = -1 if Self.backward else 1
        var n = source.length
        var src = source.read_ptr()
        var dest = destination.write_ptr()
        var missing = Values(nan_or_zero[Self.dtype]())
        var limit = Counts(Int64(self.limit))
        for column in range(0, cores, width):
            var last = missing
            var remaining = limit
            var row = n - 1 if Self.backward else 0
            for _ in range(n):
                var sample: Values
                comptime if adjacent:
                    sample = src.unsafe_load[width=width](
                        row * source.core_step + column
                    )
                else:
                    var offset = row * source.core_step + column * column_step
                    sample = Values(0)
                    comptime for lane in range(width):
                        sample[lane] = src[
                            unsafe_offset=offset + lane * column_step
                        ]
                var valid = ~isnan(sample)
                last = valid.select(sample, last)
                var filled = last
                comptime if bounded:
                    remaining = valid.select(limit, remaining - 1)
                    filled = remaining.ge(0).select(last, missing)
                comptime for lane in range(width):
                    dest[unsafe_offset=(column + lane) * n + row] = filled[lane]
                row += direction

    @always_inline
    def _fill_batch[
        adjacent: Bool
    ](
        self,
        source: Self.Input,
        mut destination: Self.Output,
        cores: Int,
        column_step: Int,
    ):
        if self.limit < 0 or self.limit >= source.length:
            self._fill_interleaved[False, adjacent](
                source, destination, cores, column_step
            )
        else:
            self._fill_interleaved[True, adjacent](
                source, destination, cores, column_step
            )

    def run_batch[N: Int](mut self, batch: CoreBatch[Self.Signature, N]) -> Int:
        comptime if not Self.dtype.is_floating_point():
            return 0
        else:
            var source, destination = batch.first
            var cores = batch.adjacent_tiles(
                Self.tile_width, source.core_step, destination.length
            )
            if source.length == 0:
                return 0
            if cores > 0:
                self._fill_batch[True](source, destination, cores, 1)
                return cores

            var column_step = batch.outer_step[0]
            # Slicing columns (e.g. values[:, ::2]) still interleaves them,
            # but each input lane must be loaded separately.
            if (
                column_step > 1
                and column_step < source.core_step
                and batch.outer_step[N - 1] == destination.length
            ):
                cores = batch.count - batch.count % Self.tile_width
                self._fill_batch[False](source, destination, cores, column_step)
                return cores
            return 0


comptime FFill[dtype: DType] = FillKernel[dtype, False]
comptime BFill[dtype: DType] = FillKernel[dtype, True]
