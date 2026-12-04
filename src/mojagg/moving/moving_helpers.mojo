"""SIMD deltas and ordered carries for rolling variance and pair moments."""

from std.math import isnan, sqrt
from std.sys import size_of
from std.sys.info import simd_width_of

from mojagg.core.numeric import nan_or_zero
from mojagg.core.vectorize import vectorize_no_evl
from mojagg.drivers.guvectorize import (
    CoreBatch,
    CoreSpec,
    Dim,
    CoreView,
    GUFuncKernel,
)

comptime ROLL_VAR = 0
comptime ROLL_STD = 1
comptime ROLL_COV = 2
comptime ROLL_CORR = 3
# Row batches trade contiguous time loads for independent SIMD carries.
# Keep that trade to short cores where the active rows fit in cache.
comptime MAX_BATCHED_ROW_LENGTH = 8192

comptime MovingInput[dtype: DType] = CoreView[
    dtype, False, CoreSpec[Dim[0]], True
]
comptime MovingOutput[dtype: DType] = CoreView[dtype, True, CoreSpec[Dim[0]]]


@fieldwise_init
struct RollingMoments[width: Int, kind: Int](Copyable):
    comptime Block = SIMD[DType.float64, Self.width]
    comptime fields = 6 if Self.kind == ROLL_CORR else (
        4 if Self.kind == ROLL_COV else 3
    )
    var terms: Array[Self.Block, Self.fields]

    @staticmethod
    @always_inline
    def zero() -> Self:
        return Self(Array[Self.Block, Self.fields](fill=Self.Block(0)))

    @staticmethod
    @always_inline
    def sample[
        dtype: DType
    ](a: SIMD[dtype, Self.width], b: SIMD[dtype, Self.width]) -> Self:
        comptime Input = SIMD[dtype, Self.width]
        var missing = isnan(a)
        comptime if Self.kind >= ROLL_COV:
            missing = missing | isnan(b)
        var x = missing.select(Input(0), a)
        var result = Self.zero()
        result.terms[0] = missing.select(Self.Block(0), Self.Block(1))
        # Match the reference: round products in the input dtype and carry
        # the sums in float64 to avoid accumulating float32 cancellation.
        result.terms[1] = x.cast[DType.float64]()
        comptime if Self.kind >= ROLL_COV:
            var y = missing.select(Input(0), b)
            result.terms[2] = (x * y).cast[DType.float64]()
            result.terms[3] = y.cast[DType.float64]()
            comptime if Self.kind == ROLL_CORR:
                result.terms[4] = (x * x).cast[DType.float64]()
                result.terms[5] = (y * y).cast[DType.float64]()
        else:
            result.terms[2] = (x * x).cast[DType.float64]()
        return result^

    @always_inline
    def advance(mut self, entering: Self, expiring: Self):
        comptime for term in range(Self.fields):
            self.terms[term] += entering.terms[term] - expiring.terms[term]

    @always_inline
    def advance_in_order(
        mut self,
        entering: Self,
        expiring: Self,
        mut carry: RollingMoments[1, Self.kind],
    ):
        # SIMD prepares deltas, but adding them in order preserves the
        # floating-point state carried into every output and the next block.
        comptime for term in range(Self.fields):
            var delta = entering.terms[term] - expiring.terms[term]
            var total = carry.terms[term]
            var block = Self.Block(0)
            comptime for lane in range(Self.width):
                total += delta[lane]
                block[lane] = total
            carry.terms[term] = total
            self.terms[term] = block

    @always_inline
    def finish[
        skip_invalid: Bool = False
    ](self, threshold: Self.Block) -> Self.Block:
        var count = self.terms[0]
        var valid = count.ge(threshold)
        var nan = Self.Block(nan_or_zero[DType.float64]())
        comptime if skip_invalid:
            if not valid.reduce_or():
                return nan
        var a = self.terms[1]
        var product = self.terms[2]
        var result: Self.Block
        comptime if Self.kind == ROLL_CORR:
            var reciprocal = Self.Block(1) / count
            var mean_a = a * reciprocal
            var mean_b = self.terms[3] * reciprocal
            var var_a = self.terms[4] * reciprocal - mean_a * mean_a
            var var_b = self.terms[5] * reciprocal - mean_b * mean_b
            var covariance = product * reciprocal - mean_a * mean_b
            var variance_product = var_a * var_b
            valid = valid & variance_product.gt(Self.Block(0))
            result = covariance / sqrt(variance_product)
        else:
            var b = a
            comptime if Self.kind == ROLL_COV:
                b = self.terms[3]
            result = (product - a * b / count) / (count - Self.Block(1))
            comptime if Self.kind == ROLL_STD:
                result = sqrt(result)
        return valid.select(result, nan)


@always_inline
def _rolling_load[
    dtype: DType, width: Int, rows: Bool
](
    source: Pointer[mut=False, Scalar[dtype], ImmUntrackedOrigin],
    offset: Int,
    lane_step: Int,
) -> SIMD[dtype, width]:
    comptime if rows:
        var values = SIMD[dtype, width](0)
        comptime for lane in range(width):
            values[lane] = source[unsafe_offset=offset + lane * lane_step]
        return values
    else:
        return source.unsafe_load[width=width](offset)


@always_inline
def _rolling_sample[
    dtype: DType,
    kind: Int,
    width: Int,
    rows: Bool = False,
](
    a: Pointer[mut=False, Scalar[dtype], ImmUntrackedOrigin],
    b: Pointer[mut=False, Scalar[dtype], ImmUntrackedOrigin],
    a_offset: Int,
    b_offset: Int,
    lane_step: Int = 1,
) -> RollingMoments[width, kind]:
    var x = _rolling_load[dtype, width, rows](a, a_offset, lane_step)
    var y = SIMD[dtype, width](0)
    comptime if kind >= ROLL_COV:
        y = _rolling_load[dtype, width, rows](b, b_offset, lane_step)
    return RollingMoments[width, kind].sample[dtype](x, y)


@always_inline
def _rolling_warmup[
    dtype: DType,
    kind: Int,
    contiguous: Bool,
](
    a: MovingInput[dtype],
    b: MovingInput[dtype],
    mut output: MovingOutput[dtype],
    warmup: Int,
    threshold: Float64,
) -> RollingMoments[1, kind]:
    comptime width = simd_width_of[DType.float64]() if contiguous else 1
    var a_ptr = a.read_ptr()
    var b_ptr = b.read_ptr()
    var destination = output.write_ptr()
    var a_step = 1 if contiguous else a.core_step
    var b_step = 1 if contiguous else b.core_step
    var carry = RollingMoments[1, kind].zero()

    def warm[
        lanes: Int
    ](i: Int, _evl: Int) {
        imm a_ptr,
        imm b_ptr,
        imm a_step,
        imm b_step,
        imm destination,
        imm threshold,
        mut carry,
    }:
        var entering = _rolling_sample[dtype, kind, lanes](
            a_ptr, b_ptr, i * a_step, i * b_step
        )
        var moments = RollingMoments[lanes, kind].zero()
        moments.advance_in_order(
            entering, RollingMoments[lanes, kind].zero(), carry
        )
        var result = moments.finish[True](SIMD[DType.float64, lanes](threshold))
        destination.unsafe_store[width=lanes](i, result.cast[dtype]())

    vectorize_no_evl[width](warmup, warm)
    return carry^


@always_inline
def _moving_ordered[
    dtype: DType,
    kind: Int,
    contiguous: Bool,
](
    a: MovingInput[dtype],
    b: MovingInput[dtype],
    mut output: MovingOutput[dtype],
    window: Int,
    threshold: Float64,
):
    comptime width = simd_width_of[DType.float64]() if contiguous else 1
    var a_ptr = a.read_ptr()
    var b_ptr = b.read_ptr()
    var destination = output.write_ptr()
    var a_step = 1 if contiguous else a.core_step
    var b_step = 1 if contiguous else b.core_step
    var warmup = min(window, a.length)
    var carry = _rolling_warmup[dtype, kind, contiguous](
        a, b, output, warmup, threshold
    )

    def slide[
        lanes: Int
    ](i: Int, _evl: Int) {
        imm a_ptr,
        imm b_ptr,
        imm a_step,
        imm b_step,
        imm destination,
        imm threshold,
        imm window,
        mut carry,
    }:
        var entering = _rolling_sample[dtype, kind, lanes](
            a_ptr, b_ptr, (i + window) * a_step, (i + window) * b_step
        )
        var expiring = _rolling_sample[dtype, kind, lanes](
            a_ptr, b_ptr, i * a_step, i * b_step
        )
        var moments = RollingMoments[lanes, kind].zero()
        moments.advance_in_order(entering, expiring, carry)
        var result = moments.finish(SIMD[DType.float64, lanes](threshold))
        destination.unsafe_store[width=lanes](i + window, result.cast[dtype]())

    vectorize_no_evl[width](a.length - warmup, slide)


@always_inline
def _moving_batched[
    dtype: DType,
    kind: Int,
    rows: Bool,
](
    a: MovingInput[dtype],
    b: MovingInput[dtype],
    mut output: MovingOutput[dtype],
    cores: Int,
    window: Int,
    threshold: Float64,
) -> Int:
    comptime width = simd_width_of[DType.float64]()
    comptime State = RollingMoments[width, kind]
    var consumed = cores - cores % width
    var a_ptr = a.read_ptr()
    var b_ptr = b.read_ptr()
    var destination = output.write_ptr()
    var warmup = min(window, a.length)
    var limits = SIMD[DType.float64, width](threshold)
    var lane_step = a.length if rows else 1
    var a_step = 1 if rows else a.core_step
    var b_step = 1 if rows else b.core_step
    for column in range(0, consumed, width):
        var state = State.zero()
        var a_offset = column * lane_step
        var b_offset = a_offset
        var a_old = a_offset
        var b_old = a_offset
        comptime if rows:
            # Use the same ordered warmup, including separate rounding of the
            # sample products and the running sum in time-vector blocks.
            comptime for lane in range(width):
                var displacement = (
                    (column + lane) * a.length * size_of[Scalar[dtype]]()
                )
                var row_a = a
                var row_b = b
                var row_out = output
                row_a.bind_address(a.address + displacement, a.length)
                row_b.bind_address(b.address + displacement, b.length)
                row_out.bind_address(
                    output.address + displacement, output.length
                )
                var carry = _rolling_warmup[dtype, kind, True](
                    row_a, row_b, row_out, warmup, threshold
                )
                comptime for term in range(State.fields):
                    state.terms[term][lane] = carry.terms[term]
            a_offset += warmup
            b_offset += warmup
        else:
            for i in range(warmup):
                var entering = _rolling_sample[dtype, kind, width, False](
                    a_ptr, b_ptr, a_offset, b_offset
                )
                state.advance(entering, State.zero())
                var result = state.finish(limits).cast[dtype]()
                comptime for lane in range(width):
                    destination[
                        unsafe_offset=(column + lane) * a.length + i
                    ] = result[lane]
                a_offset += a_step
                b_offset += b_step
        for i in range(warmup, a.length):
            var entering = _rolling_sample[dtype, kind, width, rows](
                a_ptr, b_ptr, a_offset, b_offset, lane_step
            )
            var expiring = _rolling_sample[dtype, kind, width, rows](
                a_ptr, b_ptr, a_old, b_old, lane_step
            )
            state.advance(entering, expiring)
            var result = state.finish[rows](limits).cast[dtype]()
            comptime for lane in range(width):
                destination[
                    unsafe_offset=(column + lane) * a.length + i
                ] = result[lane]
            a_offset += a_step
            b_offset += b_step
            a_old += a_step
            b_old += b_step
    return consumed


@fieldwise_init
struct RollingKernel[dtype: DType, kind: Int](GUFuncKernel, ImplicitlyCopyable):
    comptime Unary = Tuple[MovingInput[Self.dtype], MovingOutput[Self.dtype]]
    comptime Binary = Tuple[
        MovingInput[Self.dtype],
        MovingInput[Self.dtype],
        MovingOutput[Self.dtype],
    ]
    comptime Signature = Self.Binary if Self.kind >= ROLL_COV else Self.Unary

    var window: Int
    var min_count: Int

    @always_inline
    def threshold(self) -> Float64:
        comptime minimum = 1 if Self.kind == ROLL_CORR else 2
        return Float64(max(minimum, self.min_count))

    @always_inline
    @staticmethod
    def as_pair(tensors: Self.Signature) -> Self.Binary:
        comptime if Self.kind >= ROLL_COV:
            return rebind[Self.Binary](tensors)
        else:
            var a, output = rebind[Self.Unary](tensors)
            return (a, a, output)

    @always_inline
    def __call__(mut self, tensors: Self.Signature):
        var a, b, output = Self.as_pair(tensors)
        if a.core_step == 1 and b.core_step == 1:
            _moving_ordered[Self.dtype, Self.kind, True](
                a, b, output, self.window, self.threshold()
            )
        else:
            _moving_ordered[Self.dtype, Self.kind, False](
                a, b, output, self.window, self.threshold()
            )

    @staticmethod
    def preferred_batch_multiple() -> Int:
        return simd_width_of[DType.float64]()

    def run_batch[N: Int](mut self, batch: CoreBatch[Self.Signature, N]) -> Int:
        var a, b, output = Self.as_pair(batch.first)
        # Match the one-core SIMD slide; scalar time tails can contract
        # products differently, so leave those cores on the ordered path.
        if (
            a.core_step == 1
            and b.core_step == 1
            and self.window < a.length
            and a.length <= MAX_BATCHED_ROW_LENGTH
            and (a.length - self.window) % Self.preferred_batch_multiple() == 0
            and batch.outer_step[0] == a.length
            and batch.outer_step[N - 1] == output.length
        ):
            comptime if Self.kind >= ROLL_COV:
                if batch.outer_step[1] != b.length:
                    return 0
            return _moving_batched[Self.dtype, Self.kind, True](
                a, b, output, batch.count, self.window, self.threshold()
            )
        var cores = batch.adjacent_tiles(
            Self.preferred_batch_multiple(), a.core_step, output.length
        )
        if cores == 0:
            return 0
        comptime if Self.kind >= ROLL_COV:
            if batch.outer_step[1] != 1:
                return 0
        return _moving_batched[Self.dtype, Self.kind, False](
            a, b, output, cores, self.window, self.threshold()
        )
