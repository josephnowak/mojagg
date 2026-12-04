"""Exponential count and pair moments with independent SIMD carries."""

from std.math import isnan, sqrt
from std.sys.info import simd_width_of

from mojagg.core.numeric import nan_or_zero
from mojagg.drivers.guvectorize import (
    CoreBatch,
    CoreSpec,
    CoreSpecProtocol,
    Dim,
    CoreView,
    GUFuncKernel,
)
from mojagg.moving.moving_helpers import MovingInput, MovingOutput

comptime EXP_COUNT = 0
comptime EXP_COV = 1
comptime EXP_CORR = 2


@fieldwise_init
struct ExpMoments[dtype: DType, width: Int, kind: Int](ImplicitlyCopyable):
    comptime Block = SIMD[Self.dtype, Self.width]
    var weight: Self.Block
    var count: Self.Block
    var count2: Self.Block
    var x: Self.Block
    var y: Self.Block
    var xy: Self.Block
    var xx: Self.Block
    var yy: Self.Block

    @staticmethod
    @always_inline
    def zero() -> Self:
        var zero = Self.Block(0)
        return Self(zero, zero, zero, zero, zero, zero, zero, zero)

    @always_inline
    def update[
        track_weight: Bool
    ](
        mut self,
        a: Self.Block,
        b: Self.Block,
        alpha: Self.Block,
        decay: Self.Block,
        minimum_weight: Self.Block,
    ) -> Self.Block:
        var one = Self.Block(1)
        var nan = Self.Block(nan_or_zero[Self.dtype]())
        var missing = isnan(a)
        comptime if Self.kind != EXP_COUNT:
            missing = missing | isnan(b)

        comptime if track_weight:
            self.weight *= decay
        self.count *= decay
        comptime if Self.kind != EXP_COUNT:
            self.count2 *= decay * decay
            self.x *= decay
            self.y *= decay
            self.xy *= decay
            comptime if Self.kind == EXP_CORR:
                self.xx *= decay
                self.yy *= decay

        # Scalar inputs can skip arithmetic on missing samples. For full
        # tiles the select keeps each lane's recurrence independent.
        comptime if Self.kind == EXP_COUNT and not track_weight:
            self.count += missing.select(Self.Block(0), one)
            return self.count
        elif Self.width == 1:
            if not missing:
                comptime if track_weight:
                    self.weight += alpha
                self.count += one
                comptime if Self.kind != EXP_COUNT:
                    self.count2 += one
                    self.x += a
                    self.y += b
                    self.xy += a * b
                    comptime if Self.kind == EXP_CORR:
                        self.xx += a * a
                        self.yy += b * b
        else:
            comptime if track_weight:
                self.weight = missing.select(self.weight, self.weight + alpha)
            self.count = missing.select(self.count, self.count + one)
            comptime if Self.kind != EXP_COUNT:
                self.count2 = missing.select(self.count2, self.count2 + one)
                self.x = missing.select(self.x, self.x + a)
                self.y = missing.select(self.y, self.y + b)
                self.xy = missing.select(self.xy, self.xy + a * b)
                comptime if Self.kind == EXP_CORR:
                    self.xx = missing.select(self.xx, self.xx + a * a)
                    self.yy = missing.select(self.yy, self.yy + b * b)

        var valid = SIMD[DType.bool, Self.width](fill=True)
        comptime if track_weight:
            valid = self.weight.ge(minimum_weight)
        comptime if Self.kind == EXP_COUNT:
            return valid.select(self.count, nan)
        else:
            valid = valid & self.count.ne(Self.Block(0))
            comptime if Self.width == 1:
                if not valid:
                    return nan
            var bias = one - self.count2 / (self.count * self.count)
            valid = valid & bias.gt(Self.Block(0))
            comptime if Self.width == 1:
                if not valid:
                    return nan
            var cross = self.xy - self.x * self.y / self.count
            comptime if Self.kind == EXP_CORR:
                var var_a = self.xx - self.x * self.x / self.count
                var var_b = self.yy - self.y * self.y / self.count
                var denominator = sqrt(var_a * var_b)
                return (valid & denominator.gt(Self.Block(0))).select(
                    cross / denominator, nan
                )
            else:
                return valid.select((cross / self.count) / bias, nan)


@always_inline
def _exp_cores[
    dtype: DType,
    kind: Int,
    width: Int,
    scalar_alpha: Bool,
    contiguous: Bool,
    Alpha: CoreSpecProtocol,
    track_weight: Bool = True,
](
    a: MovingInput[dtype],
    b: MovingInput[dtype],
    alpha: CoreView[dtype, False, Alpha, True],
    mut output: MovingOutput[dtype],
    cores: Int,
    min_weight: Float64,
):
    comptime Block = SIMD[dtype, width]
    var a_ptr = a.read_ptr()
    var b_ptr = b.read_ptr()
    var alpha_ptr = alpha.read_ptr()
    var destination = output.write_ptr()
    var minimum_weight = Block(Scalar[dtype](min_weight))
    var a_step = 1 if contiguous else a.core_step
    var b_step = 1 if contiguous else b.core_step
    var alpha_step = 1 if contiguous else alpha.core_step
    var weight = Block(0)
    var decay = Block(0)
    comptime if scalar_alpha:
        weight = Block(alpha_ptr[])
        decay = Block(1) - weight

    for column in range(0, cores, width):
        var state = ExpMoments[dtype, width, kind].zero()
        var a_offset = column
        var b_offset = column
        var alpha_offset = 0
        for i in range(a.length):
            var x = a_ptr.unsafe_load[width=width](a_offset)
            var y = Block(0)
            comptime if kind != EXP_COUNT:
                y = b_ptr.unsafe_load[width=width](b_offset)
            comptime if not scalar_alpha:
                weight = alpha_ptr.unsafe_load[width=width](alpha_offset)
                decay = Block(1) - weight
                alpha_offset += alpha_step
            var result = state.update[track_weight](
                x, y, weight, decay, minimum_weight
            )
            comptime for lane in range(width):
                destination[
                    unsafe_offset=(column + lane) * a.length + i
                ] = result[lane]
            a_offset += a_step
            b_offset += b_step


@fieldwise_init
struct ExpMomentsKernel[dtype: DType, kind: Int, scalar_alpha: Bool](
    GUFuncKernel,
    ImplicitlyCopyable,
):
    comptime Alpha = CoreSpec[] if Self.scalar_alpha else CoreSpec[Dim[0]]
    comptime AlphaTensor = CoreView[Self.dtype, False, Self.Alpha, True]
    comptime Unary = Tuple[
        MovingInput[Self.dtype], Self.AlphaTensor, MovingOutput[Self.dtype]
    ]
    comptime Binary = Tuple[
        MovingInput[Self.dtype],
        MovingInput[Self.dtype],
        Self.AlphaTensor,
        MovingOutput[Self.dtype],
    ]
    comptime Signature = Self.Unary if Self.kind == EXP_COUNT else Self.Binary
    var min_weight: Float64

    @staticmethod
    @always_inline
    def as_pair(tensors: Self.Signature) -> Self.Binary:
        comptime if Self.kind == EXP_COUNT:
            var a, alpha, output = rebind[Self.Unary](tensors)
            return (a, a, alpha, output)
        else:
            return rebind[Self.Binary](tensors)

    @always_inline
    def _run[
        width: Int, contiguous: Bool
    ](self, tensors: Self.Binary, cores: Int):
        var a, b, alpha, output = tensors
        comptime if Self.scalar_alpha:
            var value = alpha.read_ptr()[]
            # With decay in [0, 1], the eligibility weight starts at zero
            # and stays nonnegative, so a nonpositive gate always passes.
            if self.min_weight <= 0.0 and value >= 0.0 and value <= 1.0:
                _exp_cores[
                    Self.dtype,
                    Self.kind,
                    width,
                    True,
                    contiguous,
                    Self.Alpha,
                    False,
                ](a, b, alpha, output, cores, self.min_weight)
                return
        _exp_cores[
            Self.dtype,
            Self.kind,
            width,
            Self.scalar_alpha,
            contiguous,
            Self.Alpha,
        ](a, b, alpha, output, cores, self.min_weight)

    @always_inline
    def __call__(mut self, tensors: Self.Signature):
        var pair = Self.as_pair(tensors)
        var a, b, alpha, _ = pair
        if a.core_step == 1 and b.core_step == 1 and alpha.core_step == 1:
            self._run[1, True](pair, 1)
        else:
            self._run[1, False](pair, 1)

    @staticmethod
    def preferred_batch_multiple() -> Int:
        return simd_width_of[Self.dtype]() if Self.scalar_alpha else 0

    def run_batch[N: Int](mut self, batch: CoreBatch[Self.Signature, N]) -> Int:
        comptime if Self.scalar_alpha:
            comptime width = simd_width_of[Self.dtype]()
            var pair = Self.as_pair(batch.first)
            var a, _, _, output = pair
            var consumed = batch.adjacent_tiles(
                width, a.core_step, output.length
            )
            if consumed == 0 or batch.outer_step[N - 2] != 0:
                return 0
            comptime if Self.kind != EXP_COUNT:
                if batch.outer_step[1] != 1:
                    return 0
            self._run[width, False](pair, consumed)
            return consumed
        else:
            return 0
