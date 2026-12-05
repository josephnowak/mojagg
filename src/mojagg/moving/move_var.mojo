"""NaN-aware trailing moving variance and standard deviation."""

from mojagg.moving.moving_helpers import ROLL_STD, ROLL_VAR, RollingKernel

comptime MoveVarKernel[dtype: DType, take_sqrt: Bool] = RollingKernel[
    dtype, ROLL_STD if take_sqrt else ROLL_VAR
]
comptime MoveStdKernel[dtype: DType] = MoveVarKernel[dtype, True]
