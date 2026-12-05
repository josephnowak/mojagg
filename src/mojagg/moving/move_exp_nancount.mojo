"""NaN-aware exponentially weighted moving count."""

from mojagg.moving.exp_moments import EXP_COUNT, ExpMomentsKernel

comptime MoveExpNanCountKernel[dtype: DType] = ExpMomentsKernel[
    dtype, EXP_COUNT, False
]
comptime MoveExpNanCountScalarKernel[dtype: DType] = ExpMomentsKernel[
    dtype, EXP_COUNT, True
]
