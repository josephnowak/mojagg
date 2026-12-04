"""NaN-aware exponentially weighted moving correlation."""

from mojagg.moving.exp_moments import EXP_CORR, ExpMomentsKernel

comptime MoveExpNanCorrKernel[dtype: DType] = ExpMomentsKernel[
    dtype, EXP_CORR, False
]
comptime MoveExpNanCorrScalarKernel[dtype: DType] = ExpMomentsKernel[
    dtype, EXP_CORR, True
]
