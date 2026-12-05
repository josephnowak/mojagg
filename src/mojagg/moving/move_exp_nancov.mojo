"""NaN-aware exponentially weighted moving covariance."""

from mojagg.moving.exp_moments import EXP_COV, ExpMomentsKernel

comptime MoveExpNanCovKernel[dtype: DType] = ExpMomentsKernel[
    dtype, EXP_COV, False
]
comptime MoveExpNanCovScalarKernel[dtype: DType] = ExpMomentsKernel[
    dtype, EXP_COV, True
]
