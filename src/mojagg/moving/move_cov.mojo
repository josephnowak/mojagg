"""NaN-aware trailing moving covariance."""

from mojagg.moving.moving_helpers import ROLL_COV, RollingKernel

comptime MoveCovKernel[dtype: DType] = RollingKernel[dtype, ROLL_COV]
