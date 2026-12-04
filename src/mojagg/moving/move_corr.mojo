"""NaN-aware trailing moving correlation."""

from mojagg.moving.moving_helpers import ROLL_CORR, RollingKernel

comptime MoveCorrKernel[dtype: DType] = RollingKernel[dtype, ROLL_CORR]
