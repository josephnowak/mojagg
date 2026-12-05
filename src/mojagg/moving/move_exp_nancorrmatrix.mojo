"""NaN-aware exponentially weighted moving correlation matrices."""

from mojagg.drivers.guvectorize import (
    CoreSpec,
    Dim,
    CoreView,
    DispatchPolicy,
    GUFuncKernel,
    GUVectorizePlan,
)
from mojagg.moving.moving_matrix_helpers import (
    MovingMatrixRows,
    _first_observation_shift,
    _move_exp_corr_pair,
)


struct MoveExpNanCorrMatrixKernel[dtype: DType](
    GUFuncKernel, ImplicitlyCopyable
):
    """SIMD-driver-compatible ``(m,n), (m,n) -> (m,n,n)`` correlation."""

    comptime Signature = Tuple[
        CoreView[Self.dtype, False, CoreSpec[Dim[0], Dim[1]]],
        CoreView[Self.dtype, False, CoreSpec[Dim[0], Dim[1]]],
        CoreView[
            Self.dtype,
            True,
            CoreSpec[Dim[0], Dim[1], Dim[1]],
        ],
    ]

    var rows: MovingMatrixRows
    var min_weight: Float64

    def __init__(out self, min_weight: Float64):
        self.rows = MovingMatrixRows(0, 0, 1)
        self.min_weight = min_weight

    def prepare[
        N: Int
    ](mut self, plan: GUVectorizePlan[N], policy: DispatchPolicy):
        self.rows = MovingMatrixRows.from_plan[N](plan, policy)

    @always_inline
    def __call__(mut self, tensors: Self.Signature):
        var input, alpha, output = tensors
        var source = input.read_span()
        var alphas = alpha.read_span()
        var destination = output.write_span()
        var n_obs = self.rows.n_obs
        var n_vars = self.rows.n_vars
        var min_weight = self.min_weight

        def row(
            i: Int,
        ) {
            imm source,
            imm alphas,
            imm destination,
            imm n_obs,
            imm n_vars,
            imm min_weight,
        }:
            var shift_i = _first_observation_shift[Self.dtype](
                source, n_obs, n_vars, i
            )
            for j in range(i, n_vars):
                var shift_j = _first_observation_shift[Self.dtype](
                    source, n_obs, n_vars, j
                )
                _move_exp_corr_pair[Self.dtype](
                    source,
                    alphas,
                    destination,
                    n_obs,
                    n_vars,
                    i,
                    j,
                    min_weight,
                    shift_i,
                    shift_j,
                )

        self.rows.for_each(row)
