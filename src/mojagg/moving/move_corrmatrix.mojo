"""NaN-aware trailing moving correlation matrices."""

from std.collections import Span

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
    _leading_rows_shift,
    _move_corr_pair,
    _move_corr_pair_full_final,
)


struct MoveCorrMatrixKernel[dtype: DType](GUFuncKernel, ImplicitlyCopyable):
    """SIMD-driver-compatible ``(m,n) -> (m,n,n)`` rolling correlation."""

    comptime Signature = Tuple[
        CoreView[Self.dtype, False, CoreSpec[Dim[0], Dim[1]]],
        CoreView[
            Self.dtype,
            True,
            CoreSpec[Dim[0], Dim[1], Dim[1]],
        ],
    ]

    var rows: MovingMatrixRows
    var window: Int
    var min_count: Int

    def __init__(out self, window: Int, min_count: Int):
        self.rows = MovingMatrixRows(0, 0, 1)
        self.window = window
        self.min_count = min_count

    def prepare[
        N: Int
    ](mut self, plan: GUVectorizePlan[N], policy: DispatchPolicy):
        self.rows = MovingMatrixRows.from_plan[N](plan, policy)

    @always_inline
    def __call__(mut self, tensors: Self.Signature):
        var input, output = tensors
        var source = input.read_span()
        var destination = output.write_span()
        var n_obs = self.rows.n_obs
        var n_vars = self.rows.n_vars
        var window = self.window
        var min_count = self.min_count
        var leading_rows = min(window, max(min_count, 1))

        def row(
            i: Int,
        ) {
            imm source,
            imm destination,
            imm n_obs,
            imm n_vars,
            imm window,
            imm min_count,
            imm leading_rows,
        }:
            var shift_i: Float64
            if leading_rows == n_obs:
                shift_i = _first_observation_shift[Self.dtype](
                    source, n_obs, n_vars, i
                )
            else:
                shift_i = _leading_rows_shift[Self.dtype](
                    source, n_obs, n_vars, i, leading_rows
                )
            for j in range(i, n_vars):
                var shift_j: Float64
                if leading_rows == n_obs:
                    shift_j = _first_observation_shift[Self.dtype](
                        source, n_obs, n_vars, j
                    )
                else:
                    shift_j = _leading_rows_shift[Self.dtype](
                        source, n_obs, n_vars, j, leading_rows
                    )
                _move_corr_pair[Self.dtype](
                    source,
                    destination,
                    n_obs,
                    n_vars,
                    i,
                    j,
                    window,
                    min_count,
                    shift_i,
                    shift_j,
                )
                if leading_rows == n_obs:
                    _move_corr_pair_full_final[Self.dtype](
                        source,
                        destination,
                        n_obs,
                        n_vars,
                        i,
                        j,
                        min_count,
                        shift_i,
                        shift_j,
                    )

        self.rows.for_each(row)
