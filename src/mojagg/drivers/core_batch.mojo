"""A run of prepared cores with a constant outer step per operand."""

from std.collections import Array


@always_inline
def adjacent_tiles(
    count: Int,
    width: Int,
    core_step: Int,
    input_step: Int,
    output_step: Int,
    output_length: Int,
) -> Int:
    if (
        count < width
        or core_step <= 1
        or input_step != 1
        or output_step != output_length
    ):
        return 0
    return count - count % width


@fieldwise_init
struct CoreBatch[Views: Copyable & Deinitable, N: Int]:
    var first: Self.Views
    var count: Int
    var outer_step: Array[Int, Self.N]

    @always_inline
    def adjacent_tiles(
        self, width: Int, core_step: Int, output_length: Int
    ) -> Int:
        """Return the full-tile prefix for the usual adjacent-input/output path.

        Kernels with extra inputs check their outer steps separately.
        """
        return adjacent_tiles(
            self.count,
            width,
            core_step,
            self.outer_step[0],
            self.outer_step[Self.N - 1],
            output_length,
        )
