"""Runtime metadata shared by the ``guvectorize`` planner and tensor views.

The driver intentionally uses inline arrays. A plan is built once per native
call and records the logical layout after core axes have been selected.
Execution can then compute outer addresses and
decide whether a read core needs scratch without consulting Python or walking
dynamic collections.
"""

from std.collections import Array


comptime MAX_RANK = 8
comptime DimArray = Array[Int, MAX_RANK]


@always_inline
def align_up_64(value: Int) -> Int:
    return ((value + 63) // 64) * 64


@fieldwise_init
struct OperandPlan(Copyable):
    """Runtime address and axis metadata for one tensor operand.

    ``core_shape``/``core_stride`` and ``outer_shape``/``outer_stride`` are in
    logical order. ``outer_shape`` is replaced by the right-aligned common
    broadcast shape after all input plans have been inspected. Output plans
    must match that shape exactly; input singleton or missing dimensions get a
    zero outer stride and are reused by broadcasting.
    """

    var core_rank: Int
    var outer_rank: Int
    var core_length: Int
    var outer_count: Int
    var core_shape: DimArray
    var core_stride: DimArray
    var outer_shape: DimArray
    var outer_stride: DimArray
    var core_step: Int
    var core_requires_copy: Bool

    @staticmethod
    def empty() -> Self:
        """Construct the zero metadata value used to initialize plans."""

        return Self(
            0,
            0,
            0,
            0,
            DimArray(fill=0),
            DimArray(fill=0),
            DimArray(fill=0),
            DimArray(fill=0),
            1,
            False,
        )


@fieldwise_init
struct GUVectorizePlan[N: Int](Copyable):
    """The executable domain; physical output metadata stays in OperandMeta."""

    var outer_rank: Int
    var outer_count: Int
    var outer_shape: DimArray
    var operands: Array[OperandPlan, Self.N]
    var input_work: Int

    @always_inline
    def inner_extent(self) -> Int:
        return (
            self.outer_shape[self.outer_rank - 1] if self.outer_rank > 0 else 1
        )

    @always_inline
    def inner_step(self, operand: Int) -> Int:
        return self.operands[operand].outer_stride[max(0, self.outer_rank - 1)]


@always_inline
def outer_offset(plan: OperandPlan, flat_outer: Int) -> Int:
    """Convert a flat common outer index to an operand element offset."""
    var remaining = flat_outer
    var offset = 0
    for axis in range(plan.outer_rank - 1, 0, -1):
        var coordinate = remaining % plan.outer_shape[axis]
        remaining //= plan.outer_shape[axis]
        offset += coordinate * plan.outer_stride[axis]
    return offset + remaining * plan.outer_stride[0]
