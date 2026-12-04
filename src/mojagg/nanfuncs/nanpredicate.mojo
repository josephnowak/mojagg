"""Short-circuit scans shared by allnan and anynan."""

from std.math import isnan
from std.sys import size_of
from std.sys.info import simd_width_of

from mojagg.drivers.guvectorize import (
    CoreSpec,
    CoreView,
    Dim,
    DispatchPolicy,
    Flat,
    GUFuncSchedule,
    GUVectorizePlan,
    outer_offset,
)

comptime PredicateInput[dtype: DType] = CoreView[
    dtype, False, CoreSpec[Flat[Dim[0]]], True
]
comptime PredicateOutput = CoreView[DType.bool, True, CoreSpec[]]
comptime PROBE_PER_CORE = 64
comptime PROBE_BUDGET = 2048


@always_inline
def match_extent[
    dtype: DType, match_nan: Bool
](
    pointer: Pointer[mut=False, Scalar[dtype], ImmUntrackedOrigin],
    n: Int,
    step: Int,
) -> Int:
    """Return the size of the first matching prefix, or zero if none."""
    comptime if not dtype.is_floating_point():
        return 1 if not match_nan and n != 0 else 0
    else:
        if step != 1:
            var offset = 0
            var count = min(n, 1) if step == 0 else n
            for i in range(count):
                if isnan(pointer[unsafe_offset=offset]) == match_nan:
                    return i + 1
                offset += step
            return 0

        # anynan must commonly scan a clean core, whereas allnan
        # usually stops at the first non-NaN.
        comptime width = simd_width_of[dtype]() * (4 if match_nan else 1)
        var vector_end = n - n % width
        for i in range(0, vector_end, width):
            var missing = isnan(pointer.unsafe_load[width=width](i))
            comptime if match_nan:
                if missing.reduce_or():
                    return i + width
            else:
                if not missing.reduce_and():
                    return i + width
        for i in range(vector_end, n):
            if isnan(pointer[unsafe_offset=i]) == match_nan:
                return i + 1
        return 0


struct PredicateSchedule[dtype: DType, match_nan: Bool](GUFuncSchedule):
    @staticmethod
    def workers[
        N: Int
    ](
        plan: GUVectorizePlan[N], policy: DispatchPolicy, first_address: Int
    ) -> Int:
        var workers = policy.effective_workers(
            plan.outer_count, plan.input_work
        )
        comptime if not Self.dtype.is_floating_point():
            return 1
        else:
            var operand = plan.operands[0].copy()
            if (
                workers == 1
                or operand.core_requires_copy
                or operand.core_length <= PROBE_PER_CORE
                or plan.outer_count > PROBE_BUDGET
            ):
                return workers
            var budget = PROBE_BUDGET
            for outer in range(plan.outer_count):
                if budget <= 0:
                    return workers
                var address = first_address + (
                    outer_offset(operand, outer) * size_of[Scalar[Self.dtype]]()
                )
                var inspected = match_extent[Self.dtype, Self.match_nan](
                    Pointer[mut=False, Scalar[Self.dtype], ImmUntrackedOrigin](
                        unsafe_from_address=address
                    ),
                    min(PROBE_PER_CORE, budget),
                    operand.core_step,
                )
                if inspected == 0:
                    return workers
                budget -= inspected
            return 1


@always_inline
def predicate_interleaved[
    dtype: DType, match_nan: Bool
](
    values: PredicateInput[dtype], mut output: PredicateOutput, cores: Int
) -> Int:
    """Scan adjacent slices together when each row can be loaded as one SIMD."""
    comptime if not dtype.is_floating_point():
        return 0
    else:
        comptime width = simd_width_of[dtype]()
        var consumed = cores - cores % width
        var source = values.read_ptr()
        var destination = output.write_ptr()
        for column in range(0, consumed, width):
            var found = SIMD[DType.bool, width](fill=False)
            var offset = column
            for _ in range(values.length):
                var missing = isnan(source.unsafe_load[width=width](offset))
                comptime if match_nan:
                    found |= missing
                else:
                    found |= ~missing
                if found.reduce_and():
                    break
                offset += values.core_step
            comptime if match_nan:
                destination.unsafe_store[width=width](column, found)
            else:
                destination.unsafe_store[width=width](column, ~found)
        return consumed
