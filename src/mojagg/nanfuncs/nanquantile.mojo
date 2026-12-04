"""NaN quantile/median operation for the guvectorize driver.

The driver reserves worker-local storage for compacted values and order indices.
Sorting mutates that storage, not the borrowed input.
"""

from std.builtin.sort import partition, sort
from std.collections import Span
from std.collections import Array
from std.math import isinf, isnan, min
from std.sys import size_of

from mojagg.core.numeric import nan_or_zero
from mojagg.drivers.guvectorize import (
    CoreSpec,
    Dim,
    Flat,
    CoreView,
    GUFuncKernel,
    GUFuncSchedule,
    GUVectorizePlan,
    align_up_64,
)


comptime QUANTILE_DIM = 1

# Selection beats a full ordering only while few order statistics are needed.
# Measured with benchmarks/quantile_select.mojo (-O3, --mcpu x86-64-v3, f64,
# sort_ns / select_ns, restore cost removed):
#
#   unique indices | 1024   2048   16384  262144  1048576
#   ---------------+---------------------------------------
#   2  (1 q)       | 0.88   1.57   1.76   2.88    2.60
#   4  (2 q)       | 0.89   1.35   1.13   1.69    1.88
#   6  (3 q)       | 0.91   1.20   1.03   1.75    1.63
#   10 (5 q)       | 0.61   0.71   1.07   1.24    1.33
#   18 (9 q)       | 0.56   0.56   0.76   1.08    1.20
#   38 (19 q)      | 0.41   0.49   0.60   0.89    0.92
#
# The tiers below keep selection only where it measured faster; every other
# shape still takes the single sort, which stays optimal for many quantiles.
comptime SELECT_MAX_INDICES = 20
comptime SELECT_MIN_LENGTH_SMALL = 2048
comptime SELECT_MIN_LENGTH_MEDIUM = 16384
comptime SELECT_MIN_LENGTH_LARGE = 262144
# Bisecting recursion over at most SELECT_MAX_INDICES positions never nests
# deeper than ceil(log2(20)) + 1 = 6 frames, so the explicit stack cannot spill.
comptime SELECT_STACK_SLOTS = 16


@always_inline
def partition_kth[
    dtype: DType, origin: MutOrigin
](span: Span[Scalar[dtype], origin], k: Int):
    """Partition a span around one requested order statistic."""

    def cmp(x: Scalar[dtype], y: Scalar[dtype]) -> Bool:
        return x < y

    partition(span, k, cmp)


@always_inline
def value_pointer[
    dtype: DType
](base: Int, offset: Int) -> Pointer[
    mut=True, Scalar[dtype], MutUntrackedOrigin
]:
    return Pointer[mut=True, Scalar[dtype], MutUntrackedOrigin](
        unsafe_from_address=base + offset * size_of[Scalar[dtype]]()
    )


@always_inline
def index_pointer(
    base: Int, offset: Int
) -> Pointer[mut=True, Int64, MutUntrackedOrigin]:
    return Pointer[mut=True, Int64, MutUntrackedOrigin](
        unsafe_from_address=base + offset * size_of[Int64]()
    )


@always_inline
def insert_index(index_base: Int, count: Int, candidate: Int) -> Int:
    """Insert one rank into an ascending, deduplicated index list."""
    var position = count
    while position > 0 and Int(index_pointer(index_base, position - 1)[]) > (
        candidate
    ):
        position -= 1
    if (
        position > 0
        and Int(index_pointer(index_base, position - 1)[]) == candidate
    ):
        return count
    for shift in range(count, position, -1):
        index_pointer(index_base, shift)[] = index_pointer(
            index_base, shift - 1
        )[]
    index_pointer(index_base, position)[] = Int64(candidate)
    return count + 1


@always_inline
def endpoint_value[dtype: DType](value: Float64) -> Scalar[dtype]:
    """Result for a rank whose floor and ceil indices coincide.

    numbagg evaluates ``floor + 0 * (ceil - floor)`` unconditionally, which is
    ``0 * (inf - inf) = NaN`` when the endpoint is infinite.  The finite case
    reduces to the endpoint itself, so only the infinite case is special.
    """
    if isinf(value):
        return nan_or_zero[dtype]()
    return Scalar[dtype](value)


@always_inline
def prefers_selection(valid_count: Int, index_count: Int) -> Bool:
    """Choose multi-kth selection over a full sort from benchmark tiers."""
    if index_count == 0 or index_count > SELECT_MAX_INDICES:
        return False
    if index_count <= 8:
        return valid_count >= SELECT_MIN_LENGTH_SMALL
    if index_count <= 12:
        return valid_count >= SELECT_MIN_LENGTH_MEDIUM
    return valid_count >= SELECT_MIN_LENGTH_LARGE


def multi_select[
    dtype: DType
](buf_base: Int, valid_count: Int, index_base: Int, index_count: Int):
    """Place every requested order statistic without ordering the rest.

    This is the Mojo spelling of ``np.partition(arr, kth=unique_indices)``:
    partition around the middle requested index, then recurse into the two
    sub-ranges that still hold requested indices.  Bisecting the index list
    keeps the cost at O(n log index_count) instead of O(n * index_count).
    """
    if index_count == 0 or valid_count <= 1:
        return

    var stack = Array[Int, 4 * SELECT_STACK_SLOTS](fill=0)
    var depth = 0

    @always_inline
    def push(k_begin: Int, k_end: Int, lo: Int, hi: Int) {mut stack, mut depth}:
        if k_begin >= k_end or hi - lo <= 1:
            return
        var slot = depth * 4
        stack[slot] = k_begin
        stack[slot + 1] = k_end
        stack[slot + 2] = lo
        stack[slot + 3] = hi
        depth += 1

    push(0, index_count, 0, valid_count)
    while depth > 0:
        depth -= 1
        var slot = depth * 4
        var k_begin = stack[slot]
        var k_end = stack[slot + 1]
        var lo = stack[slot + 2]
        var hi = stack[slot + 3]
        var mid = k_begin + (k_end - k_begin) // 2
        var k = Int(index_pointer(index_base, mid)[])
        partition_kth[dtype](
            Span(unsafe_ptr=value_pointer[dtype](buf_base, lo), length=hi - lo),
            k - lo,
        )
        # buf[k] is final, everything left of it is <=, everything right >=.
        push(k_begin, mid, lo, k)
        push(mid + 1, k_end, k + 1, hi)


struct QuantileSchedule(GUFuncSchedule):
    @staticmethod
    def work[N: Int](plan: GUVectorizePlan[N]) -> Int:
        var n = plan.operands[0].core_length
        var q = plan.operands[1].core_length
        if q <= 1:
            return n if q == 1 else 0
        var levels = 0
        var remaining = n
        while remaining > 0:
            levels += 1
            remaining >>= 1
        return n * levels


struct NanQuantileKernel[dtype: DType](GUFuncKernel, ImplicitlyCopyable):
    """Selection- or sort-based quantiles over one prepared core span."""

    comptime Quantiles = CoreView[
        DType.float64, False, CoreSpec[Dim[QUANTILE_DIM]], True
    ]
    comptime Signature = Tuple[
        CoreView[
            Self.dtype,
            False,
            CoreSpec[Flat[Dim[0]]],
        ],
        Self.Quantiles,
        CoreView[
            Self.dtype,
            True,
            CoreSpec[Dim[QUANTILE_DIM]],
        ],
    ]
    comptime Schedule = QuantileSchedule

    var workspace: Int

    def __init__(out self):
        self.workspace = 0

    @staticmethod
    @always_inline
    def value_bytes(n: Int) -> Int:
        return align_up_64(n * size_of[Scalar[Self.dtype]]())

    @staticmethod
    def workspace_bytes[N: Int](plan: GUVectorizePlan[N]) -> Int:
        var n = plan.operands[0].core_length
        var q = plan.operands[1].core_length
        if n == 0 or q == 0:
            return 0
        var index_bytes = 2 * q * size_of[Int64]() if q > 1 else 0
        return Self.value_bytes(n) + index_bytes

    def bind_workspace(mut self, address: Int):
        self.workspace = address

    def _compute_quantiles(
        self,
        buf_base: Int,
        input_length: Int,
        valid_count: Int,
        quantiles: Self.Quantiles,
        out_ptr: Pointer[mut=True, Scalar[Self.dtype], _],
    ):
        var buf = value_pointer[Self.dtype](buf_base, 0)
        if valid_count == 0:
            for m in range(quantiles.length):
                out_ptr[unsafe_offset=m] = nan_or_zero[Self.dtype]()
            return

        var q_p = quantiles.read_ptr()
        if quantiles.length == 1:
            var q = q_p[unsafe_offset=0]
            if isnan(q):
                out_ptr[unsafe_offset=0] = nan_or_zero[Self.dtype]()
                return

            var rank = Float64(valid_count - 1) * q
            var low = Int(rank)
            var high = min(low + 1, valid_count - 1)
            partition_kth[Self.dtype](
                Span(unsafe_ptr=buf, length=valid_count), low
            )
            var v_low = Float64(buf[unsafe_offset=low])
            if high == low:
                out_ptr[unsafe_offset=0] = endpoint_value[Self.dtype](v_low)
            else:
                var v_high_value = buf[unsafe_offset=low + 1]
                for j in range(low + 2, valid_count):
                    if buf[unsafe_offset=j] < v_high_value:
                        v_high_value = buf[unsafe_offset=j]
                var v_high = Float64(v_high_value)
                var frac = rank - Float64(low)
                out_ptr[unsafe_offset=0] = Scalar[Self.dtype](
                    v_low + frac * (v_high - v_low)
                )
            return

        if quantiles.length == 0:
            return

        # NaNs were compacted out by apply, so the order statistics can be
        # taken from the whole valid span.  Collect the floor and ceil ranks
        # first: their count decides whether selecting those few positions
        # beats ordering everything.
        var index_base = buf_base + Self.value_bytes(input_length)
        var index_count = 0
        for m in range(quantiles.length):
            var q = q_p[unsafe_offset=m * quantiles.core_step]
            if isnan(q):
                continue
            var rank = Float64(valid_count - 1) * q
            var low = Int(rank)
            index_count = insert_index(index_base, index_count, low)
            index_count = insert_index(
                index_base, index_count, min(low + 1, valid_count - 1)
            )

        if prefers_selection(valid_count, index_count):
            multi_select[Self.dtype](
                buf_base, valid_count, index_base, index_count
            )
        else:
            sort(Span(unsafe_ptr=buf, length=valid_count))

        for m in range(quantiles.length):
            var q = q_p[unsafe_offset=m * quantiles.core_step]
            if isnan(q):
                out_ptr[unsafe_offset=m] = nan_or_zero[Self.dtype]()
            else:
                var rank = Float64(valid_count - 1) * q
                var low = Int(rank)
                var high = min(low + 1, valid_count - 1)
                var frac = rank - Float64(low)
                var v_low = Float64(buf[unsafe_offset=low])
                if high == low:
                    out_ptr[unsafe_offset=m] = endpoint_value[Self.dtype](v_low)
                else:
                    var v_high = Float64(buf[unsafe_offset=high])
                    out_ptr[unsafe_offset=m] = Scalar[Self.dtype](
                        v_low + frac * (v_high - v_low)
                    )

    @always_inline
    def __call__(mut self, tensors: Self.Signature):
        var input, quantiles, output = tensors
        if quantiles.length == 0:
            return
        if input.length == 0:
            var result = output.write_span()
            for i in range(len(result)):
                result[i] = nan_or_zero[Self.dtype]()
            return
        var source = input.read_span()
        var scratch = value_pointer[Self.dtype](self.workspace, 0)
        var valid_count = 0
        for i in range(len(source)):
            var value = source.unsafe_ptr()[unsafe_offset=i]
            if not isnan(value):
                scratch[unsafe_offset=valid_count] = value
                valid_count += 1
        self._compute_quantiles(
            self.workspace,
            input.length,
            valid_count,
            quantiles,
            output.write_span().unsafe_ptr(),
        )
