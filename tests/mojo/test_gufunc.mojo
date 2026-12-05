"""Behavioral tests for the combined-signature guvectorize driver."""

from std.atomic import Atomic
from std.collections import Array
from std.memory import alloc, dealloc
from std.memory.alloc import Layout
from std.math import isnan
from std.sys.info import simd_width_of
from std.testing import assert_equal, assert_raises

from mojagg.drivers.guvectorize import (
    AnyCoreView,
    AxisSpec,
    CoreBatch,
    CoreBindings,
    CoreSpec,
    CoreSplit,
    CoreView,
    Dim,
    DimArray,
    FixedDim,
    Flat,
    GUFuncKernel,
    GUVectorizePlan,
    OperandMeta,
    DispatchPolicy as VectorizeDispatchPolicy,
    guvectorize,
    plan_signature,
    signature_specs,
)
from mojagg.core.numeric import nan_or_zero
from mojagg.core.vectorize import vectorize_no_evl
from mojagg.groupby.nancount import GroupNanCount
from mojagg.moving.move_covmatrix import MoveCovMatrixKernel
from mojagg.moving.move_sum import MoveSumKernel
from mojagg.moving.moving_matrix_helpers import MovingMatrixRows
from mojagg.nanfuncs.nancovmatrix import NanCovOp
from mojagg.nanfuncs.nanmatrix import MatrixSchedule
from mojagg.nanfuncs.nansum import NanSum


def run_planned[
    Operation: GUFuncKernel,
    *Args: AnyCoreView,
    N: Int,
](
    var operation: Operation,
    var views: Tuple[*Args],
    var meta: Array[OperandMeta, N],
    policy: VectorizeDispatchPolicy,
) raises:
    var plan = test_plan(views, meta)
    comptime for i in range(len(Args)):
        views[i].bind_address(meta[i].address, 0)
    guvectorize[Operation, *Args](
        operation^, views, rebind[GUVectorizePlan[len(Args)]](plan), policy
    )


def test_plan[
    *Args: AnyCoreView, N: Int
](
    views: Tuple[*Args], mut meta: Array[OperandMeta, N]
) raises -> GUVectorizePlan[N]:
    comptime assert N == len(Args)
    return plan_signature(
        meta, signature_specs[*Args, N=N](), CoreBindings.empty()
    )


def bound_operand(
    address: Int, shape: DimArray, stride: DimArray, rank: Int, axes: AxisSpec
) -> OperandMeta:
    return OperandMeta(
        shape.copy(), stride.copy(), rank, address, True, axes.copy()
    )


struct MixedTupleTransform(GUFuncKernel, ImplicitlyCopyable):
    """Exercise a heterogeneous two-input/two-output native tuple.

    The second input deliberately has a stride-two core.  The operation still
    receives two one-dimensional contiguous read spans because guvectorize
    materializes that input into its worker scratch area before ``__call__``.
    """

    comptime Signature = Tuple[
        CoreView[DType.float32, False, CoreSpec[Dim[0]]],
        CoreView[DType.float64, False, CoreSpec[Dim[0]]],
        CoreView[DType.float64, True, CoreSpec[Dim[0]]],
        CoreView[DType.float32, True, CoreSpec[Dim[0]]],
    ]

    def __init__(out self):
        pass

    @always_inline
    def __call__(mut self, tensors: Self.Signature):
        var left_arg = tensors[0].copy()
        var right_arg = tensors[1].copy()
        var first_arg = tensors[2].copy()
        var second_arg = tensors[3].copy()
        var left = left_arg.read_span()
        var right = right_arg.read_span()
        var first = first_arg.write_span()
        var second = second_arg.write_span()
        for i in range(len(left)):
            var value = (
                Float64(left.unsafe_ptr()[unsafe_offset=i])
                + right.unsafe_ptr()[unsafe_offset=i]
            )
            first.unsafe_ptr()[unsafe_offset=i] = value
            second.unsafe_ptr()[unsafe_offset=i] = Float32(value)


struct CopyTupleOperation(GUFuncKernel, ImplicitlyCopyable):
    """Copy one logical core into a writable output core."""

    comptime Signature = Tuple[
        CoreView[DType.float64, False, CoreSpec[Flat[Dim[0]]]],
        CoreView[DType.float64, True, CoreSpec[Dim[0]]],
    ]

    def __init__(out self):
        pass

    @always_inline
    def __call__(mut self, tensors: Self.Signature):
        var source_arg = tensors[0].copy()
        var destination_arg = tensors[1].copy()
        var source = source_arg.read_span()
        var destination = destination_arg.write_span()
        for i in range(len(source)):
            destination.unsafe_ptr()[unsafe_offset=i] = source.unsafe_ptr()[
                unsafe_offset=i
            ]


@fieldwise_init
struct SharedTileOperation(GUFuncKernel, ImplicitlyCopyable):
    comptime Input = CoreView[DType.int32, False, CoreSpec[Dim[0]], True]
    comptime Output = CoreView[DType.int32, True, CoreSpec[Dim[0]]]
    comptime Signature = Tuple[Self.Input, Self.Input, Self.Output]

    @staticmethod
    def preferred_batch_multiple() -> Int:
        return 4

    def __call__(mut self, tensors: Self.Signature):
        var a, shared, output = tensors
        var destination = output.write_ptr()
        for i in range(a.length):
            var x = a.read_ptr()[unsafe_offset=i * a.core_step]
            var y = shared.read_ptr()[unsafe_offset=i * shared.core_step]
            destination[unsafe_offset=i] = -(x + y)

    def run_batch[N: Int](mut self, batch: CoreBatch[Self.Signature, N]) -> Int:
        var a, shared, output = batch.first
        var consumed = batch.adjacent_tiles(
            Self.preferred_batch_multiple(), a.core_step, output.length
        )
        if consumed == 0 or batch.outer_step[1] != 0:
            return 0
        var destination = output.write_ptr()
        for i in range(a.length):
            var y = shared.read_ptr()[unsafe_offset=i * shared.core_step]
            for col in range(consumed):
                var x = a.read_ptr()[unsafe_offset=i * a.core_step + col]
                destination[unsafe_offset=col * output.length + i] = x + y
        return consumed


def run_shared_tile_case(columns: Int, workers: Int, shared_step: Int) raises:
    comptime batches = 2
    comptime length = 2
    var size = batches * length * columns
    var source = alloc(Layout[Int32](count=size))
    var destination = alloc(Layout[Int32](count=size))
    var source_ptr = source.unsafe_ptr()
    var destination_ptr = destination.unsafe_ptr()
    for i in range(size):
        source_ptr[unsafe_offset=i] = Int32(i + 1)
        destination_ptr[unsafe_offset=i] = 0

    var shape = DimArray(fill=0)
    var stride = DimArray(fill=0)
    shape[0] = batches
    shape[1] = length
    shape[2] = columns
    stride[0] = length * columns
    stride[1] = columns
    stride[2] = 1
    var shared_stride = stride.copy()
    shared_stride[2] = shared_step
    var axis = DimArray(fill=0)
    axis[0] = 1
    var input_axes = AxisSpec(axis.copy(), 1)
    var meta = Array[OperandMeta, 3](fill=OperandMeta.empty())
    meta[0] = bound_operand(Int(source_ptr), shape, stride, 3, input_axes)
    meta[1] = bound_operand(
        Int(source_ptr), shape, shared_stride, 3, input_axes
    )
    shape[1] = columns
    shape[2] = length
    stride[1] = length
    axis[0] = 2
    meta[2] = bound_operand(
        Int(destination_ptr), shape, stride, 3, AxisSpec(axis^, 1)
    )
    try:
        run_planned[SharedTileOperation](
            SharedTileOperation(),
            SharedTileOperation.Signature(),
            meta^,
            VectorizeDispatchPolicy(workers, 1, 2),
        )
        for batch in range(batches):
            for col in range(columns):
                for i in range(length):
                    var base = (batch * length + i) * columns + 1
                    var expected = Int32(2 * base + col + col * shared_step)
                    if shared_step != 0 or col >= columns - columns % 4:
                        expected = -expected
                    var index = (batch * columns + col) * length + i
                    assert_equal(destination_ptr[unsafe_offset=index], expected)
    except e:
        dealloc(source^)
        dealloc(destination^)
        raise e
    dealloc(source^)
    dealloc(destination^)


def test_interleaved_shared_input_dispatch() raises:
    run_shared_tile_case(11, 1, 0)  # Scalar remainders between outer runs.
    run_shared_tile_case(12, 3, 0)  # Tile-aligned worker boundaries.
    run_shared_tile_case(12, 3, 1)  # Ineligible: the shared input varies.


struct WorkspaceOperation(GUFuncKernel, ImplicitlyCopyable):
    comptime Signature = Tuple[
        CoreView[DType.int64, False, CoreSpec[Dim[0]]],
        CoreView[DType.int64, True, CoreSpec[FixedDim[2]]],
    ]

    var workspace: Int

    def __init__(out self):
        self.workspace = 0

    @staticmethod
    def workspace_bytes[N: Int](plan: GUVectorizePlan[N]) -> Int:
        return 16

    def bind_workspace(mut self, address: Int):
        self.workspace = address

    def __call__(mut self, views: Self.Signature):
        var source, destination = views
        var input = source.read_span()
        var output = destination.write_span()
        var memory = Pointer[mut=True, Int64, MutUntrackedOrigin](
            unsafe_from_address=self.workspace
        )
        memory[unsafe_offset=0] = 37
        memory[unsafe_offset=1] = 59
        output[0] = Int64(self.workspace)
        output[1] = input[0] + input[1]


def test_workspace_alignment_and_isolation() raises:
    var source = Array[Int64, 16](fill=0)
    var destination = Array[Int64, 8](fill=0)
    var shape = DimArray(fill=0)
    shape[0] = 4
    shape[1] = 2
    var axes = AxisSpec.empty()
    axes.values[0] = 1
    axes.count = 1
    var stride = DimArray(fill=0)
    stride[0] = 4
    var out_stride = DimArray(fill=1)
    out_stride[0] = 2

    for step in [1, 2]:
        stride[1] = step
        for i in range(4):
            source[i * 4] = Int64(i)
            source[i * 4 + step] = Int64(10 * i)
        var meta = Array[OperandMeta, 2](fill=OperandMeta.empty())
        meta[0] = bound_operand(
            Int(Pointer(to=source[0])), shape, stride, 2, axes
        )
        meta[1] = bound_operand(
            Int(Pointer(to=destination[0])), shape, out_stride, 2, axes
        )
        run_planned(
            WorkspaceOperation(),
            WorkspaceOperation.Signature(),
            meta^,
            VectorizeDispatchPolicy(2, 0, 1),
        )
        assert_equal(destination[0] % 64, Int64(0))
        assert_equal(destination[4] % 64, Int64(0))
        assert_equal(destination[0], destination[2])
        assert_equal(destination[4], destination[6])
        assert_equal(abs(destination[0] - destination[4]) >= 64, True)
        for i in range(4):
            assert_equal(destination[i * 2 + 1], Int64(11 * i))


struct TestSplit(CoreSplit):
    comptime Input = CoreView[DType.int64, False, CoreSpec[Dim[0]], True]
    comptime Output = CoreView[DType.int64, True, CoreSpec[]]
    comptime Partial = Int64
    comptime block_elements = 4
    comptime min_elements = 0

    @staticmethod
    def accumulate(chunk: Self.Input) -> Int64:
        return Int64(chunk.length) + chunk.read_ptr()[]

    @staticmethod
    def merge(left: Int64, right: Int64) -> Int64:
        return left * 10 + right

    @staticmethod
    def finalize(partial: Int64, mut destination: Self.Output):
        destination.write_ptr()[] = partial


struct SplitProbeOperation(GUFuncKernel, ImplicitlyCopyable):
    comptime Split = TestSplit
    comptime Signature = Tuple[TestSplit.Input, TestSplit.Output]

    def __init__(out self):
        pass

    def __call__(mut self, views: Self.Signature):
        var _, output = views
        output.write_ptr()[] = -1


def test_split_uses_fixed_tree_and_honors_serial_override() raises:
    var source = Array[Int64, 34](fill=0)
    var destination = Array[Int64, 2](fill=0)
    var shape = DimArray(fill=1)
    shape[0] = 2
    shape[1] = 17
    var stride = DimArray(fill=1)
    stride[0] = 17
    var out_shape = DimArray(fill=2)
    var out_stride = DimArray(fill=1)
    var axes = AxisSpec.empty()
    axes.values[0] = 1
    axes.count = 1
    for row in range(2):
        for i in range(17):
            source[row * 17 + i] = Int64(i + row)
    for step in [1, -1]:
        stride[1] = step
        var first = 0 if step == 1 else 16
        var meta = Array[OperandMeta, 2](fill=OperandMeta.empty())
        meta[0] = bound_operand(
            Int(Pointer(to=source[first])), shape, stride, 2, axes
        )
        meta[1] = bound_operand(
            Int(Pointer(to=destination[0])),
            out_shape,
            out_stride,
            1,
            AxisSpec.empty(),
        )
        for threads in [3, 4]:
            run_planned(
                SplitProbeOperation(),
                SplitProbeOperation.Signature(),
                meta.copy(),
                VectorizeDispatchPolicy(threads, 0, 1),
            )
            # Five blocks; the fifth has length 1 and is merged last.
            for row in range(2):
                var b0 = first + row + 4
                var b1 = b0 + 4 * step
                var b2 = b1 + 4 * step
                var b3 = b2 + 4 * step
                var b4 = first + row + 16 * step + 1
                assert_equal(
                    destination[row],
                    Int64(((b0 * 10 + b1) * 10 + b2 * 10 + b3) * 10 + b4),
                )
        for policy in [
            VectorizeDispatchPolicy(1, 0, 1),
            VectorizeDispatchPolicy(4, 0, 1, True),
            VectorizeDispatchPolicy(4, 18, 1),
        ]:
            run_planned(
                SplitProbeOperation(),
                SplitProbeOperation.Signature(),
                meta.copy(),
                policy,
            )
            assert_equal(destination[0], Int64(-1))
            assert_equal(destination[1], Int64(-1))


struct ParallelProbeOperation(Copyable, GUFuncKernel):
    """Record how many worker operation copies guvectorize creates."""

    comptime Signature = Tuple[
        CoreView[DType.float32, False, CoreSpec[Dim[0]]],
        CoreView[DType.float32, True, CoreSpec[Dim[0]]],
    ]

    var copy_counter_address: Int

    @staticmethod
    def preferred_batch_multiple() -> Int:
        return 4

    def __init__(out self, copy_counter_address: Int):
        self.copy_counter_address = copy_counter_address

    def __init__(out self, *, copy: Self):
        self.copy_counter_address = copy.copy_counter_address
        var counter = Pointer[
            mut=True,
            Int32,
            MutAnyOrigin,
        ](unsafe_from_address=self.copy_counter_address)
        _ = Atomic[Int32].fetch_add(counter, 1)

    @always_inline
    def __call__(mut self, tensors: Self.Signature):
        var source_arg = tensors[0].copy()
        var destination_arg = tensors[1].copy()
        var source = source_arg.read_span()
        var destination = destination_arg.write_span()
        if len(source) > 0:
            destination.unsafe_ptr()[unsafe_offset=0] = source.unsafe_ptr()[
                unsafe_offset=0
            ]


def test_guvectorize_nansum() raises:
    var source = alloc(Layout[Float64](count=4))
    var destination = alloc(Layout[Float64](count=1))
    var source_ptr = source.unsafe_ptr()
    for i in range(4):
        source_ptr[unsafe_offset=i] = Float64(i + 1)

    var shape = DimArray(fill=1)
    var stride = DimArray(fill=1)
    shape[0] = 4
    comptime Op = NanSum[DType.float64]
    var meta = Array[OperandMeta, 2](fill=OperandMeta.empty())
    meta[0] = bound_operand(Int(source_ptr), shape, stride, 1, AxisSpec.all(1))
    meta[1].address = Int(destination.unsafe_ptr())
    try:
        run_planned(
            Op(), Op.Signature(), meta^, VectorizeDispatchPolicy(1, 0, 1)
        )
    except e:
        dealloc(source^)
        dealloc(destination^)
        raise e

    var result = destination.unsafe_ptr()[unsafe_offset=0]
    dealloc(source^)
    dealloc(destination^)
    assert_equal(result, 10.0)


def test_guvectorize_nansum_power() raises:
    comptime width = simd_width_of[DType.float64]() * 8
    var source = alloc(Layout[Float64](count=width))
    var destination = alloc(Layout[Float64](count=1))
    var source_ptr = source.unsafe_ptr()
    var expected = Float64(0)
    for i in range(width):
        var value = Float64((i % 5) - 2)
        source_ptr[unsafe_offset=i] = value
        expected += value * value

    var shape = DimArray(fill=1)
    var stride = DimArray(fill=1)
    shape[0] = width
    comptime Op = NanSum[DType.float64, 2]
    var meta = Array[OperandMeta, 2](fill=OperandMeta.empty())
    meta[0] = bound_operand(Int(source_ptr), shape, stride, 1, AxisSpec.all(1))
    meta[1].address = Int(destination.unsafe_ptr())
    try:
        run_planned(
            Op(), Op.Signature(), meta^, VectorizeDispatchPolicy(1, 0, 1)
        )
    except e:
        dealloc(source^)
        dealloc(destination^)
        raise e

    var result = destination.unsafe_ptr()[unsafe_offset=0]
    dealloc(source^)
    dealloc(destination^)
    assert_equal(result, expected)


def test_guvectorize_move_sum_sequential_simd() raises:
    """Exercise warm-up, delta blocks, NaNs, and both SIMD tail paths."""

    comptime width = simd_width_of[DType.float64]()
    var window = width + 1
    var n = window + width + 3
    var min_count = 3
    var source = alloc(Layout[Float64](count=n))
    var destination = alloc(Layout[Float64](count=n))
    var expected = alloc(Layout[Float64](count=n))
    var source_ptr = source.unsafe_ptr()
    var destination_ptr = destination.unsafe_ptr()
    var expected_ptr = expected.unsafe_ptr()
    for i in range(n):
        source_ptr[unsafe_offset=i] = Float64(i + 1)
        destination_ptr[unsafe_offset=i] = -1.0
    var nan = nan_or_zero[DType.float64]()
    source_ptr[unsafe_offset=1] = nan
    source_ptr[unsafe_offset=width] = nan
    source_ptr[unsafe_offset=window] = nan
    source_ptr[unsafe_offset=n - 2] = nan

    # Scalar reference for the trailing partial-window contract.
    var reference_sum = Float64(0)
    var reference_count = 0
    for i in range(n):
        var entering = source_ptr[unsafe_offset=i]
        if not isnan(entering):
            reference_sum += entering
            reference_count += 1
        if i >= window:
            var expiring = source_ptr[unsafe_offset=i - window]
            if not isnan(expiring):
                reference_sum -= expiring
                reference_count -= 1
        if reference_count >= min_count:
            expected_ptr[unsafe_offset=i] = reference_sum
        else:
            expected_ptr[unsafe_offset=i] = nan

    var shape = DimArray(fill=1)
    shape[0] = n
    var stride = DimArray(fill=0)
    stride[0] = 1
    var axes = AxisSpec.all(1)
    var meta = Array[OperandMeta, 2](fill=OperandMeta.empty())
    meta[0] = bound_operand(Int(source_ptr), shape, stride, 1, axes)
    meta[1] = bound_operand(Int(destination_ptr), shape, stride, 1, axes)
    try:
        comptime Op = MoveSumKernel[DType.float64]
        run_planned(
            Op(window, min_count),
            Op.Signature(),
            meta^,
            VectorizeDispatchPolicy(1, 0, 1),
        )
    except e:
        dealloc(source^)
        dealloc(destination^)
        dealloc(expected^)
        raise e

    var all_ok = True
    for i in range(n):
        var got = destination_ptr[unsafe_offset=i]
        var reference = expected_ptr[unsafe_offset=i]
        if isnan(reference):
            if not isnan(got):
                all_ok = False
        elif got != reference:
            all_ok = False

    dealloc(source^)
    dealloc(destination^)
    dealloc(expected^)
    assert_equal(all_ok, True)


def test_heterogeneous_tuple_and_input_scratch() raises:
    """Verify mixed dtypes, multiple outputs, and one copied read core."""

    var left_storage = alloc(Layout[Float32](count=6))
    var right_storage = alloc(Layout[Float64](count=12))
    var first_storage = alloc(Layout[Float64](count=6))
    var second_storage = alloc(Layout[Float32](count=6))

    for i in range(6):
        left_storage.unsafe_ptr()[unsafe_offset=i] = Float32(i + 1)
        first_storage.unsafe_ptr()[unsafe_offset=i] = 0.0
        second_storage.unsafe_ptr()[unsafe_offset=i] = 0.0
    for i in range(12):
        right_storage.unsafe_ptr()[unsafe_offset=i] = -1.0
    for row in range(2):
        for col in range(3):
            right_storage.unsafe_ptr()[
                unsafe_offset=row * 6 + col * 2
            ] = Float64(10 * row + col)

    var left_shape = DimArray(fill=1)
    left_shape[0] = 2
    left_shape[1] = 3
    var left_stride = DimArray(fill=0)
    left_stride[0] = 3
    left_stride[1] = 1

    var right_stride = DimArray(fill=0)
    right_stride[0] = 6
    right_stride[1] = 2

    var axes_values = DimArray(fill=0)
    axes_values[0] = 1
    var axes = AxisSpec(axes_values^, 1)
    var meta = Array[OperandMeta, 4](fill=OperandMeta.empty())
    meta[0] = bound_operand(
        Int(left_storage.unsafe_ptr()), left_shape, left_stride, 2, axes
    )
    meta[1] = bound_operand(
        Int(right_storage.unsafe_ptr()), left_shape, right_stride, 2, axes
    )
    meta[2] = bound_operand(
        Int(first_storage.unsafe_ptr()), left_shape, left_stride, 2, axes
    )
    meta[3] = bound_operand(
        Int(second_storage.unsafe_ptr()), left_shape, left_stride, 2, axes
    )
    try:
        run_planned[MixedTupleTransform](
            MixedTupleTransform(),
            MixedTupleTransform.Signature(),
            meta^,
            VectorizeDispatchPolicy(1, 0, 1),
        )
    except e:
        dealloc(left_storage^)
        dealloc(right_storage^)
        dealloc(first_storage^)
        dealloc(second_storage^)
        raise e

    var ok = True
    for row in range(2):
        for col in range(3):
            var index = row * 3 + col
            var expected = Float64(row * 10 + col) + Float64(index + 1)
            if first_storage.unsafe_ptr()[unsafe_offset=index] != expected:
                ok = False
            if second_storage.unsafe_ptr()[unsafe_offset=index] != Float32(
                expected
            ):
                ok = False

    dealloc(left_storage^)
    dealloc(right_storage^)
    dealloc(first_storage^)
    dealloc(second_storage^)
    assert_equal(ok, True)


def test_parallel_outer_runs_with_broadcast() raises:
    """Worker boundaries may cut through an innermost broadcast run."""

    var left = alloc(Layout[Float32](count=40))
    var right = alloc(Layout[Float64](count=10))
    var first = alloc(Layout[Float64](count=40))
    var second = alloc(Layout[Float32](count=40))
    for i in range(40):
        left.unsafe_ptr()[unsafe_offset=i] = Float32(i)
        first.unsafe_ptr()[unsafe_offset=i] = -1.0
        second.unsafe_ptr()[unsafe_offset=i] = -1.0
    for i in range(10):
        right.unsafe_ptr()[unsafe_offset=i] = Float64(100 + i)

    var shape = DimArray(fill=1)
    shape[0] = 4
    shape[1] = 5
    shape[2] = 2
    var stride = DimArray(fill=0)
    stride[0] = -10
    stride[1] = 2
    stride[2] = 1
    var right_shape = shape.copy()
    right_shape[0] = 1
    var output_stride = stride.copy()
    output_stride[0] = 10

    var axis_values = DimArray(fill=0)
    axis_values[0] = 2
    var axes = AxisSpec(axis_values^, 1)
    var meta = Array[OperandMeta, 4](fill=OperandMeta.empty())
    meta[0] = bound_operand(
        Int(left.unsafe_ptr().unsafe_offset(30)), shape, stride, 3, axes
    )
    meta[1] = bound_operand(
        Int(right.unsafe_ptr()), right_shape, stride, 3, axes
    )
    meta[2] = bound_operand(
        Int(first.unsafe_ptr()), shape, output_stride, 3, axes
    )
    meta[3] = bound_operand(
        Int(second.unsafe_ptr()), shape, output_stride, 3, axes
    )
    try:
        run_planned[MixedTupleTransform](
            MixedTupleTransform(),
            MixedTupleTransform.Signature(),
            meta^,
            VectorizeDispatchPolicy(3, 0, 1),
        )
    except e:
        dealloc(left^)
        dealloc(right^)
        dealloc(first^)
        dealloc(second^)
        raise e

    var ok = True
    for i in range(40):
        var expected = 100 + (3 - i // 10) * 10 + 2 * (i % 10)
        if first.unsafe_ptr()[unsafe_offset=i] != Float64(expected):
            ok = False
        if second.unsafe_ptr()[unsafe_offset=i] != Float32(expected):
            ok = False
    dealloc(left^)
    dealloc(right^)
    dealloc(first^)
    dealloc(second^)
    assert_equal(ok, True)


def run_noncontiguous_writable_core() raises:
    """A writable core must be unit-stride in the operation's iteration order.
    """

    var source = alloc(Layout[Float64](count=6))
    var destination = alloc(Layout[Float64](count=6))
    for i in range(6):
        source.unsafe_ptr()[unsafe_offset=i] = Float64(i + 1)
        destination.unsafe_ptr()[unsafe_offset=i] = -1.0

    var input_shape = DimArray(fill=1)
    input_shape[0] = 2
    input_shape[1] = 3
    var input_stride = DimArray(fill=0)
    input_stride[0] = 3
    input_stride[1] = 1

    # The output is globally C-contiguous with shape (3, 2), but selecting
    # axis 0 as its core makes the logical core stride two.
    var output_shape = DimArray(fill=1)
    output_shape[0] = 3
    output_shape[1] = 2
    var output_stride = DimArray(fill=0)
    output_stride[0] = 2
    output_stride[1] = 1

    var input_axis_values = DimArray(fill=0)
    input_axis_values[0] = 1
    var meta = Array[OperandMeta, 2](fill=OperandMeta.empty())
    meta[0] = bound_operand(
        Int(source.unsafe_ptr()),
        input_shape,
        input_stride,
        2,
        AxisSpec(input_axis_values^, 1),
    )
    meta[1] = bound_operand(
        Int(destination.unsafe_ptr()),
        output_shape,
        output_stride,
        2,
        AxisSpec.all(1),
    )

    try:
        run_planned[CopyTupleOperation](
            CopyTupleOperation(),
            CopyTupleOperation.Signature(),
            meta^,
            VectorizeDispatchPolicy(1, 1_000_000, 1),
        )
    except e:
        dealloc(source^)
        dealloc(destination^)
        raise e

    dealloc(source^)
    dealloc(destination^)


def test_rejects_noncontiguous_writable_core() raises:
    with assert_raises():
        run_noncontiguous_writable_core()


def test_three_dimensional_outer_iterations() raises:
    """All two-axis selections preserve outer order and core order."""

    var source = alloc(Layout[Float64](count=24))
    var destination = alloc(Layout[Float64](count=24))
    for i in range(24):
        source.unsafe_ptr()[unsafe_offset=i] = Float64(i + 1)

    var shape = DimArray(fill=1)
    shape[0] = 2
    shape[1] = 3
    shape[2] = 4
    var stride = DimArray(fill=0)
    stride[0] = 12
    stride[1] = 4
    stride[2] = 1

    # Include both contiguous and non-contiguous core selections, and both
    # orders for every pair of axes.
    var first_axes = [0, 0, 1, 1, 2, 2]
    var second_axes = [1, 2, 0, 2, 0, 1]
    var all_ok = True
    try:
        for case_index in range(6):
            var first_axis = first_axes[case_index]
            var second_axis = second_axes[case_index]
            var outer_axis = 0
            for axis in range(3):
                if axis != first_axis and axis != second_axis:
                    outer_axis = axis

            var core_length = shape[first_axis] * shape[second_axis]
            var output_shape = DimArray(fill=1)
            output_shape[0] = shape[outer_axis]
            output_shape[1] = core_length
            var output_stride = DimArray(fill=0)
            output_stride[0] = core_length
            output_stride[1] = 1

            for i in range(24):
                destination.unsafe_ptr()[unsafe_offset=i] = -1.0

            var input_axes = DimArray(fill=0)
            input_axes[0] = first_axis
            input_axes[1] = second_axis
            var output_axes = DimArray(fill=0)
            output_axes[0] = 1
            var meta = Array[OperandMeta, 2](fill=OperandMeta.empty())
            meta[0] = bound_operand(
                Int(source.unsafe_ptr()),
                shape,
                stride,
                3,
                AxisSpec(input_axes^, 2),
            )
            meta[1] = bound_operand(
                Int(destination.unsafe_ptr()),
                output_shape,
                output_stride,
                2,
                AxisSpec(output_axes^, 1),
            )

            run_planned[CopyTupleOperation](
                CopyTupleOperation(),
                CopyTupleOperation.Signature(),
                meta^,
                VectorizeDispatchPolicy(1, 1_000_000, 1),
            )

            for outer in range(shape[outer_axis]):
                for flat_core in range(core_length):
                    var remaining = flat_core
                    var second_coordinate = remaining % shape[second_axis]
                    remaining //= shape[second_axis]
                    var first_coordinate = remaining % shape[first_axis]
                    var source_offset = (
                        outer * stride[outer_axis]
                        + first_coordinate * stride[first_axis]
                        + second_coordinate * stride[second_axis]
                    )
                    var output_offset = outer * core_length + flat_core
                    if (
                        destination.unsafe_ptr()[unsafe_offset=output_offset]
                        != source.unsafe_ptr()[unsafe_offset=source_offset]
                    ):
                        all_ok = False
    except e:
        dealloc(source^)
        dealloc(destination^)
        raise e

    dealloc(source^)
    dealloc(destination^)
    assert_equal(all_ok, True)


def run_parallel_threshold_case(core_length: Int, expected_copies: Int) raises:
    var outer_count = 4
    var element_count = outer_count * core_length
    var source = alloc(Layout[Float32](count=element_count))
    var destination = alloc(Layout[Float32](count=element_count))
    var copy_counter = alloc(Layout[Int32](count=1))
    copy_counter.unsafe_ptr()[unsafe_offset=0] = 0

    for outer in range(outer_count):
        source.unsafe_ptr()[unsafe_offset=outer * core_length] = Float32(outer)

    var shape = DimArray(fill=1)
    shape[0] = outer_count
    shape[1] = core_length
    var stride = DimArray(fill=0)
    stride[0] = core_length
    stride[1] = 1
    var axes = DimArray(fill=0)
    axes[0] = 1
    var core = AxisSpec(axes^, 1)
    var meta = Array[OperandMeta, 2](fill=OperandMeta.empty())
    meta[0] = bound_operand(Int(source.unsafe_ptr()), shape, stride, 2, core)
    meta[1] = bound_operand(
        Int(destination.unsafe_ptr()), shape, stride, 2, core
    )
    var operation = ParallelProbeOperation(Int(copy_counter.unsafe_ptr()))
    # Count only copies made by guvectorize execution below.
    copy_counter.unsafe_ptr()[unsafe_offset=0] = 0

    try:
        run_planned[ParallelProbeOperation](
            operation^,
            ParallelProbeOperation.Signature(),
            meta^,
            VectorizeDispatchPolicy(4, 500_000, 4),
        )
    except e:
        dealloc(source^)
        dealloc(destination^)
        dealloc(copy_counter^)
        raise e

    var observed_copies = Int(copy_counter.unsafe_ptr()[unsafe_offset=0])
    dealloc(source^)
    dealloc(destination^)
    dealloc(copy_counter^)
    assert_equal(observed_copies, expected_copies)


def test_parallel_dispatch_requires_outer_and_inner_thresholds() raises:
    """Both the outer-iteration and inner-core gates are required."""

    var policy = VectorizeDispatchPolicy(4, 500_000, 4)
    assert_equal(policy.effective_workers(3, 500_000), 1)
    assert_equal(policy.effective_workers(4, 499_999), 1)
    assert_equal(policy.effective_workers(4, 500_000), 4)
    assert_equal(policy.effective_workers(4, 500_001), 4)
    assert_equal(policy.effective_workers(1, 500_000), 1)
    run_parallel_threshold_case(499_999, 1)
    run_parallel_threshold_case(500_000, 4)
    run_parallel_threshold_case(500_001, 4)


def test_matrix_batch_gate_does_not_apply_to_single_matrix_tiles() raises:
    comptime Op = NanCovOp[DType.float64]
    var shape = DimArray(fill=0)
    shape[0] = 4
    shape[1] = 3
    shape[2] = 10
    var stride = DimArray(fill=0)
    stride[0] = 30
    stride[1] = 10
    stride[2] = 1
    var axes = AxisSpec.empty()
    axes.count = 2
    axes[0] = 1
    axes[1] = 2
    var meta = Array[OperandMeta, 2](fill=OperandMeta.empty())
    meta[0] = bound_operand(1, shape, stride, 3, axes)
    var plan = test_plan(Op.Signature(), meta)
    assert_equal(MatrixSchedule.work[2](plan), 60)
    assert_equal(
        MatrixSchedule.workers[2](plan, VectorizeDispatchPolicy(3, 240, 4), 0),
        3,
    )
    assert_equal(
        MatrixSchedule.workers[2](plan, VectorizeDispatchPolicy(3, 240, 5), 0),
        1,
    )
    assert_equal(
        MatrixSchedule.workers[2](plan, VectorizeDispatchPolicy(3, 241, 4), 0),
        1,
    )
    var tile_policy = VectorizeDispatchPolicy(3, 60, 5)
    assert_equal(MatrixSchedule.tile_workers[2](plan, tile_policy), 1)
    plan.outer_count = 1
    assert_equal(MatrixSchedule.workers[2](plan, tile_policy, 0), 1)
    assert_equal(MatrixSchedule.tile_workers[2](plan, tile_policy), 3)


def test_moving_matrix_rows_require_a_large_single_core() raises:
    comptime Op = MoveCovMatrixKernel[DType.float64]
    var shape = DimArray(fill=0)
    shape[0] = 10
    shape[1] = 4
    var stride = DimArray(fill=0)
    stride[0] = 4
    stride[1] = 1
    var axes = AxisSpec.empty()
    axes.count = 2
    axes[0] = 0
    axes[1] = 1
    var meta = Array[OperandMeta, 2](fill=OperandMeta.empty())
    meta[0] = bound_operand(1, shape, stride, 2, axes)
    var plan = test_plan(Op.Signature(), meta)

    var policy = VectorizeDispatchPolicy(8, 100, 8)
    var rows = MovingMatrixRows.from_plan[2](plan, policy)
    assert_equal(rows.n_obs, 10)
    assert_equal(rows.n_vars, 4)
    assert_equal(rows.workers, 4)
    policy.parallel_threshold = 101
    assert_equal(MovingMatrixRows.from_plan[2](plan, policy).workers, 1)
    policy.parallel_threshold = 0
    policy.workers = 1
    assert_equal(MovingMatrixRows.from_plan[2](plan, policy).workers, 1)
    policy.workers = 8
    plan.outer_count = 2
    assert_equal(MovingMatrixRows.from_plan[2](plan, policy).workers, 1)
    plan.outer_count = 1
    plan.operands[0].core_shape[0] = 0
    assert_equal(MovingMatrixRows.from_plan[2](plan, policy).workers, 1)


def test_group_count_rejects_batch_without_workspace() raises:
    comptime Op = GroupNanCount[DType.float64, DType.int32]
    comptime width = Op.preferred_batch_multiple()
    var views = Op.Signature()
    views[0].bind_address(0, 4, width)
    views[1].bind_address(0, 4, 1)
    views[2].bind_address(0, 2, 1)
    var steps = Array[Int, 3](fill=0)
    steps[0] = 1
    steps[2] = 2
    var batch = CoreBatch[Op.Signature, 3](views^, width, steps^)
    var operation = Op()
    assert_equal(operation.run_batch[3](batch), 0)


def test_coalesces_adjacent_outer_axes() raises:
    comptime Op = NanSum[DType.float64]
    var shape = DimArray(fill=1)
    shape[0] = 2
    shape[1] = 1
    shape[2] = 3
    shape[3] = 4
    var stride = DimArray(fill=0)
    stride[0] = -12
    stride[2] = -4
    stride[3] = 1
    var meta = Array[OperandMeta, 2](fill=OperandMeta.empty())
    var axes = AxisSpec.empty()
    axes.count = 1
    axes[0] = 3
    meta[0] = bound_operand(1, shape, stride, 4, axes)
    var plan = test_plan(Op.Signature(), meta)
    assert_equal(plan.outer_rank, 1)
    assert_equal(plan.outer_count, 6)
    assert_equal(plan.outer_shape[0], 6)
    assert_equal(plan.operands[0].outer_stride[0], -4)
    assert_equal(plan.operands[1].outer_stride[0], 1)
    assert_equal(meta[1].ndim, 3)
    assert_equal(meta[1].shape[0], 2)
    assert_equal(meta[1].shape[1], 1)
    assert_equal(meta[1].shape[2], 3)

    stride[0] = 0
    meta[0].stride[0] = 0
    plan = test_plan(Op.Signature(), meta)
    assert_equal(plan.outer_rank, 2)
    assert_equal(plan.outer_shape[0], 2)
    assert_equal(plan.outer_shape[1], 3)


def test_vectorize_no_evl() raises:
    comptime width = 4
    var length = 10
    var storage = alloc(Layout[Int](count=length))
    var values = storage.unsafe_ptr()
    for i in range(length):
        values[unsafe_offset=i] = -1

    def write_block[vector_width: Int](i: Int, evl: Int) {mut values}:
        for lane in range(vector_width):
            values[unsafe_offset=i + lane] = vector_width

    vectorize_no_evl[width](length, write_block)

    var all_ok = True
    for i in range(0, 8):
        if values[unsafe_offset=i] != width:
            all_ok = False
    if values[unsafe_offset=8] != 1 or values[unsafe_offset=9] != 1:
        all_ok = False
    dealloc(storage^)
    assert_equal(all_ok, True)


def main() raises:
    test_guvectorize_nansum()
    test_guvectorize_nansum_power()
    test_guvectorize_move_sum_sequential_simd()
    test_interleaved_shared_input_dispatch()
    test_workspace_alignment_and_isolation()
    test_split_uses_fixed_tree_and_honors_serial_override()
    test_heterogeneous_tuple_and_input_scratch()
    test_parallel_outer_runs_with_broadcast()
    test_rejects_noncontiguous_writable_core()
    test_three_dimensional_outer_iterations()
    test_parallel_dispatch_requires_outer_and_inner_thresholds()
    test_matrix_batch_gate_does_not_apply_to_single_matrix_tiles()
    test_moving_matrix_rows_require_a_large_single_core()
    test_group_count_rejects_batch_without_workspace()
    test_coalesces_adjacent_outer_axes()
    test_vectorize_no_evl()
