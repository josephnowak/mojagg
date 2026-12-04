"""Compile-time signatures and runtime axis contracts for ``guvectorize``.

The driver follows the gufunc split between a logical core and the remaining
outer dimensions. ``CoreSpec`` describes the core dimensions at compile time;
``AxisSpec`` selects the corresponding physical axes at runtime. The planner
broadcasts the remaining input shapes and the executor presents each outer
position as a prepared core.

The operation receives a native tuple rather than named gufunc arguments. The
tuple's dtype, read/write flags, and core specs are all part of its compile-time
type. The runner derives planner metadata from this tuple.
"""

from std.collections import Array

from mojagg.core.dispatch import DispatchPolicy
from mojagg.drivers.core_batch import CoreBatch
from mojagg.drivers.core_split import CoreSplit, UnsplitCore
from mojagg.drivers.guvectorize_layout import (
    DimArray,
    GUVectorizePlan,
    MAX_RANK,
)
from mojagg.drivers.guvectorize_schedule import GUFuncSchedule, OuterSchedule
from mojagg.drivers.output_init import OutputInit


comptime BoolArray = Array[Bool, MAX_RANK]


trait CoreDim(Copyable & Deinitable):
    """One compile-time gufunc core dimension.

    ``value`` is either a symbolic ID or a fixed extent. ``is_fixed`` tells
    signature resolution whether the runtime core shape must bind the value or
    compare against it.
    """

    comptime value: Int
    comptime is_fixed: Bool
    comptime is_flat: Bool = False


struct FixedDim[size: Int](CoreDim, ImplicitlyCopyable):
    """A core dimension whose extent is fixed by the signature."""

    comptime value = Self.size
    comptime is_fixed = True


struct Dim[symbol_id: Int](CoreDim, ImplicitlyCopyable):
    """A named core dimension shared by equal symbol IDs."""

    comptime value = Self.symbol_id
    comptime is_fixed = False


struct Flat[Symbol: CoreDim](CoreDim, ImplicitlyCopyable):
    """A symbolic dimension that can consume several ordered physical axes."""

    comptime value = Self.Symbol.value
    comptime is_fixed = Self.Symbol.is_fixed
    comptime is_flat = True


trait CoreSpecProtocol:
    """Associated metadata exposed by a core-shape specification."""

    comptime rank: Int
    comptime flat: Bool = False

    @staticmethod
    def values() -> DimArray:
        ...

    @staticmethod
    def fixed() -> BoolArray:
        ...


struct CoreSpec[*Dims: CoreDim](CoreSpecProtocol):
    """An ordered, statically constrained gufunc core shape.

    ``CoreSpec[]`` is a scalar core. Equal ``Dim`` IDs express equal runtime
    extents, while ``FixedDim`` expresses an exact extent. The runtime shape is
    resolved later by ``plan_signature``.
    """

    comptime rank = len(Self.Dims)
    comptime dimensions = Tuple[*Self.Dims]
    comptime flat = Self._is_flat()

    @staticmethod
    def _is_flat() -> Bool:
        comptime assert Self.rank <= MAX_RANK
        comptime for i in range(Self.rank):
            comptime if Self.Dims[i].is_flat:
                comptime assert Self.rank == 1 and not Self.Dims[i].is_fixed
                return True
        return False

    @staticmethod
    def values() -> DimArray:
        var result = DimArray(fill=0)
        comptime for i in range(len(Self.Dims)):
            result[i] = Self.Dims[i].value
        return result^

    @staticmethod
    def fixed() -> BoolArray:
        var result = BoolArray(fill=False)
        comptime for i in range(len(Self.Dims)):
            result[i] = Self.Dims[i].is_fixed
        return result^


@fieldwise_init
struct AxisSpec(Copyable):
    """Runtime physical positions of an operand's logical core axes.

    ``values[0:count]`` is ordered logical core order. It is not necessarily
    sorted physical-axis order: that order determines how a selected N-D core
    is flattened before the kernel sees its span. ``values`` has fixed capacity
    ``MAX_RANK`` and ``count`` is the only active length.
    """

    var values: DimArray
    var count: Int

    @staticmethod
    def empty() -> Self:
        return Self(DimArray(fill=0), 0)

    @staticmethod
    def all(rank: Int) -> Self:
        var axes = Self.empty()
        axes.count = rank
        for i in range(min(rank, MAX_RANK)):
            axes[i] = i
        return axes^

    @always_inline
    def __getitem__(self, index: Int) -> Int:
        return self.values[index]

    @always_inline
    def __setitem__(mut self, index: Int, value: Int):
        self.values[index] = value


trait GUFuncKernel(Copyable & Deinitable):
    """Operation contract for one prepared core tuple.

    ``__call__`` is the fallback for one outer slice. The views carry only the
    prepared core's address, length, and element step.

    The trait cannot declare a parameterized variadic argument in the current
    Mojo version, so each operation supplies a concrete native tuple through
    its ``Signature`` associated constant.
    """

    comptime Signature: Defaultable & Copyable & Deinitable
    comptime Schedule: GUFuncSchedule = OuterSchedule
    comptime Split: CoreSplit = UnsplitCore

    def __call__(mut self, views: Self.Signature):
        ...

    def prepare[
        N: Int
    ](mut self, plan: GUVectorizePlan[N], policy: DispatchPolicy):
        """Resolve per-call parameters from a validated plan, before worker copies.
        """
        pass

    @staticmethod
    def output_init(index: Int) -> OutputInit:
        return OutputInit.NONE

    @staticmethod
    def workspace_bytes[N: Int](plan: GUVectorizePlan[N]) -> Int:
        return 0

    def bind_workspace(mut self, address: Int):
        pass

    @staticmethod
    def preferred_batch_multiple() -> Int:
        """Preferred worker-chunk alignment, or zero for scalar-only kernels."""
        return 0

    def run_batch[N: Int](mut self, batch: CoreBatch[Self.Signature, N]) -> Int:
        """Process a prefix of a scratch-free run and return its length."""
        return 0
