"""Typed, non-owning views of prepared gufunc cores."""

from std.collections import Array, Span

from mojagg.drivers.guvectorize_layout import DimArray, OperandPlan
from mojagg.drivers.guvectorize_meta import OperandSpec
from mojagg.drivers.guvectorize_spec import CoreSpecProtocol


trait AnyCoreView(Defaultable & ImplicitlyCopyable & Deinitable):
    comptime dtype: DType
    comptime is_output: Bool
    comptime core_spec: CoreSpecProtocol
    comptime accepts_strided_core: Bool

    def bind_address(mut self, address: Int, length: Int, core_step: Int = 1):
        ...

    def data_address(self) -> Int:
        ...


struct CoreView[
    element_dtype: DType,
    output: Bool,
    core: CoreSpecProtocol,
    strided_core: Bool = False,
](AnyCoreView):
    """Address, length and signed element step; the signature lives in the type.
    """

    comptime dtype = Self.element_dtype
    comptime is_output = Self.output
    comptime core_spec = Self.core
    comptime accepts_strided_core = Self.strided_core

    var address: Int
    var length: Int
    var core_step: Int

    def __init__(out self):
        self.address = 0
        self.length = 0
        self.core_step = 1

    @always_inline
    def bind_address(mut self, address: Int, length: Int, core_step: Int = 1):
        self.address = address
        self.length = length
        self.core_step = core_step

    @always_inline
    def data_address(self) -> Int:
        return self.address

    @always_inline
    def read_ptr(
        self,
    ) -> Pointer[mut=False, Scalar[Self.dtype], ImmUntrackedOrigin]:
        return Pointer[mut=False, Scalar[Self.dtype], ImmUntrackedOrigin](
            unsafe_from_address=self.address
        )

    @always_inline
    def write_ptr(
        mut self,
    ) -> Pointer[mut=True, Scalar[Self.dtype], MutUntrackedOrigin]:
        comptime assert Self.is_output, "write_ptr requires an output operand"
        return Pointer[mut=True, Scalar[Self.dtype], MutUntrackedOrigin](
            unsafe_from_address=self.address
        )

    @always_inline
    def read_span(self) -> Span[Scalar[Self.dtype], ImmUntrackedOrigin]:
        comptime assert not Self.strided_core, "strided cores require read_ptr"
        return Span[Scalar[Self.dtype], ImmUntrackedOrigin](
            unsafe_ptr=self.read_ptr(), length=self.length
        )

    @always_inline
    def write_span(mut self) -> Span[Scalar[Self.dtype], MutUntrackedOrigin]:
        return Span[Scalar[Self.dtype], MutUntrackedOrigin](
            unsafe_ptr=self.write_ptr(), length=self.length
        )


@always_inline
def signature_specs[
    *Args: AnyCoreView, N: Int = len(Args)
]() -> Array[OperandSpec, N]:
    comptime assert N == len(Args)
    var specs = Array[OperandSpec, N](fill=OperandSpec.empty())
    comptime for i in range(len(Args)):
        comptime assert (
            not Args[i].is_output or not Args[i].accepts_strided_core
        ), "writable cores cannot opt into strided access"
        specs[i] = OperandSpec(
            Args[i].is_output,
            Args[i].accepts_strided_core,
            Args[i].core_spec.rank,
            Args[i].core_spec.values(),
            Args[i].core_spec.fixed(),
            Args[i].core_spec.flat,
        )
    return specs^


@always_inline
def copy_core[dtype: DType](plan: OperandPlan, address: Int, destination: Int):
    """Gather a non-affine or unsupported strided read core in logical order."""
    var source = Pointer[mut=False, Scalar[dtype], ImmUntrackedOrigin](
        unsafe_from_address=address
    )
    var target = Pointer[mut=True, Scalar[dtype], MutUntrackedOrigin](
        unsafe_from_address=destination
    )

    if plan.core_rank == 1:
        var source_offset = 0
        for element in range(plan.core_length):
            target[unsafe_offset=element] = source[unsafe_offset=source_offset]
            source_offset += plan.core_stride[0]
        return

    var coordinates = DimArray(fill=0)
    var source_offset = 0
    for flat in range(plan.core_length):
        target[unsafe_offset=flat] = source[unsafe_offset=source_offset]
        var axis = plan.core_rank - 1
        while axis >= 0:
            coordinates[axis] += 1
            source_offset += plan.core_stride[axis]
            if coordinates[axis] < plan.core_shape[axis]:
                break
            source_offset -= plan.core_shape[axis] * plan.core_stride[axis]
            coordinates[axis] = 0
            axis -= 1
