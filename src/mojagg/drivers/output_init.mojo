"""Identities for writable cores that accumulate into the destination."""

from mojagg.core.numeric import nan_or_zero, neg_inf_or_min, pos_inf_or_max


@fieldwise_init
struct OutputInit(TrivialRegisterPassable):
    var kind: Int

    comptime NONE = Self(0)
    comptime ZERO = Self(1)
    comptime ONE = Self(2)
    comptime NAN_OR_ZERO = Self(3)
    comptime NAN_OR_MAX = Self(4)
    comptime NAN_OR_MIN = Self(5)
    comptime NAN_OR_NEG_ONE = Self(6)

    @always_inline
    def value[dtype: DType](self) -> Scalar[dtype]:
        if self.kind == Self.ONE.kind:
            return Scalar[dtype](1)
        if self.kind == Self.NAN_OR_MAX.kind:
            comptime if not dtype.is_floating_point():
                return pos_inf_or_max[dtype]()
        if self.kind == Self.NAN_OR_MIN.kind:
            comptime if not dtype.is_floating_point():
                return neg_inf_or_min[dtype]()
        if self.kind == Self.NAN_OR_NEG_ONE.kind:
            comptime if dtype == DType.uint32 or dtype == DType.uint64:
                return Scalar[dtype].MAX
            elif not dtype.is_floating_point():
                return Scalar[dtype](-1)
        if self.kind == Self.ZERO.kind:
            return Scalar[dtype](0)
        return nan_or_zero[dtype]()


@always_inline
def initialize_core[
    dtype: DType, identity: OutputInit
](address: Int, length: Int):
    comptime if identity.kind != OutputInit.NONE.kind:
        var target = Pointer[mut=True, Scalar[dtype], MutUntrackedOrigin](
            unsafe_from_address=address
        )
        var value = identity.value[dtype]()
        for i in range(length):
            target[unsafe_offset=i] = value
