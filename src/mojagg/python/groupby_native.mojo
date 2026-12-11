"""AOT registrations for grouped reductions."""

from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

from mojagg.drivers.guvectorize import CoreBindings
from mojagg.groupby.nananyall import GroupNanAnyAll
from mojagg.groupby.nanargminmax import GroupNanArgMinMax
from mojagg.groupby.nancount import GroupNanCount
from mojagg.groupby.nanfirstlast import GroupNanFirst, GroupNanLast
from mojagg.groupby.nanmean import GroupNanMean
from mojagg.groupby.nanminmax import GroupNanMinMax
from mojagg.groupby.nanprod import GroupNanProd
from mojagg.groupby.nansum import GroupNanSum
from mojagg.groupby.nanvarstd import GroupNanVarStd
from mojagg.python.dispatch import NativeCase, finish_module, register_native
from mojagg.python.runner import NativeCall, run


comptime F64 = DType.float64
comptime F32 = DType.float32
comptime I64 = DType.int64
comptime I32 = DType.int32
comptime U64 = DType.uint64
comptime U32 = DType.uint32


struct GroupCase[op: StaticString, reuse_signed: Bool](NativeCase):
    comptime name = Self.op

    @staticmethod
    def invoke[
        dtype: DType, labels: DType
    ](call: NativeCall) raises -> PythonObject:
        comptime if Self.reuse_signed and (dtype == U32 or dtype == U64):
            comptime signed = I32 if dtype == U32 else I64
            return Self._run[signed, labels](call, unsigned_value_bits=True)
        else:
            return Self._run[dtype, labels](call)

    @staticmethod
    def _run[
        dtype: DType, labels: DType
    ](
        call: NativeCall, unsigned_value_bits: Bool = False
    ) raises -> PythonObject:
        var bindings = CoreBindings.empty()
        bindings.bind(1, Int(py=call.params[0]))

        comptime if Self.op == "group_nansum" or Self.op == "group_nansum_of_squares":
            comptime Op = GroupNanSum[
                dtype, labels, 1 if Self.op == "group_nansum" else 2
            ]
            return run(
                call, Op(), Op.Signature(), bindings, unsigned_value_bits
            )
        elif Self.op == "group_nanmean":
            comptime Op = GroupNanMean[dtype, labels]
            return run(call, Op(), Op.Signature(), bindings)
        elif Self.op == "group_nanprod":
            comptime Op = GroupNanProd[dtype, labels]
            return run(
                call, Op(), Op.Signature(), bindings, unsigned_value_bits
            )
        elif Self.op == "group_nancount":
            comptime Op = GroupNanCount[dtype, labels]
            return run(call, Op(), Op.Signature(), bindings)
        elif Self.op == "group_nanmin" or Self.op == "group_nanmax":
            comptime Op = GroupNanMinMax[
                dtype, labels, Self.op == "group_nanmax"
            ]
            return run(call, Op(), Op.Signature(), bindings)
        elif Self.op == "group_nanargmin" or Self.op == "group_nanargmax":
            comptime Op = GroupNanArgMinMax[
                dtype, labels, Self.op == "group_nanargmax"
            ]
            return run(call, Op(), Op.Signature(), bindings)
        elif Self.op == "group_nanfirst":
            comptime Op = GroupNanFirst[dtype, labels]
            return run(
                call, Op(), Op.Signature(), bindings, unsigned_value_bits
            )
        elif Self.op == "group_nanlast":
            comptime Op = GroupNanLast[dtype, labels]
            return run(
                call, Op(), Op.Signature(), bindings, unsigned_value_bits
            )
        elif Self.op == "group_nanany" or Self.op == "group_nanall":
            comptime Op = GroupNanAnyAll[
                dtype, labels, Self.op == "group_nanall"
            ]
            return run(
                call, Op(), Op.Signature(), bindings, unsigned_value_bits
            )
        else:
            comptime assert (
                Self.op == "group_nanvar" or Self.op == "group_nanstd"
            )
            comptime Op = GroupNanVarStd[
                dtype, labels, Self.op == "group_nanstd"
            ]
            return run(
                call, Op(Int(py=call.params[1])), Op.Signature(), bindings
            )


def _register[
    name: StaticString, *dtypes: DType, reuse_signed: Bool = False
](mut module: PythonModuleBuilder, supported: PythonObject) raises:
    register_native[GroupCase[name, reuse_signed], *dtypes, grouped=True](
        module, supported
    )


def _register_numeric[
    name: StaticString, reuse_signed: Bool = False
](mut module: PythonModuleBuilder, supported: PythonObject) raises:
    _register[name, F64, F32, I64, I32, U64, U32, reuse_signed=reuse_signed](
        module, supported
    )


@export
def PyInit_groupby_native() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("groupby_native")
        var supported = Python.dict()
        # Modular arithmetic, counts, bit copies and zero checks are
        # sign-independent. Ordering and mean still need unsigned kernels.
        # Sums accumulate in int64/uint64 (numbagg's ``sum_result``); integer
        # means run as float64. The facade promotes narrower inputs.
        _register["group_nansum", F64, F32, I64, U64, reuse_signed=True](
            m, supported
        )
        _register["group_nanmean", F64, F32](m, supported)
        _register["group_nanprod", F64, F32, I64, U64, reuse_signed=True](
            m, supported
        )
        # Counts are int64 for every values dtype, so unsigned inputs cannot
        # reuse the signed kernels' matching value/output bit layout.
        _register_numeric["group_nancount"](m, supported)
        _register_numeric["group_nanmin"](m, supported)
        _register_numeric["group_nanmax"](m, supported)
        _register_numeric["group_nanargmin"](m, supported)
        _register_numeric["group_nanargmax"](m, supported)
        _register_numeric["group_nanfirst", reuse_signed=True](m, supported)
        _register_numeric["group_nanlast", reuse_signed=True](m, supported)
        _register_numeric["group_nanany", reuse_signed=True](m, supported)
        _register_numeric["group_nanall", reuse_signed=True](m, supported)
        _register["group_nanvar", F64, F32](m, supported)
        _register["group_nanstd", F64, F32](m, supported)
        _register[
            "group_nansum_of_squares", F64, F32, I64, U64, reuse_signed=True
        ](m, supported)
        return finish_module(m, supported)
    except e:
        abort(String("failed to create groupby_native: ", e))
