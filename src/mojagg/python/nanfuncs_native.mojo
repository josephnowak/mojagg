"""AOT registrations for reductions, fill, quantiles, and static matrices."""

from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

from mojagg.nanfuncs.allnan import AllNan
from mojagg.nanfuncs.anynan import AnyNan
from mojagg.nanfuncs.fill import FillKernel
from mojagg.nanfuncs.nanargmax import NanArgMax
from mojagg.nanfuncs.nanargmin import NanArgMin
from mojagg.nanfuncs.nancorrmatrix import NanCorrOp
from mojagg.nanfuncs.nancount import NanCount
from mojagg.nanfuncs.nancovmatrix import NanCovOp
from mojagg.nanfuncs.nanmax import NanMax
from mojagg.nanfuncs.nanmean import NanMean
from mojagg.nanfuncs.nanmin import NanMin
from mojagg.nanfuncs.nanprod import NanProd
from mojagg.nanfuncs.nanquantile import NanQuantileKernel
from mojagg.nanfuncs.nansum import NanSum
from mojagg.nanfuncs.nanvar import NanVar
from mojagg.python.dispatch import NativeCase, finish_module, register_native
from mojagg.python.runner import NativeCall, run


comptime F64 = DType.float64
comptime F32 = DType.float32
comptime I64 = DType.int64
comptime I32 = DType.int32
comptime U64 = DType.uint64


struct ReduceCase[name_: StaticString](NativeCase):
    comptime name = Self.name_

    @staticmethod
    def invoke[
        dtype: DType, labels: DType
    ](call: NativeCall) raises -> PythonObject:
        comptime if Self.name == "allnan":
            comptime Op = AllNan[dtype]
            return run(call, Op(), Op.Signature())
        elif Self.name == "anynan":
            comptime Op = AnyNan[dtype]
            return run(call, Op(), Op.Signature())
        elif Self.name == "nansum":
            comptime Op = NanSum[dtype]
            return run(call, Op(), Op.Signature())
        elif Self.name == "nanprod":
            comptime Op = NanProd[dtype]
            return run(call, Op(), Op.Signature())
        elif Self.name == "nanmean":
            comptime Op = NanMean[dtype]
            return run(call, Op(), Op.Signature())
        elif Self.name == "nancount":
            comptime Op = NanCount[dtype]
            return run(call, Op(), Op.Signature())
        elif Self.name == "nanmin":
            comptime Op = NanMin[dtype]
            return run(call, Op(), Op.Signature())
        elif Self.name == "nanmax":
            comptime Op = NanMax[dtype]
            return run(call, Op(), Op.Signature())
        elif Self.name == "nanargmin":
            comptime Op = NanArgMin[dtype]
            return run(call, Op(), Op.Signature())
        elif Self.name == "nanargmax":
            comptime Op = NanArgMax[dtype]
            return run(call, Op(), Op.Signature())
        elif Self.name == "nancorrmatrix":
            comptime Op = NanCorrOp[dtype]
            return run(call, Op(), Op.Signature())
        elif Self.name == "nancovmatrix":
            comptime Op = NanCovOp[dtype]
            return run(call, Op(), Op.Signature())
        else:
            comptime assert Self.name == "nanquantile"
            comptime Op = NanQuantileKernel[dtype]
            return run(call, Op(), Op.Signature())


struct ParameterCase[name_: StaticString](NativeCase):
    comptime name = Self.name_

    @staticmethod
    def invoke[
        dtype: DType, labels: DType
    ](call: NativeCall) raises -> PythonObject:
        var value = Int(py=call.params[0])
        comptime if Self.name == "ffill" or Self.name == "bfill":
            comptime Op = FillKernel[dtype, Self.name == "bfill"]
            return run(call, Op(value), Op.Signature())
        else:
            comptime assert Self.name == "nanvar" or Self.name == "nanstd"
            comptime Op = NanVar[dtype, Self.name == "nanstd"]
            return run(call, Op(value), Op.Signature())


@export
def PyInit_nanfuncs_native() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("nanfuncs_native")
        var dtypes = Python.dict()
        register_native[ReduceCase["allnan"], F64, F32, I64, I32, U64](
            m, dtypes
        )
        register_native[ReduceCase["anynan"], F64, F32, I64, I32, U64](
            m, dtypes
        )
        register_native[ReduceCase["nansum"], F64, F32, I64, U64](m, dtypes)
        register_native[ReduceCase["nanprod"], F64, F32, I64, U64](m, dtypes)
        register_native[ReduceCase["nanmean"], F64, F32](m, dtypes)
        register_native[ReduceCase["nancount"], F64, F32, I64, I32, U64](
            m, dtypes
        )
        register_native[ReduceCase["nanmin"], F64, F32, I64, I32, U64](
            m, dtypes
        )
        register_native[ReduceCase["nanmax"], F64, F32, I64, I32, U64](
            m, dtypes
        )
        register_native[ReduceCase["nanargmin"], F64, F32, I64, I32, U64](
            m, dtypes
        )
        register_native[ReduceCase["nanargmax"], F64, F32, I64, I32, U64](
            m, dtypes
        )
        register_native[ReduceCase["nanquantile"], F64](m, dtypes)
        register_native[ParameterCase["ffill"], F64, F32, I64, I32](m, dtypes)
        register_native[ParameterCase["bfill"], F64, F32, I64, I32](m, dtypes)
        register_native[ParameterCase["nanvar"], F64, F32](m, dtypes)
        register_native[ParameterCase["nanstd"], F64, F32](m, dtypes)
        register_native[ReduceCase["nancorrmatrix"], F64, F32](m, dtypes)
        register_native[ReduceCase["nancovmatrix"], F64, F32](m, dtypes)
        return finish_module(m, dtypes)
    except e:
        abort(String("failed to create nanfuncs_native: ", e))
