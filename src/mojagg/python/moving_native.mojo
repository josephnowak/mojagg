"""AOT registrations for rolling and exponentially weighted operations."""

from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

from mojagg.moving.move_corr import MoveCorrKernel
from mojagg.moving.move_cov import MoveCovKernel
from mojagg.moving.move_corrmatrix import MoveCorrMatrixKernel
from mojagg.moving.move_covmatrix import MoveCovMatrixKernel
from mojagg.moving.move_exp_nancorr import (
    MoveExpNanCorrKernel,
    MoveExpNanCorrScalarKernel,
)
from mojagg.moving.move_exp_nancount import (
    MoveExpNanCountKernel,
    MoveExpNanCountScalarKernel,
)
from mojagg.moving.move_exp_nancorrmatrix import MoveExpNanCorrMatrixKernel
from mojagg.moving.move_exp_nancov import (
    MoveExpNanCovKernel,
    MoveExpNanCovScalarKernel,
)
from mojagg.moving.move_exp_nancovmatrix import MoveExpNanCovMatrixKernel
from mojagg.moving.move_exp_nanmean import (
    MoveExpNanMeanKernel,
    MoveExpNanMeanScalarKernel,
)
from mojagg.moving.move_exp_nansum import (
    MoveExpNanSumKernel,
    MoveExpNanSumScalarKernel,
)
from mojagg.moving.move_exp_nanvar import (
    MoveExpNanStdKernel,
    MoveExpNanStdScalarKernel,
    MoveExpNanVarKernel,
    MoveExpNanVarScalarKernel,
)
from mojagg.moving.move_mean import MoveMeanKernel
from mojagg.moving.move_sum import MoveSumKernel
from mojagg.moving.move_var import MoveStdKernel, MoveVarKernel
from mojagg.python.dispatch import NativeCase, finish_module, register_native
from mojagg.python.runner import NativeCall, run


struct RollingCase[name_: StaticString](NativeCase):
    comptime name = Self.name_

    @staticmethod
    def invoke[
        dtype: DType, labels: DType
    ](call: NativeCall) raises -> PythonObject:
        var window = Int(py=call.params[0])
        var count = Int(py=call.params[1])
        comptime if Self.name == "move_sum":
            comptime Op = MoveSumKernel[dtype]
            return run(call, Op(window, count), Op.Signature())
        elif Self.name == "move_mean":
            comptime Op = MoveMeanKernel[dtype]
            return run(call, Op(window, count), Op.Signature())
        elif Self.name == "move_var":
            comptime Op = MoveVarKernel[dtype, False]
            return run(call, Op(window, count), Op.Signature())
        elif Self.name == "move_std":
            comptime Op = MoveStdKernel[dtype]
            return run(call, Op(window, count), Op.Signature())
        elif Self.name == "move_cov":
            comptime Op = MoveCovKernel[dtype]
            return run(call, Op(window, count), Op.Signature())
        elif Self.name == "move_corr":
            comptime Op = MoveCorrKernel[dtype]
            return run(call, Op(window, count), Op.Signature())
        elif Self.name == "move_corrmatrix":
            comptime Op = MoveCorrMatrixKernel[dtype]
            return run(call, Op(window, count), Op.Signature())
        else:
            comptime assert Self.name == "move_covmatrix"
            comptime Op = MoveCovMatrixKernel[dtype]
            return run(call, Op(window, count), Op.Signature())


struct ExpCase[name_: StaticString](NativeCase):
    comptime name = Self.name_

    @staticmethod
    def _invoke[
        dtype: DType, scalar: Bool
    ](call: NativeCall) raises -> PythonObject:
        var weight = Float64(py=call.params[0])
        comptime if Self.name == "move_exp_nancount":
            comptime if scalar:
                comptime Op = MoveExpNanCountScalarKernel[dtype]
                return run(call, Op(weight), Op.Signature())
            else:
                comptime Op = MoveExpNanCountKernel[dtype]
                return run(call, Op(weight), Op.Signature())
        elif Self.name == "move_exp_nanmean":
            comptime if scalar:
                comptime Op = MoveExpNanMeanScalarKernel[dtype]
                return run(call, Op(weight), Op.Signature())
            else:
                comptime Op = MoveExpNanMeanKernel[dtype]
                return run(call, Op(weight), Op.Signature())
        elif Self.name == "move_exp_nansum":
            comptime if scalar:
                comptime Op = MoveExpNanSumScalarKernel[dtype]
                return run(call, Op(weight), Op.Signature())
            else:
                comptime Op = MoveExpNanSumKernel[dtype]
                return run(call, Op(weight), Op.Signature())
        elif Self.name == "move_exp_nanvar":
            comptime if scalar:
                comptime Op = MoveExpNanVarScalarKernel[dtype]
                return run(call, Op(weight), Op.Signature())
            else:
                comptime Op = MoveExpNanVarKernel[dtype]
                return run(call, Op(weight), Op.Signature())
        elif Self.name == "move_exp_nanstd":
            comptime if scalar:
                comptime Op = MoveExpNanStdScalarKernel[dtype]
                return run(call, Op(weight), Op.Signature())
            else:
                comptime Op = MoveExpNanStdKernel[dtype]
                return run(call, Op(weight), Op.Signature())
        elif Self.name == "move_exp_nancov":
            comptime if scalar:
                comptime Op = MoveExpNanCovScalarKernel[dtype]
                return run(call, Op(weight), Op.Signature())
            else:
                comptime Op = MoveExpNanCovKernel[dtype]
                return run(call, Op(weight), Op.Signature())
        else:
            comptime assert Self.name == "move_exp_nancorr"
            comptime if scalar:
                comptime Op = MoveExpNanCorrScalarKernel[dtype]
                return run(call, Op(weight), Op.Signature())
            else:
                comptime Op = MoveExpNanCorrKernel[dtype]
                return run(call, Op(weight), Op.Signature())

    @staticmethod
    def invoke[
        dtype: DType, labels: DType
    ](call: NativeCall) raises -> PythonObject:
        var alpha = call.inputs[len(call.inputs) - 1]
        if Int(py=alpha.ndim) == 0:
            return Self._invoke[dtype, True](call)
        return Self._invoke[dtype, False](call)


struct ExpMatrixCase[name_: StaticString](NativeCase):
    comptime name = Self.name_

    @staticmethod
    def invoke[
        dtype: DType, labels: DType
    ](call: NativeCall) raises -> PythonObject:
        var weight = Float64(py=call.params[0])
        comptime if Self.name == "move_exp_nancorrmatrix":
            comptime Op = MoveExpNanCorrMatrixKernel[dtype]
            return run(call, Op(weight), Op.Signature())
        else:
            comptime assert Self.name == "move_exp_nancovmatrix"
            comptime Op = MoveExpNanCovMatrixKernel[dtype]
            return run(call, Op(weight), Op.Signature())


comptime F64 = DType.float64
comptime F32 = DType.float32


@export
def PyInit_moving_native() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("moving_native")
        var dtypes = Python.dict()
        register_native[RollingCase["move_sum"], F64, F32](m, dtypes)
        register_native[RollingCase["move_mean"], F64, F32](m, dtypes)
        register_native[RollingCase["move_var"], F64, F32](m, dtypes)
        register_native[RollingCase["move_std"], F64, F32](m, dtypes)
        register_native[RollingCase["move_cov"], F64, F32](m, dtypes)
        register_native[RollingCase["move_corr"], F64, F32](m, dtypes)
        register_native[RollingCase["move_covmatrix"], F64, F32](m, dtypes)
        register_native[RollingCase["move_corrmatrix"], F64, F32](m, dtypes)
        register_native[ExpCase["move_exp_nancount"], F64, F32](m, dtypes)
        register_native[ExpCase["move_exp_nanmean"], F64, F32](m, dtypes)
        register_native[ExpCase["move_exp_nansum"], F64, F32](m, dtypes)
        register_native[ExpCase["move_exp_nanvar"], F64, F32](m, dtypes)
        register_native[ExpCase["move_exp_nanstd"], F64, F32](m, dtypes)
        register_native[ExpCase["move_exp_nancov"], F64, F32](m, dtypes)
        register_native[ExpCase["move_exp_nancorr"], F64, F32](m, dtypes)
        register_native[ExpMatrixCase["move_exp_nancovmatrix"], F64, F32](
            m, dtypes
        )
        register_native[ExpMatrixCase["move_exp_nancorrmatrix"], F64, F32](
            m, dtypes
        )
        return finish_module(m, dtypes)
    except e:
        abort(String("failed to create moving_native: ", e))
