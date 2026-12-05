"""Register one Python entry point per op with statically compiled dtype cases."""

from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

from mojagg.core.numeric import _dtype_name
from mojagg.python.runner import NativeCall


trait NativeCase:
    comptime name: StaticString

    @staticmethod
    def invoke[
        dtype: DType, labels: DType
    ](call: NativeCall) raises -> PythonObject:
        ...


def register_native[
    Case: NativeCase, *dtypes: DType, grouped: Bool = False
](mut module: PythonModuleBuilder, supported: PythonObject) raises:
    module.def_function[_dispatch[Case, *dtypes, grouped=grouped]](Case.name)
    var names = Python.list()
    comptime for i in range(len(dtypes)):
        names.append(_dtype_name[dtypes[i]]())
    supported[String(Case.name)] = names


def _dispatch[
    Case: NativeCase, *dtypes: DType, grouped: Bool
](
    inputs: PythonObject,
    axes: PythonObject,
    params: PythonObject,
    config: PythonObject,
) raises -> PythonObject:
    var call = NativeCall(inputs, axes, params, config)
    var value_name = String(py=inputs[0].dtype.name)
    comptime for i in range(len(dtypes)):
        if value_name == _dtype_name[dtypes[i]]():
            comptime if grouped:
                var label_name = String(py=inputs[1].dtype.name)
                if label_name == "int64":
                    return Case.invoke[dtypes[i], DType.int64](call)
                if label_name == "int32":
                    return Case.invoke[dtypes[i], DType.int32](call)
                raise Error(
                    "unsupported label dtype "
                    + label_name
                    + "; supported: int64, int32"
                )
            else:
                return Case.invoke[dtypes[i], DType.int64](call)
    var choices = String("")
    comptime for i in range(len(dtypes)):
        if i != 0:
            choices += ", "
        choices += _dtype_name[dtypes[i]]()
    raise Error(
        String(Case.name)
        + ": unsupported dtype "
        + value_name
        + "; supported: "
        + choices
    )


def finish_module(
    mut builder: PythonModuleBuilder, supported: PythonObject
) raises -> PythonObject:
    var module = builder.finalize()
    _ = module.__setattr__("supported_dtypes", supported)
    return module^
