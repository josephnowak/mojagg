"""Shared NumPy binding path for AOT-specialized gufunc calls."""

from std.collections import Array
from std.python import Python, PythonObject
from std.sys import size_of

from mojagg.core.numeric import _dtype_name
from mojagg.drivers.guvectorize import (
    AnyCoreView,
    CoreBindings,
    GUFuncKernel,
    MAX_RANK,
    OperandMeta,
    guvectorize,
    plan_signature,
    signature_specs,
)
from mojagg.python.common import dispatch_policy_from_py


@fieldwise_init
struct NativeCall:
    var inputs: PythonObject
    var axes: PythonObject
    var params: PythonObject
    var config: PythonObject


def _borrow_array(
    array: PythonObject, axes: PythonObject, expected: String, itemsize: Int
) raises -> OperandMeta:
    var dtype = array.dtype
    if String(py=dtype.name) != expected or not Bool(py=dtype.isnative):
        raise Error("expected native-endian dtype " + expected)
    if Int(py=dtype.itemsize) != itemsize:
        raise Error("array itemsize does not match its dtype")
    var rank = Int(py=array.ndim)
    if rank < 0 or rank > MAX_RANK:
        raise Error("tensor rank exceeds guvectorize capacity")
    var layout = OperandMeta.empty()
    layout.ndim = rank
    layout.bound = True
    layout.address = Int(py=array.ctypes.data)
    var shape = array.shape
    var strides = array.strides
    for axis in range(rank):
        layout.shape[axis] = Int(py=shape[axis])
        var step = Int(py=strides[axis])
        if step % itemsize != 0:
            raise Error("array stride is not divisible by its itemsize")
        layout.stride[axis] = step // itemsize
    layout.axes.count = len(axes)
    if layout.axes.count > MAX_RANK:
        raise Error("too many core axes")
    for i in range(layout.axes.count):
        layout.axes[i] = Int(py=axes[i])
    return layout^


def _allocate_output(
    numpy: PythonObject, layout: OperandMeta, dtype: String
) raises -> PythonObject:
    if layout.ndim == 0:
        return numpy.empty(Python.tuple(), dtype)
    if layout.ndim == 1:
        return numpy.empty(layout.shape[0], dtype)
    var shape = Python.list()
    for axis in range(layout.ndim):
        shape.append(layout.shape[axis])
    return numpy.empty(shape, dtype)


@always_inline
def _boundary_dtype[dtype: DType](unsigned_bits: Bool) raises -> String:
    if unsigned_bits:
        comptime if dtype == DType.int32:
            return _dtype_name[DType.uint32]()
        elif dtype == DType.int64:
            return _dtype_name[DType.uint64]()
        else:
            raise Error("unsigned bit reuse requires an int32 or int64 view")
    return _dtype_name[dtype]()


def run[
    Op: GUFuncKernel, *Args: AnyCoreView
](
    call: NativeCall,
    var operation: Op,
    var signature: Tuple[*Args],
    bindings: CoreBindings = CoreBindings.empty(),
    unsigned_value_bits: Bool = False,
) raises -> PythonObject:
    comptime assert Op.Signature == Tuple[*Args]
    comptime inputs = _input_count[*Args]()
    if len(call.inputs) != inputs or len(call.axes) != inputs:
        raise Error("expected one array and axis list per read operand")
    if unsigned_value_bits:
        comptime if inputs == 0 or len(Args) - inputs != 1:
            raise Error(
                "unsigned bit reuse requires a value input and one output"
            )
        elif Args[0].is_output or Args[_first_output[*Args]()].dtype != Args[
            0
        ].dtype:
            raise Error(
                "unsigned bit reuse requires matching value and output views"
            )

    var meta = Array[OperandMeta, len(Args)](fill=OperandMeta.empty())
    var input = 0
    comptime for i in range(len(Args)):
        comptime if not Args[i].is_output:
            meta[i] = _borrow_array(
                call.inputs[input],
                call.axes[input],
                _boundary_dtype[Args[i].dtype](unsigned_value_bits and i == 0),
                size_of[Scalar[Args[i].dtype]](),
            )
            signature[i].bind_address(meta[i].address, 0)
            input += 1
    var plan = plan_signature(meta, signature_specs[*Args](), bindings)
    var policy = dispatch_policy_from_py(call.config)
    var numpy = Python.import_module("numpy")
    comptime if len(Args) - inputs == 1:
        comptime output = _first_output[*Args]()
        var owner = _allocate_output(
            numpy,
            meta[output],
            _boundary_dtype[Args[output].dtype](unsigned_value_bits),
        )
        signature[output].bind_address(Int(py=owner.ctypes.data), 0)
        guvectorize[Op, *Args](operation^, signature, plan, policy)
        return owner^
    else:
        var owners = Python.list()
        comptime for i in range(len(Args)):
            comptime if Args[i].is_output:
                var owner = _allocate_output(
                    numpy, meta[i], _dtype_name[Args[i].dtype]()
                )
                signature[i].bind_address(Int(py=owner.ctypes.data), 0)
                owners.append(owner)
        guvectorize[Op, *Args](operation^, signature, plan, policy)
        var builtins = Python.import_module("builtins")
        return builtins.tuple(owners)


def _input_count[*Args: AnyCoreView]() -> Int:
    var count = 0
    comptime for i in range(len(Args)):
        comptime if not Args[i].is_output:
            count += 1
    return count


def _first_output[*Args: AnyCoreView]() -> Int:
    comptime for i in range(len(Args)):
        comptime if Args[i].is_output:
            return i
    return -1
