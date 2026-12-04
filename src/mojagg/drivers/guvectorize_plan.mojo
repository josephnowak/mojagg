"""Resolve gufunc layouts using plain runtime metadata."""

from std.collections import Array

from mojagg.drivers.guvectorize_layout import (
    DimArray,
    GUVectorizePlan,
    MAX_RANK,
    OperandPlan,
)
from mojagg.drivers.guvectorize_meta import (
    OperandMeta,
    OperandSpec,
    contiguous_strides,
    element_count,
)
from mojagg.drivers.guvectorize_spec import AxisSpec, BoolArray


@fieldwise_init
struct CoreBindings(Copyable):
    """Resolved symbolic extents, plus physical extents for flat outputs."""

    var values: DimArray
    var bound: BoolArray
    var flat_axes: DimArray
    var flat_shapes: Array[DimArray, MAX_RANK]

    @staticmethod
    def empty() -> Self:
        return Self(
            DimArray(fill=0),
            BoolArray(fill=False),
            DimArray(fill=0),
            Array[DimArray, MAX_RANK](fill=DimArray(fill=0)),
        )

    def bind(mut self, symbol: Int, extent: Int) raises:
        validate_core_symbol(symbol)
        if extent < 0:
            raise Error("core dimension extent cannot be negative")
        if not self.bound[symbol]:
            self.bound[symbol] = True
            self.values[symbol] = extent
        elif self.values[symbol] != extent:
            raise Error("named core dimensions must have equal extents")

    def extent(self, symbol: Int) raises -> Int:
        validate_core_symbol(symbol)
        if not self.bound[symbol]:
            raise Error("output named dimension has no input extent")
        return self.values[symbol]


def validate_core_symbol(symbol: Int) raises:
    if symbol < 0 or symbol >= MAX_RANK:
        raise Error("core dimension symbol exceeds capacity")


@fieldwise_init
struct BroadcastDomain(Copyable):
    var rank: Int
    var count: Int
    var shape: DimArray


def _coalesce_outer[N: Int](mut plan: GUVectorizePlan[N]):
    """Shorten the iteration domain without changing its logical order."""
    if plan.outer_rank == 0 or plan.outer_count == 0:
        return

    var rank = 0
    for axis in range(plan.outer_rank):
        var extent = plan.outer_shape[axis]
        if extent == 1:
            continue
        var merge = rank > 0
        if merge:
            for i in range(N):
                if plan.operands[i].outer_stride[rank - 1] != (
                    extent * plan.operands[i].outer_stride[axis]
                ):
                    merge = False
                    break
        if not merge:
            plan.outer_shape[rank] = 1
            rank += 1
        plan.outer_shape[rank - 1] *= extent
        for i in range(N):
            plan.operands[i].outer_stride[rank - 1] = plan.operands[
                i
            ].outer_stride[axis]

    plan.outer_rank = rank
    for i in range(N):
        plan.operands[i].outer_rank = rank
        plan.operands[i].outer_shape = plan.outer_shape.copy()
        if rank == 0:
            plan.operands[i].outer_stride[0] = 0


def _selected_axes(axes: AxisSpec, rank: Int) raises -> BoolArray:
    if rank < 0 or rank > MAX_RANK:
        raise Error("tensor rank exceeds guvectorize capacity")
    if axes.count < 0 or axes.count > rank:
        raise Error("invalid core rank")
    var selected = BoolArray(fill=False)
    for i in range(axes.count):
        var axis = axes[i]
        if axis < 0 or axis >= rank or selected[axis]:
            raise Error("core axes must be normalized and unique")
        selected[axis] = True
    return selected^


def _build_operand(meta: OperandMeta, spec: OperandSpec) raises -> OperandPlan:
    var selected = _selected_axes(meta.axes, meta.ndim)
    if not spec.is_output and not meta.bound:
        raise Error("tensor address is unbound")

    var plan = OperandPlan.empty()
    plan.core_rank = meta.axes.count
    plan.core_length = 1
    plan.outer_count = 1
    for axis in range(meta.ndim):
        var extent = meta.shape[axis]
        if extent < 0:
            raise Error("negative tensor dimension")
        if not selected[axis]:
            plan.outer_shape[plan.outer_rank] = extent
            plan.outer_stride[plan.outer_rank] = meta.stride[axis]
            plan.outer_count *= extent
            plan.outer_rank += 1
    for i in range(meta.axes.count):
        var axis = meta.axes[i]
        plan.core_shape[i] = meta.shape[axis]
        plan.core_stride[i] = meta.stride[axis]
        plan.core_length *= meta.shape[axis]

    if plan.core_length > 0:
        var expected_stride = 1
        var first_varying_axis = True
        for axis in range(plan.core_rank - 1, -1, -1):
            var extent = plan.core_shape[axis]
            if extent <= 1:
                continue
            if first_varying_axis and spec.accepts_strided_core:
                expected_stride = plan.core_stride[axis]
                plan.core_step = expected_stride
                first_varying_axis = False
            if plan.core_stride[axis] != expected_stride:
                if spec.is_output:
                    raise Error("writable core must be contiguous")
                plan.core_requires_copy = True
                plan.core_step = 1
                break
            expected_stride *= extent
    return plan^


def _bind_input(
    mut bindings: CoreBindings, operand: OperandPlan, spec: OperandSpec
) raises:
    if spec.flat:
        if operand.core_rank < 1:
            raise Error("a flattened core requires at least one axis")
        var symbol = spec.core_values[0]
        bindings.bind(symbol, operand.core_length)
        if bindings.flat_axes[symbol] == 0:
            bindings.flat_shapes[symbol] = operand.core_shape.copy()
            bindings.flat_axes[symbol] = operand.core_rank
        return
    if operand.core_rank != spec.core_rank:
        raise Error("input axis count does not match its core spec")
    for i in range(spec.core_rank):
        var extent = operand.core_shape[i]
        if spec.core_fixed[i]:
            if extent != spec.core_values[i]:
                raise Error("input extent does not match fixed core dimension")
        else:
            bindings.bind(spec.core_values[i], extent)


def _resolve_broadcast[
    N: Int
](
    operands: Array[OperandPlan, N], specs: Array[OperandSpec, N]
) raises -> BroadcastDomain:
    if N == 2 and specs[1].is_output:
        return BroadcastDomain(
            operands[0].outer_rank,
            operands[0].outer_count,
            operands[0].outer_shape.copy(),
        )
    var rank = 0
    for i in range(N):
        if not specs[i].is_output:
            rank = max(rank, operands[i].outer_rank)
    var shape = DimArray(fill=1)
    for i in range(N):
        if not specs[i].is_output:
            var local_rank = operands[i].outer_rank
            for local_axis in range(local_rank):
                var axis = rank - local_rank + local_axis
                var extent = operands[i].outer_shape[local_axis]
                if shape[axis] == 1:
                    shape[axis] = extent
                elif extent != 1 and extent != shape[axis]:
                    raise Error("input outer shapes cannot broadcast")
    return BroadcastDomain(rank, element_count(shape, rank), shape^)


def _output_layout(
    mut meta: OperandMeta,
    spec: OperandSpec,
    bindings: CoreBindings,
    domain: BroadcastDomain,
) raises:
    var core_shape = DimArray(fill=1)
    var core_rank = spec.core_rank
    if spec.flat:
        var symbol = spec.core_values[0]
        validate_core_symbol(symbol)
        core_rank = bindings.flat_axes[symbol]
        if core_rank == 0:
            raise Error("flat output has no matching flat input")
        core_shape = bindings.flat_shapes[symbol].copy()
    else:
        for i in range(core_rank):
            if spec.core_fixed[i]:
                core_shape[i] = spec.core_values[i]
            else:
                core_shape[i] = bindings.extent(spec.core_values[i])

    var rank = domain.rank + core_rank
    if rank > MAX_RANK:
        raise Error("output rank exceeds guvectorize capacity")
    if meta.axes.count == 0:
        meta.axes.count = core_rank
        for i in range(core_rank):
            meta.axes[i] = domain.rank + i
    elif meta.axes.count != core_rank:
        raise Error("output axis count does not match its core spec")

    var selected = _selected_axes(meta.axes, rank)
    var shape = DimArray(fill=1)
    for i in range(core_rank):
        shape[meta.axes[i]] = core_shape[i]
    var outer_axis = 0
    for axis in range(rank):
        if not selected[axis]:
            shape[axis] = domain.shape[outer_axis]
            outer_axis += 1

    if meta.bound:
        if meta.ndim != rank:
            raise Error("output rank does not match resolved rank")
        for axis in range(rank):
            if meta.shape[axis] != shape[axis]:
                raise Error("output shape does not match resolved shape")
    else:
        meta.ndim = rank
        meta.stride = contiguous_strides(shape, rank)
        meta.shape = shape^


def _validate_disjoint(operand: OperandPlan) raises:
    """Require each varying output axis to step past all faster axes."""
    if operand.outer_count == 0 or operand.core_length == 0:
        return
    var axes = DimArray(fill=0)
    var count = 0
    for axis in range(operand.outer_rank):
        if operand.outer_shape[axis] > 1:
            var i = count
            while i > 0 and abs(operand.outer_stride[axes[i - 1]]) > abs(
                operand.outer_stride[axis]
            ):
                axes[i] = axes[i - 1]
                i -= 1
            axes[i] = axis
            count += 1
    var span = operand.core_length
    for i in range(count):
        var axis = axes[i]
        var step = abs(operand.outer_stride[axis])
        if step < span:
            raise Error("writable outer slices must not overlap")
        span += step * (operand.outer_shape[axis] - 1)


@no_inline
def plan_signature[
    N: Int
](
    mut meta: Array[OperandMeta, N],
    specs: Array[OperandSpec, N],
    initial_bindings: CoreBindings,
) raises -> GUVectorizePlan[N]:
    """Resolve core extents and broadcast; only the operand count is generic."""
    comptime assert N > 1, "a gufunc needs an input and an output"
    if specs[0].is_output:
        raise Error("the first tensor must be a read input")
    var operands = Array[OperandPlan, N](fill=OperandPlan.empty())
    var bindings = initial_bindings.copy()
    var input_work = 0
    for i in range(N):
        if not specs[i].is_output:
            operands[i] = _build_operand(meta[i], specs[i])
            _bind_input(bindings, operands[i], specs[i])
            input_work = max(input_work, operands[i].core_length)

    var domain = _resolve_broadcast(operands, specs)
    for i in range(N):
        if specs[i].is_output:
            _output_layout(meta[i], specs[i], bindings, domain)
            operands[i] = _build_operand(meta[i], specs[i])
            if meta[i].bound:
                _validate_disjoint(operands[i])
        else:
            var strides = DimArray(fill=0)
            var local_rank = operands[i].outer_rank
            for axis in range(local_rank):
                if operands[i].outer_shape[axis] != 1:
                    strides[domain.rank - local_rank + axis] = operands[
                        i
                    ].outer_stride[axis]
            operands[i].outer_stride = strides^
            operands[i].outer_rank = domain.rank
            operands[i].outer_count = domain.count
            operands[i].outer_shape = domain.shape.copy()

    var plan = GUVectorizePlan[N](
        domain.rank, domain.count, domain.shape.copy(), operands^, input_work
    )
    _coalesce_outer[N](plan)
    return plan^
