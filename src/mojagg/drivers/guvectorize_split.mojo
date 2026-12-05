"""Deterministic block partitioning for opt-in core reductions."""

from max.algorithm import parallelize
from std.memory import alloc, dealloc
from std.memory.alloc import Layout
from std.sys import size_of

from mojagg.core.dispatch import DispatchPolicy
from mojagg.drivers.core_split import CoreSplit
from mojagg.drivers.core_view import AnyCoreView
from mojagg.drivers.guvectorize_layout import (
    GUVectorizePlan,
    align_up_64,
    outer_offset,
)


def try_split[
    Split: CoreSplit, Input: AnyCoreView, Output: AnyCoreView
](
    input: Input,
    output: Output,
    plan: GUVectorizePlan[2],
    policy: DispatchPolicy,
) -> Bool:
    comptime assert Input == Split.Input and Output == Split.Output
    comptime assert not Input.is_output and Output.is_output
    comptime assert Output.core_spec.rank == 0
    comptime assert Split.block_elements > 0
    comptime assert (
        size_of[Split.Partial]() <= 64
    ), "split partial must fit in one cache line"
    comptime input_itemsize = size_of[Scalar[Input.dtype]]()
    comptime output_itemsize = size_of[Scalar[Output.dtype]]()
    comptime block = Split.block_elements
    var length = plan.operands[0].core_length
    var step = plan.operands[0].core_step
    if (
        policy.deterministic_serial
        or length <= block
        or length < max(Split.min_elements, policy.parallel_threshold)
        or plan.operands[0].core_requires_copy
        or step == 0
    ):
        return False
    var requested = policy.requested_workers()
    if plan.outer_count >= requested:
        return False

    var blocks = (length - 1) // block + 1
    var total = plan.outer_count * blocks
    var tasks = min(requested, total)
    var chunk = (total - 1) // tasks + 1
    var stride = align_up_64(size_of[Split.Partial]())
    var storage = alloc(Layout[UInt8](count=total * stride + 63))
    var base = align_up_64(Int(storage.unsafe_ptr()))

    def accumulate(
        index: Int,
    ) {
        imm input,
        imm plan,
        imm base,
        imm stride,
        imm blocks,
        imm chunk,
        imm total,
        imm length,
        imm step,
    }:
        var view = input.copy()
        var stop = min((index + 1) * chunk, total)
        for task in range(index * chunk, stop):
            var outer = task // blocks
            var first = (task % blocks) * block
            var offset = outer_offset(plan.operands[0], outer) + first * step
            view.bind_address(
                input.data_address() + offset * input_itemsize,
                min(block, length - first),
                step,
            )
            Pointer[mut=True, Split.Partial, MutUntrackedOrigin](
                unsafe_from_address=base + task * stride
            )[] = Split.accumulate(rebind[Split.Input](view))

    parallelize(accumulate, tasks)

    # One padded slot per logical block, not per worker: the merge tree is
    # independent of scheduling and the requested worker count.
    var destination = output.copy()
    for outer in range(plan.outer_count):
        var first_slot = base + outer * blocks * stride
        var distance = 1
        while distance < blocks:
            for left in range(0, blocks - distance, distance * 2):
                var address = first_slot + left * stride
                var a = Pointer[mut=True, Split.Partial, MutUntrackedOrigin](
                    unsafe_from_address=address
                )
                var b = Pointer[mut=False, Split.Partial, ImmUntrackedOrigin](
                    unsafe_from_address=address + distance * stride
                )
                a[] = Split.merge(a[], b[])
            distance *= 2
        var offset = outer_offset(plan.operands[1], outer)
        destination.bind_address(
            output.data_address() + offset * output_itemsize, 1
        )
        var result = rebind[Split.Output](destination)
        Split.finalize(
            Pointer[mut=False, Split.Partial, ImmUntrackedOrigin](
                unsafe_from_address=first_slot
            )[],
            result,
        )
    dealloc(storage^)
    return True
