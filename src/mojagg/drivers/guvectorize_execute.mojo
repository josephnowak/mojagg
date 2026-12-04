"""Execute a planned gufunc with independent worker scratch and state."""

from max.algorithm import parallelize
from std.collections import Array
from std.memory import alloc, dealloc
from std.memory.alloc import Layout as AllocLayout
from std.sys import size_of

from mojagg.core.dispatch import DispatchPolicy
from mojagg.drivers.core_batch import CoreBatch, adjacent_tiles
from mojagg.drivers.core_view import AnyCoreView, copy_core
from mojagg.drivers.guvectorize_layout import (
    GUVectorizePlan,
    align_up_64,
    outer_offset,
)
from mojagg.drivers.guvectorize_spec import GUFuncKernel
from mojagg.drivers.guvectorize_split import try_split
from mojagg.drivers.output_init import OutputInit, initialize_core


@fieldwise_init
struct WorkerStorage[N: Int]:
    var base: Int
    var stride: Int
    var input_offsets: Array[Int, Self.N]
    var workspace_offset: Int
    var allow_batch: Bool


def _execute_range[
    Operation: GUFuncKernel, *Args: AnyCoreView
](
    mut operation: Operation,
    views: Tuple[*Args],
    plan: GUVectorizePlan[len(Args)],
    start: Int,
    end: Int,
    worker_id: Int,
    storage: WorkerStorage[len(Args)],
):
    var local_views = views.copy()
    var destinations = Array[Int, len(Args)](fill=0)
    var steps = Array[Int, len(Args)](fill=0)
    var worker_base = storage.base + worker_id * storage.stride
    if storage.workspace_offset >= 0:
        operation.bind_workspace(worker_base + storage.workspace_offset)
    comptime for i in range(len(Args)):
        comptime if not Args[i].is_output:
            if storage.input_offsets[i] >= 0:
                destinations[i] = worker_base + storage.input_offsets[i]
        steps[i] = plan.inner_step(i)
    var extent = plan.inner_extent()

    var first = start
    while first < end:
        var stop = end
        if plan.outer_rank > 1:
            stop = min(end, first + extent - first % extent)

        var addresses = Array[Int, len(Args)](fill=0)
        comptime for i in range(len(Args)):
            addresses[i] = views[i].data_address() + (
                outer_offset(plan.operands[i], first)
                * size_of[Scalar[Args[i].dtype]]()
            )

        var processed = 0
        var initialized = False
        comptime width = Operation.preferred_batch_multiple()
        comptime if width > 0:
            if storage.allow_batch and stop - first >= width:
                var count = stop - first
                comptime for i in range(len(Args)):
                    comptime itemsize = size_of[Scalar[Args[i].dtype]]()
                    var length = plan.operands[i].core_length
                    comptime if Args[i].is_output and (
                        Operation.output_init(i).kind != OutputInit.NONE.kind
                    ):
                        comptime identity = Operation.output_init(i)
                        if steps[i] == length:
                            initialize_core[Args[i].dtype, identity](
                                addresses[i], length * count
                            )
                        else:
                            for core in range(count):
                                initialize_core[Args[i].dtype, identity](
                                    addresses[i] + core * steps[i] * itemsize,
                                    length,
                                )
                    local_views[i].bind_address(
                        addresses[i], length, plan.operands[i].core_step
                    )
                initialized = True
                var batch = CoreBatch[Operation.Signature, len(Args)](
                    rebind[Operation.Signature](local_views).copy(),
                    count,
                    steps.copy(),
                )
                processed = operation.run_batch[len(Args)](batch)
                comptime for i in range(len(Args)):
                    addresses[i] += (
                        processed * steps[i] * size_of[Scalar[Args[i].dtype]]()
                    )

        for _ in range(first + processed, stop):
            comptime for i in range(len(Args)):
                var address = addresses[i]
                comptime if Args[i].is_output:
                    if not initialized:
                        initialize_core[
                            Args[i].dtype, Operation.output_init(i)
                        ](address, plan.operands[i].core_length)
                else:
                    if destinations[i] != 0:
                        copy_core[Args[i].dtype](
                            plan.operands[i], address, destinations[i]
                        )
                        address = destinations[i]
                local_views[i].bind_address(
                    address,
                    plan.operands[i].core_length,
                    plan.operands[i].core_step,
                )
                addresses[i] += steps[i] * size_of[Scalar[Args[i].dtype]]()
            operation(rebind[Operation.Signature](local_views))
        first = stop


def _execute[
    Operation: GUFuncKernel, *Args: AnyCoreView
](
    operation: Operation,
    views: Tuple[*Args],
    plan: GUVectorizePlan[len(Args)],
    var tasks: Int,
    storage: WorkerStorage[len(Args)],
):
    if tasks <= 1:
        var local_operation = operation.copy()
        _execute_range[Operation, *Args](
            local_operation, views, plan, 0, plan.outer_count, 0, storage
        )
        return

    var chunk = (plan.outer_count + tasks - 1) // tasks
    comptime width = Operation.preferred_batch_multiple()
    comptime if width > 1:
        var inner = plan.inner_extent()
        # Don't trade workers for tile alignment on ordinary contiguous cores.
        if (
            storage.allow_batch
            and inner % width == 0
            and adjacent_tiles(
                inner,
                width,
                plan.operands[0].core_step,
                plan.inner_step(0),
                plan.inner_step(len(Args) - 1),
                plan.operands[len(Args) - 1].core_length,
            )
            > 0
        ):
            chunk = ((chunk + width - 1) // width) * width
            tasks = (plan.outer_count + chunk - 1) // chunk

    def worker(
        index: Int,
    ) {imm operation, imm views, imm plan, imm chunk, imm storage}:
        var local_operation = operation.copy()
        var start = index * chunk
        var stop = min(start + chunk, plan.outer_count)
        _execute_range[Operation, *Args](
            local_operation, views, plan, start, stop, index, storage
        )

    parallelize(worker, tasks)


def guvectorize[
    Operation: GUFuncKernel, *Args: AnyCoreView
](
    var operation: Operation,
    views: Tuple[*Args],
    plan: GUVectorizePlan[len(Args)],
    policy: DispatchPolicy,
) raises:
    comptime assert (
        Operation.Signature == Tuple[*Args]
    ), "view tuple does not match the kernel signature"
    if plan.outer_count == 0:
        return

    comptime if Operation.Split.block_elements > 0:
        comptime assert (
            len(Args) == 2
        ), "split reductions require one input and one output"
        if try_split[Operation.Split](
            views[0], views[1], rebind[GUVectorizePlan[2]](plan), policy
        ):
            return

    operation.prepare[len(Args)](plan, policy)
    var workers = Operation.Schedule.workers[len(Args)](
        plan, policy, views[0].data_address()
    )
    var storage = WorkerStorage[len(Args)](
        0, 0, Array[Int, len(Args)](fill=-1), -1, True
    )
    comptime for i in range(len(Args)):
        comptime if not Args[i].is_output:
            if plan.operands[i].core_requires_copy:
                storage.allow_batch = False
                storage.input_offsets[i] = align_up_64(storage.stride)
                storage.stride = (
                    storage.input_offsets[i]
                    + plan.operands[i].core_length
                    * size_of[Scalar[Args[i].dtype]]()
                )

    var workspace = Operation.workspace_bytes[len(Args)](plan)
    if workspace > 0:
        storage.workspace_offset = align_up_64(storage.stride)
        storage.stride = storage.workspace_offset + workspace

    if storage.stride > 0:
        storage.stride = align_up_64(storage.stride)
        var scratch = alloc(
            AllocLayout[UInt8](count=workers * storage.stride + 63)
        )
        storage.base = align_up_64(Int(scratch.unsafe_ptr()))
        _execute[Operation, *Args](operation, views, plan, workers, storage)
        dealloc(scratch^)
    else:
        _execute[Operation, *Args](operation, views, plan, workers, storage)
