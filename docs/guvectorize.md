# The `guvectorize` driver

A generalized ufunc separates the **core** of each operand, consumed by one
kernel invocation, from its **outer** dimensions, which determine how many times
to invoke the kernel. For example, `(n) -> ()` maps a vector to one scalar at
each outer position. The native extension is AOT-compiled: dtype dispatch
happens once per Python call, not once per core.

```text
Python facade: public validation, promotion, and axes
    ↓ native_operation(inputs, axes_per_input, params, config)
Native registry: select a compiled dtype case and construct the operation
    ↓
Shared runner: borrow NumPy layouts, plan once, allocate NumPy outputs
    ↓
Driver: execute the plan with typed CoreViews, optional batches and workspace
    ↓
Python facade: present the output in public axis order
```

| Module | Responsibility |
| --- | --- |
| [`guvectorize_spec.mojo`](../src/mojagg/drivers/guvectorize_spec.mojo) | `GUFuncKernel`, core dimension declarations, and `AxisSpec` |
| [`core_view.mojo`](../src/mojagg/drivers/core_view.mojo) | Compact typed core views and scratch gathering |
| [`guvectorize_meta.mojo`](../src/mojagg/drivers/guvectorize_meta.mojo), [`guvectorize_plan.mojo`](../src/mojagg/drivers/guvectorize_plan.mojo) | Runtime metadata, dimension binding, broadcasting, and validation |
| [`guvectorize_layout.mojo`](../src/mojagg/drivers/guvectorize_layout.mojo) | Executable outer and core layouts |
| [`guvectorize_execute.mojo`](../src/mojagg/drivers/guvectorize_execute.mojo), [`core_batch.mojo`](../src/mojagg/drivers/core_batch.mojo) | Worker execution, scratch, and batches |
| [`guvectorize_schedule.mojo`](../src/mojagg/drivers/guvectorize_schedule.mojo), [`core_split.mojo`](../src/mojagg/drivers/core_split.mojo) | Outer work estimates and optional core partitioning |
| [`dispatch.mojo`](../src/mojagg/python/dispatch.mojo), [`runner.mojo`](../src/mojagg/python/runner.mojo) | Python dtype registration and a shared borrow/plan/allocate/execute path |

Kernels can import the driver contract from
[`guvectorize.mojo`](../src/mojagg/drivers/guvectorize.mojo).

## Signatures and core views

A `GUFuncKernel.Signature` is the authoritative tuple of operand types.
For a reduction accepting one or several selected axes:

```mojo
comptime Signature = Tuple[
    CoreView[Self.dtype, False, CoreSpec[Flat[Dim[0]]]],
    CoreView[DType.int64, True, CoreSpec[]],
]
```

`CoreView[dtype, output, core, strided_core=False]` holds only an address, a
length, and a signed element step. `read_span()` requires the contiguous-only
contract; opt into `strided_core=True` only if the kernel reads with
`read_ptr()` and honors `core_step`. `write_span()` and `write_ptr()` require
an output view. The runner and executor check their view tuple against the
kernel's signature at compile time. Views borrow storage; the runner retains
the NumPy owners until the synchronous call finishes.

| Core declaration | Meaning |
| --- | --- |
| `CoreSpec[]` | Scalar, with no selected axes |
| `CoreSpec[Dim[0]]` | Exactly one axis; repeated symbol IDs require equal extents |
| `CoreSpec[FixedDim[3]]` | Exactly one axis of extent three |
| `CoreSpec[Dim[0], Dim[1]]` | Two ordered axes, e.g. variables and observations |
| `CoreSpec[Flat[Dim[0]]]` | One or more axes, flattened in the given order; the last selected axis varies fastest |

`signature_specs` projects these types into `OperandSpec` records. The
planner takes those records and `OperandMeta` (rank, shape, element strides,
address/bound flag, and axes). `plan_signature[N]` is specialized only by
arity, not by dtype or kernel. Runtime rank and symbol IDs are bounded by
`MAX_RANK = 8`. `CoreBindings` resolves symbols, including externally
specified dimensions such as the number of dense groups.

## Axes, broadcast, and layout

Every input has its own normalized `AxisSpec`. Axes are unique, zero-based
positions in that operand, in logical core order. Unselected axes keep their
physical order. The planner broadcasts the input outer shapes by right-aligning
them; missing axes and expanded singleton axes have zero outer stride. Core
extents must match the signature and do not broadcast.

| Family | Input axes and output |
| --- | --- |
| Scalar reductions | `(axes,)`. Value reductions retain the facade's stride sorting; arg reductions preserve the user's order. `None` and `()` reduce all axes; 0-D arrays are viewed as length one. |
| Groups | `(value_axes, label_axes)`. Values keep the caller's order. Labels select every label dimension and have no outer dimensions. The facade validates labels against the *ordered selected shape*, not just its product, and supplies the group extent. The output ends in the group dimension. |
| Quantiles | `(value_axes, (0,))`. Quantiles are a real read operand sharing their symbol with the output. The facade moves the trailing quantile axis to the front, or squeezes it for a scalar request. |
| Fill | A flat input and a flat output share a symbol. The planner restores the physical extents recorded from the input; the facade moves those trailing axes back to their public positions. |
| Moving operations | Same-core outputs; exponentially weighted kernels can declare scalar alpha (`()`) or an array operand with its own axes. |
| Matrix statistics | Ordered two-axis core. A repeated variable symbol produces square output axes. `prepare` reads the resolved extents once for the numerical kernel. |

For example, values of shape `(2, 3, 4)` with `axis=(2, 0)` in a grouped
reduction pair with labels of shape `(4, 2)` and label axes `(0, 1)`. Both
logical cores contain eight elements, and the same labels are used at each
of the three outer positions. No reshape or `broadcast_to` of the labels is
necessary.

The native runner allocates C-contiguous outputs with trailing core axes.
The low-level planner also accepts bound outputs; it rejects a mismatched
shape, noncontiguous writable core, or overlapping outer slices. There is no
output scratch or implicit output broadcasting. Planning simplifies the
**execution** shape by dropping singleton outer dimensions and merging
adjacent dimensions only when the signed strides chain for *every* operand.
This keeps the logical iteration order and leaves the public shape and
strides intact. The optional stride-based reordering is not used.

The boundary converts NumPy byte strides to element strides, rejecting a
nonintegral conversion. A contiguous read core is borrowed directly. An
opted-in input also borrows a flattened core with a uniform positive,
negative, or zero step. Other layouts are gathered in logical order into
worker-local contiguous scratch. There is no hidden whole-array copy.

## Batches, output identities, and workspace

`__call__` is the one-core fallback. A kernel with a batched path declares a
positive `preferred_batch_multiple()` and implements `run_batch(batch)`.
`CoreBatch` carries the first typed tuple, the run length, and one constant
outer step in elements per operand. Zero outer step means a shared input.
Return the number of consecutive cores consumed from the start, or zero if
the layout is ineligible. The executor handles the remaining cores, including
tails, with `__call__`. Runs stay within an innermost iteration dimension
and a worker chunk; a run requiring scratch takes the one-core path.

`adjacent_tiles` checks the common interleaved layout. A kernel must still
check each extra input's stride requirement. Batch and scalar paths must
implement the same operation, preserve per-core arithmetic order, and avoid
access beyond the views in the run.

For floating-point `ffill` and `bfill`, adjacent lanes each carry their own
last value and remaining fill limit. The batch path reads interleaved cores
directly, including regularly spaced columns, and writes the usual
contiguous output cores. Signed or zero steps that do not batch still use
one-core reads; non-affine flattened cores use the driver's scratch fallback.

Rolling variance, standard deviation, covariance, and correlation can also
batch short adjacent **contiguous cores**. They warm up in time order as in
the one-core path, then use one SIMD lane per series for full-width slides.
Time tails and unsupported layouts keep the ordered path. The default worker
dispatch is unchanged.

`output_init(index)` declares a compile-time identity for an output that must
be initialized before the kernel writes it. The executor initializes it on
the worker, including when a core has no input elements but a nonempty
output. Kernels that write every output element normally use `NONE`.

`workspace_bytes(plan)` requests storage in the same allocation as the
worker scratch blocks. The executor aligns each region to 64 bytes, copies
the operation once per worker, and calls `bind_workspace(address)` on that
copy. The kernel initializes any workspace it reads and must reset it
between cores or tiles as needed. Quantile selection and interleaved grouped
count use this contract. No worker may retain an address after the call or
write another worker's region.

## Scheduling and exact core splitting

`GUFuncSchedule` is separate from the numerical loop. By default, the outer
schedule uses the largest input core length as work. It enters the pool only
when both `parallel_min_groups` and `parallel_threshold` are met, and caps the
worker count at the number of outer positions. Dense grouping estimates work
as `n + g`; quantiles with multiple requests use a size-based `n log n`
estimate. Predicate scheduling can avoid the pool when a bounded prefix scan
already resolves every result. Static matrices estimate pair-by-observation
work; static matrix batches use aggregate work and honor `parallel_min_groups`.
A single static matrix can schedule disjoint pair tiles based on its own
work. The rolling and exponentially weighted matrix kernels share an
upper-triangle row scheduler for single matrices. It launches workers when
the number of variable pairs (including the diagonal) times observations
meets `parallel_threshold`. Each worker writes both entries for a pair and
preserves its time order. Batches keep the default outer schedule and
never launch pair workers.

A kernel can opt into a `CoreSplit` strategy for a long unary core with a
scalar result. Floating-input `nancount` is the first consumer. The driver
uses fixed logical blocks with padded partial slots when there are fewer
outer positions than requested workers and the core passes the size and
layout gates. Signed affine strides work; zero steps and cores requiring
scratch fall back. The driver merges the partials in a fixed tree independent
of the worker count. Counts are exact; a fixed tree would *not* guarantee
bitwise equivalence to serial order or across ISA targets for floating
accumulators. No floating-point reduction uses this path.

Set `mojagg.config(deterministic_serial=True)` to disable within-core
reduction splitting without disabling outer parallelism or disjoint matrix
tiles. Set `threads=1` to avoid all worker-pool dispatch.

## Extending the binding

The three `*_native.mojo` modules register one entry point per operation.
The package can be imported from source before building; each native family
loads on first use and raises an installation/build error if unavailable.
`NativeCase.invoke` selects a kernel, parses only operation-specific
parameters, and calls `run(call, op, Op.Signature(), ...)`. Group cases seed
the validated group extent in `CoreBindings`. The same `register_native`
dtype list generates the native dispatch and `supported_dtypes` used by the
facades; there are no dtype-mangled names or duplicate output dtype tables.

Grouped operations that depend only on integer bits can reuse the same-width
signed kernels for unsigned values. The runner validates the unsigned dtype
and allocates an unsigned result while passing the same buffer addresses to
the signed kernel. No arrays are copied or re-viewed, and labels retain their
original width. Integer ordering and mean still use unsigned kernels.

Keep NumPy/public validation, errors, promotions, and axis presentation in
Python. Keep Python objects out of kernel and schedule code. To add a regular
reduction, declare a kernel signature and `__call__`, add its case and
registration, then add an `OpSpec` and explicit public function in
`python/mojagg/nanfuncs.py`. Check parity against **unpatched** numbagg,
especially for awkward layouts, empty cores, SIMD tails and dtype errors.
See the [contribution guide](../.agents/skills/mojagg/SKILL.md) for the
verification workflow.
