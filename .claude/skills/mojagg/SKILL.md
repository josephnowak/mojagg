---
name: mojagg
description: Develop numbagg-compatible operations using mojagg's typed core views, gufunc planner, native runner, and parity and performance tests.
---

# mojagg contribution guide

Read [the driver reference](../../../docs/guvectorize.md) for the gufunc
contract and the [WSL workflow](../mojagg-workflow/SKILL.md) for commands.
The public compatibility contract is values, shapes, dtypes, NaN and empty
behavior, argument signatures, and exceptions as observed from Python.

## Where a change belongs

| Layer | Owns |
| --- | --- |
| `python/mojagg/` | Public signatures, promotions, axes, validation, and result presentation |
| `src/mojagg/python/*_native.mojo` | AOT operation and dtype registration, operation-specific parameters |
| `src/mojagg/python/{dispatch,runner}.mojo` | Dtype selection, NumPy borrow/allocate, planning, and entry into the driver |
| `src/mojagg/drivers/` | Runtime layout planning, broadcasting, scratch, batches, and scheduling |
| `src/mojagg/{nanfuncs,groupby,moving}/` | Typed numerical kernels |

Do not introduce a separate outer loop or duplicate array descriptors in a
binding. The kernel's `Signature` is the source of operand types; the driver
receives shape/stride metadata once and the operation receives only
`CoreView` addresses, lengths, and steps.

## Adding an operation

1. Read the corresponding numbagg code and tests. Pick a signature:
   `Flat[Dim[0]] -> ()` for scalar reductions, two equally sized flat inputs
   and a dense group output for groups, matching shapes for transforms, and
   ordered `Dim` symbols for matrices. Do not infer flattening from rank.
2. Implement `GUFuncKernel.__call__` over the prepared tuple. Use
   `read_span`/`write_span` for contiguous access. If an input opts into
   striding, use `read_ptr` with the signed or zero `core_step`. Handle
   empty inputs and SIMD tails without out-of-bounds loads.
3. Add a `NativeCase.invoke` branch to construct the operation and call
   `run(call, op, Op.Signature(), ...)`. Parse only operation parameters;
   the runner handles dtype, layout, and allocation. `register_native`
   uses one dtype list for both AOT dispatch and `supported_dtypes`.
   Only module init functions use `@export` and `abi("C")`.
4. Add a public function (and `OpSpec` for scalar reductions), package
   export, and compatibility registration when appropriate. Keep promotion
   and errors in the facade using the existing helpers; do not make a new
   dtype-to-function table. Native signatures determine result dtypes.
5. Add parity and layout tests and a benchmark. Clearly label operations
   with no numbagg equivalent and test against their specified contract.

The ABI is private: `(inputs, axes_per_input, params, config)`. Outputs have
their core dimensions last in native execution order. Move axes only for
public presentation. `nanquantile` passes a strided quantile vector as its
second input; groups pass labels in their own rank, not as a full-shape
broadcast view. Group labels must match the ordered selected axes; negative
labels are skipped. The facade validates the dense output width and seeds
its symbol through `CoreBindings`.

## Numerical and performance rules

- Preserve accumulation and traversal order, including for interleaved
  paths. Group label alignment, arg ties, signed strides, and recurrence
  order are observable.
- Use `std.math.isnan` for SIMD masks. Specialize NaN handling away for
  integer dtypes. Use the project's vectorization helpers and guard tails.
  Keep group scatter stores scalar, with SIMD loads and arithmetic where
  applicable. Accumulator precision is not a license to cast the input.
- No heap allocation, Python, axis normalization, or configuration reads in
  core loops. `prepare` can read validated plan extents once. Use worker-local
  `workspace_bytes`/`bind_workspace` for new scratch state and `output_init`
  for required identities. Reset state explicitly before accumulating.
- `run_batch` may consume only a prefix of a scratch-free run. Check the
  layout of all auxiliary operands, and let the driver handle tails. Review
  the scalar and batched paths together.
- Keep dispatch thresholds benchmark-driven. Outer work, deterministic
  block reductions, and disjoint matrix tiles are different scheduling
  domains; do not nest worker pools. Do not enable floating-point splitting
  merely because a fixed merge tree is reproducible across worker counts.
- Only documented promotion/endian conversion can copy inputs in Python.
  The driver can gather a core into worker scratch without materializing a
  whole array. Outputs never overlap or broadcast.

## Verification

Use the locked WSL wrapper (`scripts/mojagg.ps1`), not host interpreters.
Run `test-mojo` for driver and kernel changes, `test-python` for public
parity, and `lint` before finishing. Run `bench-codspeed` and
`bench-public --profile quick` when changing execution or dispatch. Keep
reference and benchmark data comparable (same shapes, dtypes, and threads).

Cover empty outer and core shapes, all-NaN and mixed values, SIMD tails,
signed/zero strides, reordered and singleton axes, and supported dtype
promotions. For groups also test skipped labels and empty groups. For
selection and matrix statistics check public output axes and pairwise NaN
semantics. `tests/python/conftest.py` redirects numbagg to mojagg for the
upstream snapshot: use the existing unregister/restore pattern for an
independent reference. Include a Mojo test for shared driver invariants.
