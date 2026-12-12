# mojagg: numbagg-compatible numerical kernels in Mojo

NaN-aware reductions, grouped operations, rolling windows, and matrix statistics with a Python API and compiled Mojo kernels.

[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/numpy-2.0%2B-blue.svg)](https://numpy.org/)

---

## At a glance

`mojagg` is a high-performance numerical library that provides a drop-in, compiled alternative to [numbagg](https://github.com/numbagg/numbagg). It implements fast, NaN-aware reductions, grouped aggregations, rolling windows, and matrix statistics written in [Mojo](https://www.modular.com/mojo) and compiled ahead-of-time (AOT) into a native extension.

- **numbagg-compatible API:** Familiar function names, keyword signatures, and missing-value behavior, tested against numbagg. See the dtype notes below for documented differences.
- **Zero JIT compilation latency:** Kernels are pre-compiled into native machine code. Unlike Numba, there is no first-call compilation delay.
- **Python-first distribution:** Distributed as standard binary wheels (`pip install mojagg`). End users do not need Mojo or a local compiler toolchain installed.
- **Drop-in registration:** Seamlessly integrates with [xarray](https://github.com/pydata/xarray) and existing numbagg pipelines via `mojagg.register()` or `mojagg.patch()`.
- **[See benchmark results](#benchmark-results--analysis):** Compare mojagg with numbagg by operation and workload, including inputs up to 3 GiB.

---

## Why mojagg?

This project was born out of a desire to learn Mojo through a real-world, practical codebase. In my experience, the fastest way to truly understand a new programming language is to implement a production-relevant system with it.

I chose to replicate `numbagg` because it is an essential library in the scientific Python ecosystem (powering much of Xarray) and implements fundamental algorithms with clean Python/Numba syntax while competing with compiled code. That makes numbagg exceptionally maintainable—one of the most important qualities for any numerical library.

Beyond learning the syntax, I wanted to test the performance of Mojo with algorithms that do not require extreme low-level programming. I wanted to see if Mojo could be that sweet spot between Python-level readability and bare-metal performance, and whether it could beat Numba under those conditions.

I did not originally plan to replicate the entire library—I initially set out to implement only a handful of algorithms. But after discovering that Mojo could match and in several functions substantially outperform Numba, I decided to complete the implementation, achieve full compatibility, and make it available.

Mojo is also an emerging language, so implementations like these can be useful beyond this project: they provide a more diverse set of real-world numerical algorithms with which to evaluate the language, its compiler, and its runtime behavior. The results should be interpreted as one practical data point rather than a complete benchmark of Mojo.

---

## Why Mojo?

I find Mojo's proposal compelling: a language that remains syntactically close to Python while compiling directly to machine code, featuring first-class SIMD primitives, and offering a unified programming model across different hardware targets (CPUs and GPUs).

Coming from Python, I am not a fan of the steep learning curve and syntax of lower-level alternatives like C++ or Rust. Mojo provides a practical candidate for developing high-performance algorithms without sacrificing time learning an entirely different language paradigm.

Furthermore, as AI-assisted software engineering continues to advance, having a language that is clean, readable, and consistent across hardware targets makes it easier to migrate existing Python code and write new high-performance kernels from scratch. A readable, expressive language with compiled performance represents an exciting foundation for the future of numerical computing.

---

## Installation & Quick Start

Install `mojagg` via `pip`:

```bash
pip install mojagg
```

### Requirements
- Python 3.10–3.15 are covered by the CI and release build matrices.
- NumPy `>= 2.0`
- Pre-compiled wheels include all native kernels; no Mojo installation is required for normal use.
- Release wheels target Linux x86-64, Linux ARM64, and Apple Silicon macOS. Windows users should install and run `mojagg` inside Ubuntu WSL.

### Quick Start

```python
import numpy as np
import mojagg

# 1. NaN-aware Reductions
values = np.array([[1.0, np.nan, 3.0], [4.0, 5.0, np.nan]])
mojagg.nansum(values, axis=1)
# array([4., 9.])

# 2. Grouped Aggregations
labels = np.array([0, 1, 0])
mojagg.group_nanmean(values[0], labels, axis=0)
# array([2., nan])

# 3. Moving / Rolling Windows
mojagg.move_mean(values[0], window=2, min_count=1)
# array([1., 1., 3.])
```

Direct calls do not modify `numbagg` or any other library. For integration with downstream packages like `xarray`, see [Compatibility Registration](#compatibility-registration).

---

## Compatibility Registration

`mojagg` can act as a drop-in replacement for `numbagg` in libraries such as [xarray](https://github.com/pydata/xarray). By registering `mojagg`, any module importing or calling `numbagg` will automatically resolve to `mojagg`'s compiled kernels.

### Scoped Patching (Recommended)

Use `mojagg.patch()` for scoped registration. In this example (`pip install mojagg xarray numbagg`), Xarray's `rolling_exp().mean()` calls `mojagg.move_exp_nanmean` through the registered `numbagg` API:

```python
import mojagg
import numpy as np
import xarray as xr

temperature = xr.DataArray(
    [10.0, np.nan, 15.0],
    dims="time",
    coords={"time": ["2026-01-01", "2026-01-02", "2026-01-03"]},
    name="temperature",
)

with mojagg.patch():
    smoothed = temperature.rolling_exp(time=3, window_type="span").mean()

print(smoothed.values)  # [10. 10. 14.]
```

The result keeps the `time` coordinates. Exiting the block restores the original `numbagg` functions.

### Global Registration

For process-wide registration across your entire application or interactive session:

```python
import mojagg

mojagg.register()

try:
    # All numbagg calls now dispatch to mojagg
    pass
finally:
    mojagg.unregister()
```

`is_registered()` returns `True` whenever `mojagg` is actively patching `numbagg`.

---

## Available Operations

All functions match the public signatures and return conventions of `numbagg`. The catalog is organized by operation family:

### Reductions
`allnan`, `anynan`, `count`, `nanargmax`, `nanargmin`, `nancount`, `nanmax`, `nanmean`, `nanmedian`, `nanmin`, `nanprod`, `nanquantile`, `nanstd`, `nansum`, `nanvar`

### Grouped Aggregations
`group_nanall`, `group_nanany`, `group_nanargmax`, `group_nanargmin`, `group_nancount`, `group_nanfirst`, `group_nanlast`, `group_nanmax`, `group_nanmean`, `group_nanmin`, `group_nanprod`, `group_nanstd`, `group_nansum`, `group_nansum_of_squares`, `group_nanvar`

Grouped reductions preserve native `uint32` and `uint64` inputs, except
variance and standard deviation, which promote integer inputs to `float64`.
Unsigned sums and products wrap at the input width. Unsigned means divide
the wrapped sum as integers, and extrema compare integers directly, avoiding
numbagg's `float64` rounding of large `uint64` values.

### Rolling Windows
`move_corr`, `move_cov`, `move_mean`, `move_std`, `move_sum`, `move_var`

### Exponentially Weighted Windows
`move_exp_nancorr`, `move_exp_nancount`, `move_exp_nancov`, `move_exp_nanmean`, `move_exp_nanstd`, `move_exp_nansum`, `move_exp_nanvar`

### Matrix Statistics
`nancorrmatrix`, `nancovmatrix`, `move_corrmatrix`, `move_covmatrix`, `move_exp_nancorrmatrix`, `move_exp_nancovmatrix`

### Fill Operations
`bfill`, `ffill`

### Semantics & Contracts
- **Axes & Broadcasting:** Full support for integer axes, `axis=None`, and generalized broadcasting matching NumPy/numbagg rules.
- **Degrees of Freedom:** `nanvar` and `nanstd` follow the numbagg default of `ddof=1`.
- **Grouped Labels:** Non-negative integer labels index the dense output; negative labels are ignored.
- **Quantiles:** `nanquantile` supports both scalar quantiles and vector quantiles (where the quantile dimension appears as the leading axis of the output).
- **Dtype Preservation:** Matches numbagg's exact return types, including preserving input float types across predicate operations.

---

## Configuration & Tuning

`mojagg` provides flexible thread and threshold configuration via context managers, function calls, or environment variables:

```python
import mojagg

# Temporary per-call configuration
with mojagg.config(parallel_threshold=50_000, parallel_min_groups=64, threads=8):
    mojagg.group_nansum(values, labels)

# Global runtime configuration
mojagg.set_config(backend="cpu", threads=4)

# Current thread settings
cfg = mojagg.get_config()
```

### Environment Variables
- `MOJAGG_PARALLEL_THRESHOLD`: Minimum estimated work for parallel dispatch (default: 100,000).
- `MOJAGG_PARALLEL_MIN_GROUPS`: Minimum number of slices for ordinary outer dispatch.
- `MOJAGG_THREADS`: Number of worker threads for parallel execution.
- `MOJAGG_DETERMINISTIC_SERIAL`: Set to `1` to disable within-core reduction splits while keeping outer parallelism.
- `MOJAGG_BACKEND`: Execution backend (`cpu`).

Ordinary outer parallelism requires enough slices and enough work per core.
Matrix batches use total pair-by-observation work and the same minimum slice
count. Single matrices can distribute disjoint pair tiles, and large
`nancount` cores can split into exact partial counts. Use `threads=1` to
disable worker-pool dispatch.

---

## Execution Model & Architecture

`mojagg` bridges Python NumPy arrays to compiled Mojo kernels using a generalized universal function (`guvectorize`) architecture:

```
Python Array (NumPy)
       │
       ▼
Python Facade (python/mojagg/)
  • Public validation, dtype promotion, and axis normalization
  • Public output presentation
       │
       ▼
Native Registry & Runner (src/mojagg/python/)
  • Select the compiled dtype case and borrow NumPy layouts
  • Plan once and allocate outputs from the kernel signature
       │
       ▼
guvectorize Driver (src/mojagg/drivers/)
  • Per-operand core axes and outer broadcasting
  • Compact typed core views and optional batches
  • Parallel scheduling and worker-local scratch
       │
       ▼
Compiled Mojo Kernel (src/mojagg/nanfuncs/, groupby/, moving/)
  • Explicit SIMD vectorization with masked NaN checks
  • Contiguous spans or explicit signed-stride views
```

For an in-depth explanation of descriptor ownership, core axes, and memory layout, see the [guvectorize Driver Reference](docs/guvectorize.md).

Supported layouts can batch adjacent cores into SIMD lanes without transposing
the input. Rolling moment kernels preserve the order of per-window updates,
while parallel scheduling distributes independent work across cores or matrix
tiles. Large floating-point `nancount` cores can also split into exact partial counts.

---

## Benchmark Results & Analysis

The December 4, 2026 `public` benchmark ran on Dask Jupyter (Intel Xeon
Platinum 8375C, eight CPUs available) with both mojagg and numbagg 0.9.4
configured for eight threads. It covered 28 workloads and 46 operations,
with inputs up to 3 GiB, two warm-ups, and five timed calls per measurement.

**[Interactive dashboard (HTML)](docs/benchmarks/index.html)** · **[Raw JSON results](docs/benchmarks/results.json)**

On GitHub, download `index.html` from the file view and open it in your
browser. The dashboard lets you compare timings and expand rows to inspect
allocation, numerical verification, and any errors.

### Performance Overview

Mojagg had a lower median wall time in **145 of 212 comparisons that passed
numerical verification**. It won all 26 comparable 3 GiB reduction tests.
Grouped and exponentially weighted operations were more mixed, and both fills
won on 3 GiB axis 0 but trailed on 3 GiB axis 1.

| Operation family | Mojagg wins / verified comparisons |
|---|---:|
| Reductions | 69 / 76 |
| Grouped reductions | 35 / 75 |
| Matrix statistics | 12 / 12 |
| Rolling windows | 17 / 22 |
| Exponential windows | 10 / 21 |
| Forward and backward fills | 2 / 6 |

The report keeps the four float32 mismatches (`nanstd`, `nanvar`, `move_mean`,
and `move_sum`) visible. The table excludes those, the six cases without a
numbagg `nanprod` adapter, and the two tuple-axis fill calls rejected by numbagg.

### Layout & Memory Considerations
Kernels declare whether they can read strided cores. The driver borrows
contiguous cores and supported uniform strides directly, and gathers other
layouts into reusable worker-local scratch. It never needs to copy the
entire input just to make its cores contiguous.

---

## Pros & Cons

An honest assessment of `mojagg` compared to `numbagg`:

### Advantages
1. **Instant First Execution:** No JIT warm-up latency. Kernels are pre-compiled and run at full speed on the very first invocation.
2. **Superior Reduction & Matrix Performance:** Substantially faster on large-scale reductions and multi-threaded covariance/correlation matrix operations.
3. **Lower Memory Footprint:** More conservative memory usage across quantile and matrix calculations.
4. **Clean Parallelization:** Straightforward multi-threading via `DispatchPolicy` without unpredictable Numba parallelization heuristics.
5. **No Compiler Dependencies for Users:** Installs cleanly via `pip` on standard Linux/WSL environments.
6. **Fast Sorting Routines:** Efficient sorting and partition implementations in Mojo.

### Limitations
1. **Rank Limit (`MAX_RANK = 8`):** Arrays are currently limited to 8 dimensions (sufficient for >95% of scientific workloads, but less than NumPy's theoretical 64).
2. **Maintenance Complexity:** Writing generic, type-safe Mojo drivers with manual SIMD intrinsics is more complex than maintaining high-level Numba code.
3. **Driver Scratch Copies:** Cores with unsupported strides require scratch staging.
4. **Preserved Numbagg Dtype Quirks:** Retains numbagg's convention of returning input dtypes for predicate reductions for 100% compatibility, adding complexity to the Python binding.
5. **No Native Windows Wheels:** Windows users and contributors run mojagg in Ubuntu WSL.

---

## Personal Development Experience

Building `mojagg` provided valuable firsthand experience with Mojo in its current evolutionary stage:

- **Generic Programming & `guvectorize`:** Mojo's support for variadic generics and compile-time tuple manipulation is still maturing. The native registry passes concrete signature tuples to a shared runner, which plans layouts independently of dtype.
- **NumPy Views vs. Contiguous Strides:** The driver describes prepared cores with compact `CoreView` values and uses scratch only when the declared kernel cannot read the original layout.
- **SIMD Vectorization:** Mojo's SIMD syntax is intuitive and expressive. Handling register tails cleanly when array lengths are not multiples of the vector register width was the primary implementation detail.
- **Compiler Maturity & JIT:** While compilation of dozens of specialized kernel variants takes noticeable time, the ability to iterate using the JIT was invaluable during kernel development.
- **AI-Assisted Development:** Rapid syntax changes across Mojo compiler versions often led AI models to suggest outdated syntax, necessitating strict automated parity tests and compiler verification.
- **Windows Workflow:** In the absence of a native Windows Mojo compiler, developing a unified PowerShell wrapper (`scripts/mojagg.ps1`) targeting Ubuntu WSL created a seamless local development workflow.

---

## Contributing: Implementing an Operation

Extending `mojagg` with a new operation follows a five-step path:

1. **Mojo Kernel:** Declare a typed `CoreView` signature and implement the numerical operation over one prepared core.
2. **Native Binding:** Add an operation case and its supported dtypes to the family registry; reuse the shared runner.
3. **Python Facade:** Add the public function with validation, promotion, and public axis placement.
4. **Parity Tests:** Add test cases under `tests/python/` verifying 100% numerical and exception parity against `numbagg`.
5. **Benchmark:** Add the function to the benchmark suite (`benchmarks/`) to validate performance across data sizes and layouts.

For detailed rules on memory ownership, core axes, and driver contracts, consult the [guvectorize Driver Reference](docs/guvectorize.md) and [`AGENTS.md`](AGENTS.md).

---

## Local Development (WSL)

Contributors working on Windows use the unified PowerShell wrapper, which transparently executes all commands inside Ubuntu WSL:

```powershell
# Verify environment and dependencies
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/mojagg.ps1 doctor

# Refresh locked dependencies
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/mojagg.ps1 update

# Build native extension
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/mojagg.ps1 build

# Run Mojo unit tests
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/mojagg.ps1 test-mojo

# Run Python parity tests vs numbagg
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/mojagg.ps1 test-python

# Format and lint
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/mojagg.ps1 format
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/mojagg.ps1 lint

# Run local benchmark suite
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/mojagg.ps1 bench-public --profile quick
```

The default environment uses Python 3.14 with Mojo 1.2 and MAX 26.7.
Use `--env py315` to build or test with Python 3.15. That environment
keeps Mojo 1.1 and MAX 26.6 because the newer Modular packages require
Python below 3.15.

Native builds are incremental. Python-only changes reuse the existing
extensions, changes confined to one Mojo family rebuild that family, and
changes to shared Mojo code rebuild all families. A changed toolchain,
Python ABI, or CPU target also invalidates the affected extensions. The build
reports which extensions it reused and how long each compilation took.
Use `scripts/mojagg.ps1 build --force` to invoke Mojo for every requested
extension. Builds use `-O3` and compile independent extensions in parallel.
The moving extension disables implicit floating-point fusion to preserve
rounding in rolling moments across CPU targets.

---

## Roadmap

Future development directions and exploration areas:

- **Nested Parallelism:** Explore inner-loop parallelization within individual cores while balancing outer-dimension slicing to avoid CPU thread oversubscription.
- **Simplified Generic Signatures:** Refactor driver and kernel signatures as Mojo's metaprogramming and variadic generic capabilities mature.
- **Additional Operations:** Implement algorithms not covered by numbagg (such as `rankdata` to remove the runtime dependency on SciPy).
- **Non-NaN Baseline Kernels:** Explore pure non-NaN kernel variants to evaluate how compiled Mojo kernels compare directly against baseline NumPy implementations.
- **Kernel Optimization:** Continue optimizing the existing algorithms by testing different SIMD widths and unroll factors, and by evaluating additional SIMD capabilities where they fit the workload.

---

## Maintenance Automation

The repository includes scheduled CI workflows to maintain stability across ecosystem updates:
- [`mojo-watch.yml`](.github/workflows/mojo-watch.yml): Tracks new Modular MAX releases and drafts toolchain updates.
- [`python-support-watch.yml`](.github/workflows/python-support-watch.yml): Monitors CPython releases and NumPy compatibility.
- [`pr-review.yml`](.github/workflows/pr-review.yml): Automated pull request checks for test parity and benchmark evidence.

---

## License & Acknowledgments

- **License:** Released under the [BSD-3-Clause License](LICENSE).
- **Acknowledgments:** Inspired by and API-compatible with [numbagg](https://github.com/numbagg/numbagg) (BSD-3). Group-label conventions follow [numpy-groupies](https://github.com/ml31415/numpy-groupies).
