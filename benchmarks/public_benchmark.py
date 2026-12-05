"""Run the manual mojagg performance comparison and build a standalone report.

The public benchmark is deliberately separate from the CodSpeed suite. It is
intended for an occasional, pinned-hardware run (for example on AWS), while
``benchmarks/codspeed`` stays small enough to run on every change.

The configuration is object based so each workload owns all of its data
choices. A typical custom run looks like this::

    from benchmarks.public_benchmark import Public, run_benchmark

    suite = Public()
    suite.reduction_functions = ["nansum", "nanmean"]
    suite.reduction_tests[0].nan_fraction = 0.20
    suite.reduction_tests[0].implementations = ("mojagg", "numbagg")
    suite.groupby_tests[0].num_groups = 4096
    run_benchmark(suite, "docs/benchmarks/latest/index.html")

The generated HTML has no external assets or CDN dependencies. It can be
copied into a static documentation site and opened directly from disk.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import os
import platform
import re
import statistics
import sys
import threading
import time
import tracemalloc
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

import mojagg

Axis = int | tuple[int, ...] | None
IMPLEMENTATION_NAMES = ("mojagg", "numbagg")
_ONE_GIB_F64_ELEMENTS = (1 << 30) // np.dtype(np.float64).itemsize
_THREE_GIB_F64_ELEMENTS = (3 << 30) // np.dtype(np.float64).itemsize
# Matrix functions allocate a (..., vars, vars) output, which can dwarf the
# input for skewed shapes (e.g. many vars, few obs). Cap the *output* alone
# to this budget so a case can never silently try to allocate tens of GiB.
_MATRIX_OUTPUT_BUDGET_BYTES = 3 << 30

REDUCTION_FUNCTIONS = [
    "allnan",
    "anynan",
    "nanargmax",
    "nanargmin",
    "nancount",
    "nanmax",
    "nanmean",
    "nanmedian",
    "nanmin",
    "nanprod",
    "nanquantile",
    "nanstd",
    "nansum",
    "nanvar",
]

GROUPBY_FUNCTIONS = [
    "group_nanall",
    "group_nanany",
    "group_nanargmax",
    "group_nanargmin",
    "group_nancount",
    "group_nanfirst",
    "group_nanlast",
    "group_nanmax",
    "group_nanmean",
    "group_nanmin",
    "group_nanprod",
    "group_nanstd",
    "group_nansum",
    "group_nansum_of_squares",
    "group_nanvar",
]

MATRIX_FUNCTIONS = ["nancorrmatrix", "nancovmatrix"]
ROLLING_FUNCTIONS = [
    "move_corr",
    "move_cov",
    "move_mean",
    "move_std",
    "move_sum",
    "move_var",
]
EXPONENTIAL_FUNCTIONS = [
    "move_exp_nancorr",
    "move_exp_nancount",
    "move_exp_nancov",
    "move_exp_nanmean",
    "move_exp_nanstd",
    "move_exp_nansum",
    "move_exp_nanvar",
]
FILL_FUNCTIONS = ["bfill", "ffill"]


@dataclass
class ReductionTest:
    """One reduction workload, including its complete input configuration."""

    name: str
    shape: tuple[int, ...]
    dtype: str = "float64"
    axis: Axis = 0
    nan_fraction: float = 0.10
    nan_pattern: str = "random"
    seed: int = 0
    ddof: int = 1
    quantiles: tuple[float, ...] = (0.5,)
    implementations: tuple[str, ...] = IMPLEMENTATION_NAMES


@dataclass
class GroupByTest:
    """One grouped reduction workload and its label cardinality controls."""

    name: str
    shape: tuple[int, ...]
    dtype: str = "float64"
    axis: Axis = 0
    label_shape: tuple[int, ...] | None = None
    label_dtype: str = "int32"
    num_groups: int = 256
    nan_fraction: float = 0.10
    nan_pattern: str = "random"
    seed: int = 0
    ddof: int = 1
    implementations: tuple[str, ...] = IMPLEMENTATION_NAMES


@dataclass
class MatrixTest:
    """One static covariance/correlation matrix workload."""

    name: str
    shape: tuple[int, ...]
    dtype: str = "float64"
    axis: tuple[int, int] = (0, 1)
    nan_fraction: float = 0.10
    nan_pattern: str = "random"
    seed: int = 0
    implementations: tuple[str, ...] = IMPLEMENTATION_NAMES


def _matrix_output_bytes(test: MatrixTest) -> int:
    """Bytes needed for a matrix test's ``(..., vars, vars)`` output.

    The output is quadratic in the number of variables, so it can dwarf the
    input for skewed shapes (many vars, few obs) even when the input itself
    is small.
    """

    ndim = len(test.shape)
    vars_axis, obs_axis = (a % ndim for a in test.axis)
    vars_count = test.shape[vars_axis]
    batch = 1
    for dim_index, dim_size in enumerate(test.shape):
        if dim_index not in (vars_axis, obs_axis):
            batch *= dim_size
    return batch * vars_count * vars_count * np.dtype(test.dtype).itemsize


def _validate_matrix_tests(tests: list[MatrixTest]) -> None:
    """Guard against matrix cases whose output would blow past the budget.

    ``nancorrmatrix``/``nancovmatrix`` allocate a square ``vars x vars``
    output, so a shape with many "vars" and few "obs" (e.g. a tall matrix)
    can silently require tens of GiB even though the raw input is tiny.
    """

    for test in tests:
        output_bytes = _matrix_output_bytes(test)
        if output_bytes > _MATRIX_OUTPUT_BUDGET_BYTES:
            raise ValueError(
                f"matrix test {test.name!r} would allocate a "
                f"{_format_bytes(output_bytes)} output for shape {test.shape} "
                f"axis={test.axis}; exceeds the "
                f"{_format_bytes(_MATRIX_OUTPUT_BUDGET_BYTES)} output budget. "
                "Reduce the number of vars (the axis[0]/axis[1] dimensions) "
                "for this case."
            )


@dataclass
class RollingTest:
    """One trailing moving-window workload."""

    name: str
    shape: tuple[int, ...]
    dtype: str = "float64"
    axis: int = 0
    window: int = 32
    min_count: int | None = None
    nan_fraction: float = 0.10
    second_nan_fraction: float | None = None
    nan_pattern: str = "random"
    seed: int = 0
    implementations: tuple[str, ...] = IMPLEMENTATION_NAMES


@dataclass
class ExponentialTest:
    """One exponentially weighted moving workload."""

    name: str
    shape: tuple[int, ...]
    dtype: str = "float64"
    axis: int = 0
    alpha: float = 0.15
    min_weight: float = 0.0
    nan_fraction: float = 0.10
    second_nan_fraction: float | None = None
    nan_pattern: str = "random"
    seed: int = 0
    implementations: tuple[str, ...] = IMPLEMENTATION_NAMES


@dataclass
class FillTest:
    """One forward/backward fill workload."""

    name: str
    shape: tuple[int, ...]
    dtype: str = "float64"
    axis: Axis = 0
    limit: int | None = None
    nan_fraction: float = 0.10
    nan_pattern: str = "blocks"
    seed: int = 0
    implementations: tuple[str, ...] = IMPLEMENTATION_NAMES


@dataclass
class BenchmarkSuite:
    """Composable public benchmark configuration.

    The lists and function selections are intentionally public mutable
    attributes. Construct ``Public`` or ``Quick``, then edit only the cases
    and functions relevant to a run.
    """

    name: str = "custom"
    device_name: str | None = None
    reduction_tests: list[ReductionTest] = field(default_factory=list)
    groupby_tests: list[GroupByTest] = field(default_factory=list)
    matrix_tests: list[MatrixTest] = field(default_factory=list)
    rolling_tests: list[RollingTest] = field(default_factory=list)
    exponential_tests: list[ExponentialTest] = field(default_factory=list)
    fill_tests: list[FillTest] = field(default_factory=list)
    reduction_functions: list[str] = field(default_factory=lambda: list(REDUCTION_FUNCTIONS))
    groupby_functions: list[str] = field(default_factory=lambda: list(GROUPBY_FUNCTIONS))
    matrix_functions: list[str] = field(default_factory=lambda: list(MATRIX_FUNCTIONS))
    rolling_functions: list[str] = field(default_factory=lambda: list(ROLLING_FUNCTIONS))
    exponential_functions: list[str] = field(default_factory=lambda: list(EXPONENTIAL_FUNCTIONS))
    fill_functions: list[str] = field(default_factory=lambda: list(FILL_FUNCTIONS))
    warmups: int = 1
    repeats: int = 5
    verify_results: bool = True
    include_numbagg: bool = True

    def __post_init__(self) -> None:
        _validate_matrix_tests(self.matrix_tests)


class Quick(BenchmarkSuite):
    """A small complete suite suitable for local smoke checks."""

    def __init__(self, **overrides: Any):
        defaults: dict[str, Any] = {
            "name": "quick",
            "reduction_tests": [
                ReductionTest("2d_axis1", (8, 4096), axis=1, nan_fraction=0.10, seed=11),
                ReductionTest(
                    "3d_multi_axis",
                    (4, 16, 128),
                    dtype="float32",
                    axis=(1, 2),
                    nan_fraction=0.20,
                    seed=12,
                ),
            ],
            "groupby_tests": [
                GroupByTest(
                    "1d_128_groups",
                    (16_384,),
                    axis=0,
                    num_groups=128,
                    label_dtype="int32",
                    nan_fraction=0.10,
                    seed=21,
                ),
                GroupByTest(
                    "2d_axis1_64_groups",
                    (8, 2048),
                    axis=1,
                    num_groups=64,
                    label_dtype="int64",
                    nan_fraction=0.20,
                    seed=22,
                ),
            ],
            "matrix_tests": [
                MatrixTest("32_vars_512_obs", (32, 512), axis=(0, 1), seed=31),
                MatrixTest("batched", (4, 16, 256), axis=(1, 2), seed=32),
            ],
            "rolling_tests": [
                RollingTest(
                    "2d_axis1_window32",
                    (8, 4096),
                    axis=1,
                    window=32,
                    min_count=16,
                    nan_fraction=0.10,
                    seed=41,
                )
            ],
            "exponential_tests": [
                ExponentialTest(
                    "2d_axis1_alpha015",
                    (8, 4096),
                    axis=1,
                    alpha=0.15,
                    nan_fraction=0.10,
                    seed=51,
                )
            ],
            "fill_tests": [FillTest("2d_axis1_blocks", (8, 4096), axis=1, limit=32, seed=61)],
            "warmups": 1,
            "repeats": 3,
        }
        defaults.update(overrides)
        super().__init__(**defaults)


class Public(BenchmarkSuite):
    """The default AWS/publication suite.

    It covers contiguous and batched inputs, multiple positive axis layouts,
    several NaN densities, and group cardinality. Cases focus on float64;
    float32 is exercised only on a contiguous case per family so dtype
    coverage does not multiply the case count. It includes 3 GiB float64
    cases for each non-matrix operation family (matrix cases stay at 1 GiB
    because they scale as vars x obs), with matching axis=0 and axis=1
    variants so the non-contiguous axis=0 path is measured at the same scale
    as the contiguous axis=1 path. Cases are prepared serially to keep the
    peak working set suitable for a 10 GiB host. Those large cases compare
    mojagg with numbagg.
    """

    def __init__(self, **overrides: Any):
        defaults: dict[str, Any] = {
            "name": "public",
            "reduction_tests": [
                ReductionTest("1d_clean_f64", (3_000_000,), axis=0, nan_fraction=0.0, seed=101),
                ReductionTest(
                    "1d_contig_clean_f32",
                    (3_000_000,),
                    dtype="float32",
                    axis=0,
                    nan_fraction=0.0,
                    seed=105,
                ),
                ReductionTest(
                    "32x_3gib_clean_f64_axis1",
                    (32, _THREE_GIB_F64_ELEMENTS // 32),
                    axis=1,
                    nan_fraction=0.0,
                    seed=104,
                    implementations=("mojagg", "numbagg"),
                ),
                ReductionTest(
                    "3gib_clean_f64_axis0",
                    (_THREE_GIB_F64_ELEMENTS // 32, 32),
                    axis=0,
                    nan_fraction=0.0,
                    seed=106,
                    implementations=("mojagg", "numbagg"),
                ),
                ReductionTest("2d_nan_f64", (32, 16_384), axis=1, nan_fraction=0.10, seed=102),
                ReductionTest(
                    "3d_multi_axis_f64",
                    (8, 125, 3_000),
                    axis=(1, 2),
                    nan_fraction=0.25,
                    nan_pattern="blocks",
                    seed=103,
                ),
            ],
            "groupby_tests": [
                GroupByTest(
                    "1d_256_groups",
                    (3_000_000,),
                    axis=0,
                    num_groups=256,
                    label_dtype="int32",
                    nan_fraction=0.05,
                    seed=201,
                ),
                GroupByTest(
                    "16x_3gib_16k_groups_axis1",
                    (16, _THREE_GIB_F64_ELEMENTS // 16),
                    axis=1,
                    num_groups=16_384,
                    label_dtype="int32",
                    nan_fraction=0.10,
                    seed=204,
                    implementations=("mojagg", "numbagg"),
                ),
                GroupByTest(
                    "3gib_16k_groups_axis0",
                    (_THREE_GIB_F64_ELEMENTS // 16, 16),
                    axis=0,
                    num_groups=16_384,
                    label_dtype="int32",
                    nan_fraction=0.10,
                    seed=205,
                    implementations=("mojagg", "numbagg"),
                ),
                GroupByTest(
                    "1d_16k_groups",
                    (3_000_000,),
                    axis=0,
                    num_groups=16_384,
                    label_dtype="int64",
                    nan_fraction=0.10,
                    seed=202,
                ),
                GroupByTest(
                    "2d_axis1_1k_groups",
                    (16, 16_384),
                    axis=1,
                    num_groups=1_024,
                    label_dtype="int32",
                    nan_fraction=0.20,
                    seed=203,
                ),
            ],
            "matrix_tests": [
                MatrixTest(
                    "32_vars_32k_obs", (32, 32_768), axis=(0, 1), nan_fraction=0.05, seed=301
                ),
                MatrixTest(
                    "square_1k_vars_1k_obs",
                    (1_024, 1_024),
                    axis=(0, 1),
                    nan_fraction=0.05,
                    seed=304,
                ),
                MatrixTest(
                    "wide_16_vars_64k_obs",
                    (16, 65_536),
                    axis=(0, 1),
                    nan_fraction=0.05,
                    seed=305,
                ),
                MatrixTest(
                    # Keep vars small even though rows >> columns: the
                    # nancorrmatrix/nancovmatrix output is vars x vars, so a
                    # 64k-vars case would try to allocate a 32 GiB array.
                    "tall_8192_vars_128_obs",
                    (8_192, 128),
                    axis=(0, 1),
                    nan_fraction=0.05,
                    seed=306,
                ),
                MatrixTest(
                    "32_vars_1gib_obs",
                    (32, _ONE_GIB_F64_ELEMENTS // 32),
                    axis=(0, 1),
                    nan_fraction=0.05,
                    seed=303,
                    implementations=("mojagg", "numbagg"),
                ),
                MatrixTest(
                    "batched_16_vars_8k_obs",
                    (8, 16, 8_192),
                    axis=(1, 2),
                    nan_fraction=0.15,
                    seed=302,
                ),
            ],
            "rolling_tests": [
                RollingTest(
                    "8x400k_window128",
                    (8, 400_000),
                    axis=1,
                    window=128,
                    min_count=64,
                    nan_fraction=0.05,
                    second_nan_fraction=0.08,
                    seed=401,
                ),
                RollingTest(
                    "1d_contig_window32_f32",
                    (3_000_000,),
                    dtype="float32",
                    axis=0,
                    window=32,
                    min_count=16,
                    nan_fraction=0.05,
                    second_nan_fraction=0.08,
                    seed=402,
                ),
                RollingTest(
                    "16x_3gib_window128_axis1",
                    (16, _THREE_GIB_F64_ELEMENTS // 16),
                    axis=1,
                    window=128,
                    min_count=64,
                    nan_fraction=0.05,
                    second_nan_fraction=0.08,
                    seed=403,
                    implementations=("mojagg", "numbagg"),
                ),
                RollingTest(
                    "3gib_window128_axis0",
                    (_THREE_GIB_F64_ELEMENTS // 16, 16),
                    axis=0,
                    window=128,
                    min_count=64,
                    nan_fraction=0.05,
                    second_nan_fraction=0.08,
                    seed=404,
                    implementations=("mojagg", "numbagg"),
                ),
            ],
            "exponential_tests": [
                ExponentialTest(
                    "8x400k_alpha015",
                    (8, 400_000),
                    axis=1,
                    alpha=0.15,
                    nan_fraction=0.05,
                    second_nan_fraction=0.08,
                    seed=501,
                ),
                ExponentialTest(
                    "16x_3gib_alpha015_axis1",
                    (16, _THREE_GIB_F64_ELEMENTS // 16),
                    axis=1,
                    alpha=0.15,
                    nan_fraction=0.05,
                    second_nan_fraction=0.08,
                    seed=503,
                    implementations=("mojagg", "numbagg"),
                ),
                ExponentialTest(
                    "3gib_alpha015_axis0",
                    (_THREE_GIB_F64_ELEMENTS // 16, 16),
                    axis=0,
                    alpha=0.15,
                    nan_fraction=0.05,
                    second_nan_fraction=0.08,
                    seed=504,
                    implementations=("mojagg", "numbagg"),
                ),
            ],
            "fill_tests": [
                FillTest(
                    "8x625k_axis1_blocks",
                    (8, 625_000),
                    axis=1,
                    limit=128,
                    nan_fraction=0.20,
                    seed=601,
                ),
                FillTest(
                    "16x_3gib_axis1_blocks",
                    (16, _THREE_GIB_F64_ELEMENTS // 16),
                    axis=1,
                    limit=128,
                    nan_fraction=0.20,
                    seed=603,
                    implementations=("mojagg", "numbagg"),
                ),
                FillTest(
                    "3gib_axis0_blocks",
                    (_THREE_GIB_F64_ELEMENTS // 16, 16),
                    axis=0,
                    limit=128,
                    nan_fraction=0.20,
                    seed=604,
                    implementations=("mojagg", "numbagg"),
                ),
                FillTest(
                    "3d_multi_axis_blocks",
                    (8, 125, 3_000),
                    axis=(1, 2),
                    limit=64,
                    nan_fraction=0.25,
                    seed=602,
                ),
            ],
            "warmups": 2,
            "repeats": 5,
        }
        defaults.update(overrides)
        super().__init__(**defaults)


class Stress(Public):
    """A higher-repeat starting point for a dedicated machine."""

    def __init__(self, **overrides: Any):
        defaults: dict[str, Any] = {"name": "stress", "warmups": 2, "repeats": 7}
        defaults.update(overrides)
        super().__init__(**defaults)


@dataclass
class _PreparedCase:
    values: np.ndarray
    second: np.ndarray | None = None
    labels: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _case_implementations(case: Any) -> tuple[str, ...]:
    configured = getattr(case, "implementations", IMPLEMENTATION_NAMES)
    if isinstance(configured, str):
        raise ValueError(f"{case.name}: implementations must be a sequence of package names")
    try:
        selected = tuple(configured)
    except TypeError as exc:
        raise ValueError(
            f"{case.name}: implementations must be a sequence of package names"
        ) from exc
    if not selected:
        raise ValueError(f"{case.name}: implementations must include mojagg")
    if any(not isinstance(name, str) for name in selected):
        raise ValueError(f"{case.name}: implementations must contain only package names")
    unknown = tuple(name for name in selected if name not in IMPLEMENTATION_NAMES)
    if unknown:
        names = ", ".join(repr(name) for name in unknown)
        raise ValueError(f"{case.name}: unknown implementation(s): {names}")
    if len(set(selected)) != len(selected):
        raise ValueError(f"{case.name}: implementations must not contain duplicates")
    if "mojagg" not in selected:
        raise ValueError(f"{case.name}: implementations must include mojagg")
    return tuple(name for name in IMPLEMENTATION_NAMES if name in selected)


@dataclass
class _Timing:
    median_ns: float
    minimum_ns: float
    p95_ns: float
    median_memory_bytes: float
    median_cpu_wall_ratio: float


def _log(message: str) -> None:
    timestamp = datetime.now().astimezone().strftime("%H:%M:%S")
    print(f"[benchmark {timestamp}] {message}", flush=True)


def _format_bytes(value: int | float) -> str:
    amount = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if amount < 1024 or unit == "TiB":
            return f"{amount:.1f}{unit}"
        amount /= 1024
    return f"{amount:.1f}TiB"


def _format_duration(ns: float) -> str:
    if ns < 1_000_000:
        return f"{ns / 1_000:.1f}ms"
    if ns < 1_000_000_000:
        return f"{ns / 1_000_000:.2f}s"
    return f"{ns / 1_000_000_000:.2f}s"


def _prepared_bytes(prepared: _PreparedCase) -> int:
    return sum(
        array.nbytes
        for array in (prepared.values, prepared.second, prepared.labels)
        if array is not None
    )


def _process_thread_count() -> int:
    status = _read_text_file("/proc/self/status")
    if status:
        for line in status.splitlines():
            key, separator, value = line.partition(":")
            if separator and key.strip() == "Threads":
                try:
                    return int(value.strip())
                except ValueError:
                    break
    return threading.active_count()


def _dispatch_dimensions(case: Any) -> tuple[int, int] | None:
    shape = getattr(case, "shape", None)
    axis = getattr(case, "axis", None)
    if shape is None or axis is None and not hasattr(case, "axis"):
        return None
    axes = _axis_tuple(axis, len(shape))
    selected = set(axes)
    inner = math.prod(shape[index] for index in axes)
    outer = math.prod(shape[index] for index in range(len(shape)) if index not in selected)
    return int(outer), int(inner)


def _dispatch_hint(case: Any, mojagg_config: Mapping[str, Any] | None) -> str:
    dimensions = _dispatch_dimensions(case)
    if dimensions is None or mojagg_config is None:
        return ""
    outer, inner = dimensions
    minimum_groups = int(mojagg_config["parallel_min_groups"])
    threshold = int(mojagg_config["parallel_threshold"])
    eligible = outer >= minimum_groups and inner >= threshold
    return (
        f" dispatch_outer={outer:,} dispatch_inner={inner:,}"
        f" parallel_candidate={'yes' if eligible else 'no'}"
        f" (min_outer={minimum_groups:,} min_inner={threshold:,})"
    )


def _run_logged_call(label: str, call: Callable[[], Any]) -> Any:
    _log(f"START {label}")
    wall_started = time.perf_counter_ns()
    cpu_started = time.process_time_ns()
    try:
        result = call()
    except Exception as exc:
        elapsed = time.perf_counter_ns() - wall_started
        _log(f"ERROR {label}: {type(exc).__name__}: {exc} after {_format_duration(elapsed)}")
        raise
    elapsed = time.perf_counter_ns() - wall_started
    cpu_elapsed = time.process_time_ns() - cpu_started
    ratio = cpu_elapsed / elapsed if elapsed else 0.0
    _log(
        f"DONE {label} wall={_format_duration(elapsed)}"
        f" cpu/wall={ratio:.2f}x threads_after={_process_thread_count()}"
    )
    return result


def _axis_tuple(axis: Axis, ndim: int) -> tuple[int, ...]:
    if axis is None:
        return tuple(range(ndim))
    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    if not axes:
        raise ValueError("benchmark axes cannot be empty")
    if any(value < 0 for value in axes):
        raise ValueError("benchmark workloads use non-negative axes")
    if len(set(axes)) != len(axes) or any(value >= ndim for value in axes):
        raise ValueError(f"invalid benchmark axes {axes} for ndim={ndim}")
    return axes


def _axis_text(axis: Axis) -> str:
    if axis is None:
        return "all"
    if isinstance(axis, tuple):
        return "(" + ", ".join(str(value) for value in axis) + ")"
    return str(axis)


def _validate_fraction(value: float) -> float:
    value = float(value)
    if not 0 <= value <= 1:
        raise ValueError(f"nan_fraction must be between 0 and 1; got {value}")
    return value


def _nan_mask(size: int, fraction: float, pattern: str, rng: np.random.Generator) -> np.ndarray:
    fraction = _validate_fraction(fraction)
    if fraction == 0:
        return np.zeros(size, dtype=bool)
    if fraction == 1:
        return np.ones(size, dtype=bool)
    if pattern == "random":
        return rng.random(size) < fraction
    if pattern == "periodic":
        period = max(2, round(1 / fraction))
        return np.arange(size) % period == 0
    if pattern == "blocks":
        block = max(1, round(1 / fraction))
        period = block * 4
        return np.arange(size) % period < block
    raise ValueError(f"unknown NaN pattern {pattern!r}")


def _make_values(
    shape: tuple[int, ...],
    dtype: str,
    nan_fraction: float,
    nan_pattern: str,
    seed: int,
) -> np.ndarray:
    dtype_obj = np.dtype(dtype)
    rng = np.random.default_rng(seed)
    if np.issubdtype(dtype_obj, np.floating):
        values = rng.normal(loc=1.0, scale=0.25, size=shape).astype(dtype_obj)
        mask = _nan_mask(values.size, nan_fraction, nan_pattern, rng).reshape(shape)
        values[mask] = np.nan
        return values
    if _validate_fraction(nan_fraction):
        raise ValueError(f"NaN fractions require a floating dtype; got {dtype_obj}")
    if np.issubdtype(dtype_obj, np.integer):
        return rng.integers(-100, 100, size=shape, dtype=dtype_obj)
    if dtype_obj == np.dtype(bool):
        return rng.integers(0, 2, size=shape, dtype=np.int8).astype(bool)
    raise TypeError(f"unsupported benchmark dtype {dtype_obj}")


def _ensure_reduction_values(values: np.ndarray, axis: Axis) -> None:
    """Leave one finite value in every reduction slice for arg reductions."""

    if not np.issubdtype(values.dtype, np.floating) or not np.isnan(values).any():
        return
    axes = _axis_tuple(axis, values.ndim)
    moved = np.moveaxis(values, axes, tuple(range(values.ndim - len(axes), values.ndim)))
    flattened = moved.reshape(moved.shape[: -len(axes)] + (-1,))
    flattened[..., 0] = 1.0


def _prepare_reduction(test: ReductionTest) -> _PreparedCase:
    values = _make_values(
        test.shape,
        test.dtype,
        test.nan_fraction,
        test.nan_pattern,
        test.seed,
    )
    _ensure_reduction_values(values, test.axis)
    return _PreparedCase(
        values,
        metadata={
            "shape": list(test.shape),
            "dtype": str(np.dtype(test.dtype)),
            "axis": _axis_text(test.axis),
            "nan_fraction": test.nan_fraction,
            "nan_pattern": test.nan_pattern,
            "ddof": test.ddof,
        },
    )


def _prepare_groupby(test: GroupByTest) -> _PreparedCase:
    values = _make_values(
        test.shape,
        test.dtype,
        test.nan_fraction,
        test.nan_pattern,
        test.seed,
    )
    axes = _axis_tuple(test.axis, values.ndim)
    expected_label_shape = tuple(values.shape[axis] for axis in axes)
    label_shape = expected_label_shape if test.label_shape is None else tuple(test.label_shape)
    if label_shape != expected_label_shape:
        raise ValueError(
            f"{test.name}: label_shape {label_shape} must match reduced shape "
            f"{expected_label_shape}"
        )
    if test.num_groups <= 0:
        raise ValueError(f"{test.name}: num_groups must be positive")
    label_dtype = np.dtype(test.label_dtype)
    if label_dtype not in (np.dtype("int32"), np.dtype("int64")):
        raise ValueError(f"{test.name}: label_dtype must be int32 or int64")
    if test.num_groups > int(np.prod(label_shape, dtype=np.int64)):
        raise ValueError(f"{test.name}: num_groups exceeds the number of label positions")
    rng = np.random.default_rng(test.seed + 10_000)
    labels = rng.integers(0, test.num_groups, size=label_shape, dtype=label_dtype)
    # Populate every group at least once so arg/min/max workloads have useful
    # dense outputs without introducing negative-label compatibility cases.
    labels.reshape(-1)[: test.num_groups] = np.arange(test.num_groups, dtype=label_dtype)
    _ensure_reduction_values(values, test.axis)
    return _PreparedCase(
        values,
        labels=labels,
        metadata={
            "shape": list(test.shape),
            "dtype": str(np.dtype(test.dtype)),
            "axis": _axis_text(test.axis),
            "label_shape": list(label_shape),
            "label_dtype": str(label_dtype),
            "num_groups": test.num_groups,
            "nan_fraction": test.nan_fraction,
            "nan_pattern": test.nan_pattern,
            "ddof": test.ddof,
        },
    )


def _prepare_matrix(test: MatrixTest) -> _PreparedCase:
    values = _make_values(
        test.shape,
        test.dtype,
        test.nan_fraction,
        test.nan_pattern,
        test.seed,
    )
    _ensure_reduction_values(values, test.axis)
    return _PreparedCase(
        values,
        metadata={
            "shape": list(test.shape),
            "dtype": str(np.dtype(test.dtype)),
            "axis": _axis_text(test.axis),
            "nan_fraction": test.nan_fraction,
            "nan_pattern": test.nan_pattern,
        },
    )


def _prepare_pair(
    shape: tuple[int, ...],
    dtype: str,
    nan_fraction: float,
    second_nan_fraction: float | None,
    nan_pattern: str,
    seed: int,
) -> _PreparedCase:
    first = _make_values(shape, dtype, nan_fraction, nan_pattern, seed)
    second = _make_values(
        shape,
        dtype,
        nan_fraction if second_nan_fraction is None else second_nan_fraction,
        nan_pattern,
        seed + 1,
    )
    return _PreparedCase(first, second=second)


def _prepare_rolling(test: RollingTest) -> _PreparedCase:
    prepared = _prepare_pair(
        test.shape,
        test.dtype,
        test.nan_fraction,
        test.second_nan_fraction,
        test.nan_pattern,
        test.seed,
    )
    prepared.metadata = {
        "shape": list(test.shape),
        "dtype": str(np.dtype(test.dtype)),
        "axis": _axis_text(test.axis),
        "window": test.window,
        "min_count": test.min_count,
        "nan_fraction": test.nan_fraction,
        "second_nan_fraction": test.second_nan_fraction,
        "nan_pattern": test.nan_pattern,
    }
    return prepared


def _prepare_exponential(test: ExponentialTest) -> _PreparedCase:
    prepared = _prepare_pair(
        test.shape,
        test.dtype,
        test.nan_fraction,
        test.second_nan_fraction,
        test.nan_pattern,
        test.seed,
    )
    prepared.metadata = {
        "shape": list(test.shape),
        "dtype": str(np.dtype(test.dtype)),
        "axis": _axis_text(test.axis),
        "alpha": test.alpha,
        "min_weight": test.min_weight,
        "nan_fraction": test.nan_fraction,
        "second_nan_fraction": test.second_nan_fraction,
        "nan_pattern": test.nan_pattern,
    }
    return prepared


def _prepare_fill(test: FillTest) -> _PreparedCase:
    values = _make_values(
        test.shape,
        test.dtype,
        test.nan_fraction,
        test.nan_pattern,
        test.seed,
    )
    return _PreparedCase(
        values,
        metadata={
            "shape": list(test.shape),
            "dtype": str(np.dtype(test.dtype)),
            "axis": _axis_text(test.axis),
            "limit": test.limit,
            "nan_fraction": test.nan_fraction,
            "nan_pattern": test.nan_pattern,
        },
    )


def _optional_import(name: str) -> Any | None:
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def _reduction_call(module: Any, function: str, case: ReductionTest, prepared: _PreparedCase):
    function_obj = getattr(module, function)
    if function == "nanquantile":
        quantiles: float | np.ndarray
        quantiles = case.quantiles[0] if len(case.quantiles) == 1 else np.asarray(case.quantiles)
        return function_obj(prepared.values, quantiles, axis=case.axis)
    kwargs: dict[str, Any] = {"axis": case.axis}
    if function in {"nanvar", "nanstd"}:
        kwargs["ddof"] = case.ddof
    return function_obj(prepared.values, **kwargs)


def _groupby_call(module: Any, function: str, case: GroupByTest, prepared: _PreparedCase):
    function_obj = getattr(module, function)
    kwargs: dict[str, Any] = {"axis": case.axis, "num_labels": case.num_groups}
    if function in {"group_nanvar", "group_nanstd"}:
        kwargs["ddof"] = case.ddof
    return function_obj(prepared.values, prepared.labels, **kwargs)


def _matrix_call(module: Any, function: str, case: MatrixTest, prepared: _PreparedCase):
    return getattr(module, function)(prepared.values, axis=case.axis)


def _numbagg_matrix_call(
    module: Any,
    function: str,
    case: MatrixTest,
    prepared: _PreparedCase,
):
    """Call Numbagg's fixed-layout matrix API for the same logical axes."""

    values = np.moveaxis(prepared.values, case.axis, (-2, -1))
    return getattr(module, function)(values)


def _rolling_call(module: Any, function: str, case: RollingTest, prepared: _PreparedCase):
    kwargs = {"window": case.window, "min_count": case.min_count, "axis": case.axis}
    function_obj = getattr(module, function)
    if function in {"move_corr", "move_cov"}:
        return function_obj(prepared.values, prepared.second, **kwargs)
    return function_obj(prepared.values, **kwargs)


def _exponential_call(
    module: Any,
    function: str,
    case: ExponentialTest,
    prepared: _PreparedCase,
):
    kwargs = {"alpha": case.alpha, "min_weight": case.min_weight, "axis": case.axis}
    function_obj = getattr(module, function)
    if function in {"move_exp_nancorr", "move_exp_nancov"}:
        return function_obj(prepared.values, prepared.second, **kwargs)
    return function_obj(prepared.values, **kwargs)


def _fill_call(module: Any, function: str, case: FillTest, prepared: _PreparedCase):
    return getattr(module, function)(prepared.values, limit=case.limit, axis=case.axis)


def _compare_outputs(left: Any, right: Any) -> bool:
    left_array = np.asarray(left)
    right_array = np.asarray(right)
    if left_array.shape != right_array.shape:
        return False
    try:
        return bool(np.allclose(left_array, right_array, equal_nan=True, rtol=2e-5, atol=2e-6))
    except TypeError:
        return bool(np.array_equal(left_array, right_array))


def _measure(call: Callable[[], Any], warmups: int, repeats: int, label: str) -> _Timing:
    for warmup_index in range(warmups):
        _run_logged_call(f"{label} warmup {warmup_index + 1}/{warmups}", call)
    gc.collect()
    times: list[float] = []
    cpu_wall_ratios: list[float] = []
    memories: list[float] = []
    tracemalloc.start()
    try:
        for repeat_index in range(repeats):
            gc.collect()
            current_before, _ = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            started = time.perf_counter_ns()
            cpu_started = time.process_time_ns()
            result = call()
            elapsed = float(time.perf_counter_ns() - started)
            cpu_elapsed = float(time.process_time_ns() - cpu_started)
            _, peak = tracemalloc.get_traced_memory()
            times.append(elapsed)
            cpu_wall_ratios.append(cpu_elapsed / elapsed if elapsed else 0.0)
            memories.append(float(max(0, peak - current_before)))
            del result
            _log(
                f"DONE {label} repeat {repeat_index + 1}/{repeats}"
                f" wall={_format_duration(elapsed)}"
                f" cpu/wall={cpu_wall_ratios[-1]:.2f}x"
                f" python_peak={_format_bytes(memories[-1])}"
                f" threads_after={_process_thread_count()}"
            )
    finally:
        tracemalloc.stop()
    ordered = sorted(times)
    p95_index = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * 0.95) - 1))
    return _Timing(
        median_ns=float(statistics.median(times)),
        minimum_ns=float(min(times)),
        p95_ns=float(ordered[p95_index]),
        median_memory_bytes=float(statistics.median(memories)),
        median_cpu_wall_ratio=float(statistics.median(cpu_wall_ratios)),
    )


def _record(
    section: str,
    function: str,
    case_name: str,
    case_metadata: Mapping[str, Any],
    implementation: str,
    status: str,
    timing: _Timing | None = None,
    error: str | None = None,
    verification: str | None = None,
) -> dict[str, Any]:
    return {
        "section": section,
        "function": function,
        "case": case_name,
        "case_metadata": dict(case_metadata),
        "implementation": implementation,
        "status": status,
        "error": error,
        "verification": verification,
        "time_ns": None if timing is None else timing.median_ns,
        "minimum_ns": None if timing is None else timing.minimum_ns,
        "p95_ns": None if timing is None else timing.p95_ns,
        "memory_bytes": None if timing is None else timing.median_memory_bytes,
        "cpu_wall_ratio": None if timing is None else timing.median_cpu_wall_ratio,
        "time_ratio": None,
        "memory_ratio": None,
    }


def _run_adapter(
    section: str,
    function: str,
    case_name: str,
    case_metadata: Mapping[str, Any],
    implementation: str,
    call: Callable[[], Any] | None,
    baseline_output: Any | None,
    suite: BenchmarkSuite,
) -> dict[str, Any]:
    label = f"{section}/{case_name}/{function}/{implementation}"
    if call is None:
        _log(f"SKIP {label}: adapter unavailable")
        return _record(
            section,
            function,
            case_name,
            case_metadata,
            implementation,
            "na",
            error="adapter unavailable",
        )
    try:
        _log(
            f"BEGIN {label} warmups={suite.warmups} repeats={suite.repeats}"
            f" verify={suite.verify_results and baseline_output is not None and implementation != 'mojagg'}"
        )
        verification = None
        if suite.verify_results and baseline_output is not None and implementation != "mojagg":
            candidate = _run_logged_call(f"{label} verification", call)
            verification = "pass" if _compare_outputs(baseline_output, candidate) else "mismatch"
            if verification == "mismatch":
                _log(f"DIVERGE {label}: results did not match mojagg, timing still measured")
        timing = _measure(call, suite.warmups, suite.repeats, label)
        status = "diverge" if verification == "mismatch" else "ok"
        record = _record(
            section,
            function,
            case_name,
            case_metadata,
            implementation,
            status,
            timing=timing,
            error=None if status == "ok" else "result mismatch against mojagg",
            verification=verification,
        )
        _log(
            f"END {label} status={status} median={_format_duration(timing.median_ns)}"
            f" p95={_format_duration(timing.p95_ns)}"
            f" cpu/wall={timing.median_cpu_wall_ratio:.2f}x"
        )
        return record
    except Exception as exc:  # keep one unsupported adapter from hiding the rest
        _log(f"ERROR {label}: {type(exc).__name__}: {exc}")
        return _record(
            section,
            function,
            case_name,
            case_metadata,
            implementation,
            "error",
            error=f"{type(exc).__name__}: {exc}",
        )


def _add_ratios(records: list[dict[str, Any]]) -> None:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for record in records:
        key = (record["section"], record["function"], record["case"])
        grouped.setdefault(key, []).append(record)
    comparable_statuses = ("ok", "diverge")
    for rows in grouped.values():
        baseline = next((row for row in rows if row["implementation"] == "mojagg"), None)
        if baseline is None or baseline["status"] not in comparable_statuses:
            continue
        baseline_time = baseline["time_ns"]
        baseline_memory = baseline["memory_bytes"]
        for row in rows:
            if row["status"] not in comparable_statuses:
                continue
            if baseline_time and row["time_ns"] is not None:
                row["time_ratio"] = row["time_ns"] / baseline_time
            if baseline_memory and row["memory_bytes"] is not None:
                row["memory_ratio"] = row["memory_bytes"] / baseline_memory


def _run_family(
    section: str,
    functions: Sequence[str],
    cases: Iterable[Any],
    prepare: Callable[[Any], _PreparedCase],
    call_for: Callable[[Any, str, Any, _PreparedCase], Any],
    mojagg: Any,
    numbagg: Any | None,
    suite: BenchmarkSuite,
    mojagg_config: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    case_items = list(cases)
    family_started = time.perf_counter_ns()
    _log(
        f"FAMILY {section} start cases={len(case_items)} functions={len(functions)}"
        " implementation_selection=per-case"
    )
    for case_index, case in enumerate(case_items, start=1):
        selected_implementations = _case_implementations(case)
        _log(
            f"CASE {section} {case_index}/{len(case_items)} {case.name}"
            f" prepare shape={getattr(case, 'shape', '?')}"
        )
        prepared = prepare(case)
        _log(
            f"READY {section} {case_index}/{len(case_items)} {case.name}"
            f" data={_format_bytes(_prepared_bytes(prepared))}"
            f" dtype={prepared.metadata.get('dtype', '?')}"
            f" implementations={','.join(selected_implementations)}"
            f"{_dispatch_hint(case, mojagg_config)}"
        )
        case_metadata = dict(prepared.metadata)
        case_metadata["implementations"] = list(selected_implementations)
        for function in functions:
            baseline_output: Any | None = None
            try:
                baseline_output = _run_logged_call(
                    f"{section}/{case.name}/{function}/mojagg baseline",
                    lambda function=function, case=case, prepared=prepared: call_for(
                        mojagg, function, case, prepared
                    ),
                )
                records.append(
                    _run_adapter(
                        section,
                        function,
                        case.name,
                        case_metadata,
                        "mojagg",
                        lambda function=function, case=case, prepared=prepared: call_for(
                            mojagg, function, case, prepared
                        ),
                        None,
                        suite,
                    )
                )
            except AttributeError:
                _log(f"SKIP {section}/{case.name}/{function}/mojagg: function unavailable")
                records.append(
                    _record(
                        section,
                        function,
                        case.name,
                        case_metadata,
                        "mojagg",
                        "na",
                        error="function unavailable",
                    )
                )
            except Exception as exc:
                _log(f"ERROR {section}/{case.name}/{function}/mojagg: {type(exc).__name__}: {exc}")
                records.append(
                    _record(
                        section,
                        function,
                        case.name,
                        case_metadata,
                        "mojagg",
                        "error",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
                baseline_output = None

            for implementation, module in (("numbagg", numbagg),):
                if implementation not in selected_implementations:
                    _log(
                        f"SKIP {section}/{case.name}/{function}/{implementation}: disabled for case"
                    )
                    records.append(
                        _record(
                            section,
                            function,
                            case.name,
                            case_metadata,
                            implementation,
                            "na",
                            error="disabled for case",
                        )
                    )
                    continue
                if module is None:
                    reason = "package unavailable" if suite.include_numbagg else "disabled by suite"
                    _log(f"SKIP {section}/{case.name}/{function}/{implementation}: {reason}")
                    records.append(
                        _record(
                            section,
                            function,
                            case.name,
                            case_metadata,
                            implementation,
                            "na",
                            error=reason,
                        )
                    )
                    continue
                try:
                    numbagg_call = _numbagg_matrix_call if section == "matrix" else call_for

                    def call(
                        function=function,
                        case=case,
                        prepared=prepared,
                        numbagg_call=numbagg_call,
                    ):
                        return numbagg_call(numbagg, function, case, prepared)

                    _run_logged_call(
                        f"{section}/{case.name}/{function}/{implementation} probe", call
                    )
                except (AttributeError, NotImplementedError):
                    _log(
                        f"SKIP {section}/{case.name}/{function}/{implementation}"
                        ": adapter unavailable"
                    )
                    call = None
                except TypeError as exc:
                    if "cannot specify both 'axis' and 'axes'" in str(exc):
                        _log(
                            f"SKIP {section}/{case.name}/{function}/{implementation}"
                            ": incompatible axis arguments"
                        )
                        call = None
                    else:
                        _log(
                            f"ERROR {section}/{case.name}/{function}/{implementation}:"
                            f" {type(exc).__name__}: {exc}"
                        )
                        records.append(
                            _record(
                                section,
                                function,
                                case.name,
                                case_metadata,
                                implementation,
                                "error",
                                error=f"{type(exc).__name__}: {exc}",
                            )
                        )
                        continue
                except Exception as exc:
                    _log(
                        f"ERROR {section}/{case.name}/{function}/{implementation}:"
                        f" {type(exc).__name__}: {exc}"
                    )
                    records.append(
                        _record(
                            section,
                            function,
                            case.name,
                            case_metadata,
                            implementation,
                            "error",
                            error=f"{type(exc).__name__}: {exc}",
                        )
                    )
                    continue
                records.append(
                    _run_adapter(
                        section,
                        function,
                        case.name,
                        case_metadata,
                        implementation,
                        call,
                        baseline_output,
                        suite,
                    )
                )
        _log(f"CASE {section} {case_index}/{len(case_items)} {case.name} complete")
    _log(
        f"FAMILY {section} complete records={len(records)}"
        f" elapsed={_format_duration(time.perf_counter_ns() - family_started)}"
    )
    return records


def _suite_records(
    suite: BenchmarkSuite,
    mojagg_config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    numbagg = _optional_import("numbagg") if suite.include_numbagg else None
    records: list[dict[str, Any]] = []
    records.extend(
        _run_family(
            "reduction",
            suite.reduction_functions,
            suite.reduction_tests,
            _prepare_reduction,
            _reduction_call,
            mojagg,
            numbagg,
            suite,
            mojagg_config,
        )
    )
    records.extend(
        _run_family(
            "groupby",
            suite.groupby_functions,
            suite.groupby_tests,
            _prepare_groupby,
            _groupby_call,
            mojagg,
            numbagg,
            suite,
            mojagg_config,
        )
    )
    records.extend(
        _run_family(
            "matrix",
            suite.matrix_functions,
            suite.matrix_tests,
            _prepare_matrix,
            _matrix_call,
            mojagg,
            numbagg,
            suite,
            mojagg_config,
        )
    )
    records.extend(
        _run_family(
            "rolling",
            suite.rolling_functions,
            suite.rolling_tests,
            _prepare_rolling,
            _rolling_call,
            mojagg,
            numbagg,
            suite,
            mojagg_config,
        )
    )
    records.extend(
        _run_family(
            "exponential",
            suite.exponential_functions,
            suite.exponential_tests,
            _prepare_exponential,
            _exponential_call,
            mojagg,
            numbagg,
            suite,
            mojagg_config,
        )
    )
    records.extend(
        _run_family(
            "non-reduction",
            suite.fill_functions,
            suite.fill_tests,
            _prepare_fill,
            _fill_call,
            mojagg,
            numbagg,
            suite,
            mojagg_config,
        )
    )
    _add_ratios(records)
    return records


def _read_text_file(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except (OSError, UnicodeError):
        return None


def _cpu_model() -> str:
    cpuinfo = _read_text_file("/proc/cpuinfo")
    if cpuinfo:
        for line in cpuinfo.splitlines():
            key, separator, value = line.partition(":")
            if separator and key.strip().lower() in {"model name", "hardware"} and value.strip():
                return value.strip()
    return platform.processor() or platform.machine() or "unknown"


def _physical_cpu_count() -> int | None:
    cpuinfo = _read_text_file("/proc/cpuinfo")
    if not cpuinfo:
        return None
    pairs: set[tuple[str, str]] = set()
    for block in cpuinfo.split("\n\n"):
        fields: dict[str, str] = {}
        for line in block.splitlines():
            key, separator, value = line.partition(":")
            if separator:
                fields[key.strip().lower()] = value.strip()
        physical_id = fields.get("physical id")
        core_id = fields.get("core id")
        if physical_id is not None and core_id is not None:
            pairs.add((physical_id, core_id))
    return len(pairs) or None


def _memory_total_bytes() -> int | None:
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        pages = int(os.sysconf("SC_PHYS_PAGES"))
        if page_size > 0 and pages > 0:
            return page_size * pages
    except (AttributeError, OSError, TypeError, ValueError):
        pass
    meminfo = _read_text_file("/proc/meminfo")
    if meminfo:
        for line in meminfo.splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        return int(float(parts[1]) * 1024)
                    except ValueError:
                        pass
    return None


def _process_affinity() -> int | None:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None


def _device_profile(device_name: str | None = None) -> dict[str, Any]:
    logical_cores = os.cpu_count()
    affinity_cores = _process_affinity()
    physical_cores = _physical_cpu_count()
    memory_total = _memory_total_bytes()
    override = (device_name or os.environ.get("MOJAGG_BENCHMARK_DEVICE_NAME", "")).strip()
    identity = override or "benchmark host"
    thread_environment = {
        name: os.environ[name]
        for name in (
            "MOJAGG_THREADS",
            "NUMBA_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        )
        if name in os.environ
    }
    return {
        "identity": identity,
        "provider": "unspecified",
        "cpu": {
            "model": _cpu_model(),
            "architecture": platform.machine() or "unknown",
            "logical_cores": logical_cores,
            "physical_cores": physical_cores,
            "affinity_cores": affinity_cores,
        },
        "memory": {"total_bytes": memory_total},
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
        },
        "runtime": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pid": os.getpid(),
            "thread_environment": thread_environment,
        },
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    return value


def _suite_metadata(suite: BenchmarkSuite) -> dict[str, Any]:
    return _json_safe(
        {
            "name": suite.name,
            "device_name": suite.device_name
            or os.environ.get("MOJAGG_BENCHMARK_DEVICE_NAME")
            or None,
            "warmups": suite.warmups,
            "repeats": suite.repeats,
            "verify_results": suite.verify_results,
            "include_numbagg": suite.include_numbagg,
            "functions": {
                "reduction": suite.reduction_functions,
                "groupby": suite.groupby_functions,
                "matrix": suite.matrix_functions,
                "rolling": suite.rolling_functions,
                "exponential": suite.exponential_functions,
                "non-reduction": suite.fill_functions,
            },
            "case_counts": {
                "reduction": len(suite.reduction_tests),
                "groupby": len(suite.groupby_tests),
                "matrix": len(suite.matrix_tests),
                "rolling": len(suite.rolling_tests),
                "exponential": len(suite.exponential_tests),
                "non-reduction": len(suite.fill_tests),
            },
        }
    )


def _resolve_mojagg_config() -> dict[str, Any]:
    try:
        from mojagg.config import get_config

        cfg = get_config()
        mojagg_config = {
            "threads": cfg.threads,
            "parallel_threshold": cfg.parallel_threshold,
            "parallel_min_groups": cfg.parallel_min_groups,
            "backend": cfg.backend,
            "gpu_min_bytes": cfg.gpu_min_bytes,
            "simd_width": cfg.simd_width,
        }
    except Exception:
        mojagg_config = {
            "threads": 0,
            "parallel_threshold": 200_000,
            "parallel_min_groups": 16,
            "backend": "auto",
            "gpu_min_bytes": 1 << 26,
            "simd_width": 0,
        }
    return mojagg_config


def _log_run_start(suite: BenchmarkSuite, mojagg_config: Mapping[str, Any]) -> None:
    case_count = sum(
        len(cases)
        for cases in (
            suite.reduction_tests,
            suite.groupby_tests,
            suite.matrix_tests,
            suite.rolling_tests,
            suite.exponential_tests,
            suite.fill_tests,
        )
    )
    function_count = sum(
        len(functions)
        for functions in (
            suite.reduction_functions,
            suite.groupby_functions,
            suite.matrix_functions,
            suite.rolling_functions,
            suite.exponential_functions,
            suite.fill_functions,
        )
    )
    thread_environment = {
        name: os.environ[name]
        for name in (
            "MOJAGG_THREADS",
            "NUMBA_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        )
        if name in os.environ
    }
    configured_threads = int(mojagg_config["threads"])
    effective_threads = (
        f"auto physical={_physical_cpu_count() or '?'}"
        if configured_threads == 0
        else str(configured_threads)
    )
    _log(
        f"RUN start suite={suite.name} cases={case_count} functions={function_count}"
        f" warmups={suite.warmups} repeats={suite.repeats}"
        f" verify={suite.verify_results}"
    )
    _log(
        f"HOST pid={os.getpid()} logical={os.cpu_count() or '?'}"
        f" physical={_physical_cpu_count() or '?'} affinity={_process_affinity() or '?'}"
        f" process_threads={_process_thread_count()}"
    )
    _log(
        f"MOJAGG backend={mojagg_config['backend']} configured_threads={configured_threads}"
        f" effective_threads={effective_threads}"
        f" parallel_threshold={mojagg_config['parallel_threshold']:,}"
        f" parallel_min_groups={mojagg_config['parallel_min_groups']}"
        f" simd_width={mojagg_config['simd_width']}"
    )
    _log(
        "CPU/wall is process CPU time divided by elapsed time; values near 1x"
        " indicate serial execution, while higher values indicate CPU parallelism."
    )
    if thread_environment:
        _log(f"THREAD_ENV {thread_environment}")


def build_report(suite: BenchmarkSuite) -> dict[str, Any]:
    """Run ``suite`` and return the JSON-serializable report model."""

    if suite.warmups < 0 or suite.repeats <= 0:
        raise ValueError("warmups must be non-negative and repeats must be positive")
    mojagg_config = _resolve_mojagg_config()
    _log_run_start(suite, mojagg_config)
    records = _suite_records(suite, mojagg_config)
    _log(f"RUN records complete count={len(records)}")
    return {
        "schema_version": 2,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "host": {
            "platform": "-".join(
                value
                for value in (platform.system(), platform.release(), platform.machine())
                if value
            ),
            "processor": platform.processor() or "unknown",
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "cpu_count": os.cpu_count(),
        },
        "device": _device_profile(suite.device_name),
        "suite": _suite_metadata(suite),
        "mojagg_config": mojagg_config,
        "measurement": {
            "time": "median wall-clock time across measured calls",
            "memory": "median peak Python-tracked allocation during a call (tracemalloc)",
            "cpu_wall_ratio": "median process CPU time divided by wall-clock time",
            "ratio": "numbagg divided by mojagg; ratios above 1 favor mojagg",
        },
        "records": records,
    }


def _render_html(report: Mapping[str, Any]) -> str:
    assets = Path(__file__).with_name("report")
    embedded = json.dumps(report, ensure_ascii=False, separators=(",", ":"))
    parts = {
        "CSS": (assets / "report.css").read_text(encoding="utf-8"),
        "JS": (assets / "report.js").read_text(encoding="utf-8"),
        "DATA": embedded.replace("<", r"\u003c"),
    }
    template = (assets / "index.html").read_text(encoding="utf-8")
    return re.sub(r"__REPORT_(CSS|JS|DATA)__", lambda match: parts[match[1]], template)


def _write_html(report: Mapping[str, Any], output: Path) -> None:
    markup = _render_html(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(markup, encoding="utf-8")


def run_benchmark(
    suite: BenchmarkSuite | None = None,
    output: str | Path = "docs/benchmarks/latest/index.html",
    *,
    json_output: str | Path | None = None,
) -> dict[str, Any]:
    """Run a suite, write HTML plus JSON, and return the report."""

    suite = Public() if suite is None else suite
    report = build_report(suite)
    output_path = Path(output)
    _write_html(report, output_path)
    json_path = output_path.with_name("results.json") if json_output is None else Path(json_output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def _parse_only(values: Sequence[str], suite: BenchmarkSuite) -> None:
    for value in values:
        if ":" not in value:
            raise ValueError("--only values must use SECTION:FUNCTION[,FUNCTION] syntax")
        section, names = value.split(":", 1)
        names_list = [name.strip() for name in names.split(",") if name.strip()]
        if section == "reduction":
            suite.reduction_functions = names_list
        elif section == "groupby":
            suite.groupby_functions = names_list
        elif section == "matrix":
            suite.matrix_functions = names_list
        elif section == "rolling":
            suite.rolling_functions = names_list
        elif section == "exponential":
            suite.exponential_functions = names_list
        elif section in {"fill", "non-reduction"}:
            suite.fill_functions = names_list
        else:
            raise ValueError(f"unknown section {section!r}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("quick", "public", "stress"), help="default: public")
    parser.add_argument(
        "--from-json", type=Path, help="render an existing results file without timing anything"
    )
    parser.add_argument("--output", type=Path, default=Path("docs/benchmarks/latest/index.html"))
    parser.add_argument("--json-output", type=Path)
    parser.add_argument(
        "--device-name",
        help="human-readable device label; defaults to a generic benchmark host label",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="SECTION:FUNCTIONS",
        help="select functions, e.g. --only reduction:nansum,nanmean",
    )
    parser.add_argument("--warmups", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument(
        "--no-verify", action="store_true", help="skip result comparison before timing"
    )
    parser.add_argument("--no-numbagg", action="store_true")
    args = parser.parse_args(argv)
    if args.from_json is not None:
        if (
            args.profile
            or args.json_output
            or args.only
            or args.device_name is not None
            or args.warmups is not None
            or args.repeats is not None
            or args.no_verify
            or args.no_numbagg
        ):
            parser.error("--from-json can be used with --output, but not with measurement options")
        if args.output.resolve() == args.from_json.resolve() or (
            args.output.is_file()
            and args.from_json.is_file()
            and args.output.samefile(args.from_json)
        ):
            parser.error("--output must not overwrite the input results file")
        try:
            report = json.loads(args.from_json.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            parser.error(f"could not read {args.from_json}: {error}")
        if (
            not isinstance(report, dict)
            or report.get("schema_version") != 2
            or not isinstance(report.get("records"), list)
        ):
            parser.error("--from-json requires a schema version 2 benchmark result")
        _write_html(report, args.output)
        print(f"Wrote {args.output} from {args.from_json}")
        return 0

    suite_cls = {"quick": Quick, "public": Public, "stress": Stress}[args.profile or "public"]
    suite = suite_cls()
    suite.device_name = args.device_name
    _parse_only(args.only, suite)
    if args.warmups is not None:
        suite.warmups = args.warmups
    if args.repeats is not None:
        suite.repeats = args.repeats
    suite.verify_results = not args.no_verify
    suite.include_numbagg = not args.no_numbagg
    report = run_benchmark(suite, args.output, json_output=args.json_output)
    successful = sum(row["status"] == "ok" for row in report["records"])
    print(f"Wrote {args.output} ({successful} successful measurements)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
