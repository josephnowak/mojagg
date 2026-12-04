"""Representative native hot paths for CodSpeed regression tracking.

These inputs are deliberately moderate and fixed. The publication benchmark
owns the broad size/dtype/NaN/cardinality matrix and is never imported here.
"""

from __future__ import annotations

import mojagg


def test_nansum(benchmark, hot_path_inputs):
    values = hot_path_inputs["values"]
    benchmark(mojagg.nansum, values, axis=1)


def test_nansum_strided(benchmark, hot_path_inputs):
    values = hot_path_inputs["values"]
    benchmark(mojagg.nansum, values, axis=0)


def test_anynan_strided(benchmark, hot_path_inputs):
    values = hot_path_inputs["values"]
    benchmark(mojagg.anynan, values, axis=0)


def test_nancount_strided(benchmark, hot_path_inputs):
    values = hot_path_inputs["values"]
    benchmark(mojagg.nancount, values, axis=0)


def test_group_nansum(benchmark, hot_path_inputs):
    values = hot_path_inputs["values"]
    labels = hot_path_inputs["labels"]
    benchmark(mojagg.group_nansum, values, labels, axis=1, num_labels=256)


def test_group_nanfirst(benchmark, hot_path_inputs):
    values = hot_path_inputs["values"]
    labels = hot_path_inputs["labels"]
    benchmark(mojagg.group_nanfirst, values, labels, axis=1, num_labels=256)


def test_group_nancount_strided(benchmark, hot_path_inputs):
    values = hot_path_inputs["values"].reshape(8192, 16)
    labels = hot_path_inputs["labels"]
    benchmark(mojagg.group_nancount, values, labels, axis=0, num_labels=256)


def test_nanquantile(benchmark, hot_path_inputs):
    values = hot_path_inputs["values"]
    benchmark(mojagg.nanquantile, values, [0.25, 0.5, 0.75], axis=1)


def test_nancorrmatrix(benchmark, hot_path_inputs):
    values = hot_path_inputs["matrix"]
    benchmark(mojagg.nancorrmatrix, values, axis=(0, 1))


def test_move_mean(benchmark, hot_path_inputs):
    values = hot_path_inputs["moving"]
    benchmark(mojagg.move_mean, values, window=64, min_count=32, axis=1)


def test_move_var(benchmark, hot_path_inputs):
    values = hot_path_inputs["moving"]
    benchmark(mojagg.move_var, values, window=64, min_count=32, axis=1)


def test_move_corr_short_rows(benchmark, hot_path_inputs):
    values = hot_path_inputs["moving"].reshape(16, 4096)
    second = values.copy()
    second[:, 17::61] = float("nan")
    benchmark(mojagg.move_corr, values, second, window=32, min_count=16)


def test_move_cov_strided(benchmark, hot_path_inputs):
    values = hot_path_inputs["moving"].reshape(8192, 8)
    benchmark(mojagg.move_cov, values, values[::-1], window=64, min_count=32, axis=0)


def test_move_exp_nancount_strided(benchmark, hot_path_inputs):
    values = hot_path_inputs["moving"].reshape(8192, 8)
    benchmark(mojagg.move_exp_nancount, values, alpha=0.15, axis=0)


def test_move_exp_nanmean(benchmark, hot_path_inputs):
    values = hot_path_inputs["moving"]
    benchmark(mojagg.move_exp_nanmean, values, alpha=0.15, axis=1)


def test_ffill(benchmark, hot_path_inputs):
    values = hot_path_inputs["moving"]
    benchmark(mojagg.ffill, values, limit=64, axis=1)


def test_ffill_strided(benchmark, hot_path_inputs):
    values = hot_path_inputs["moving"].reshape(8192, 8)
    benchmark(mojagg.ffill, values, limit=64, axis=0)
