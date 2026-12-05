# AGENTS.md — mojagg

Guidance for AI agents (and humans) working in this repo. Follow `.agents/skills/mojagg-workflow/SKILL.md` for the WSL-first workflow, and read `.claude/skills/mojagg/SKILL.md` for the kernel, binding, parity, and performance conventions.

## Canonical local workflow

All local commands go through `scripts/mojagg.ps1`. It always dispatches into Ubuntu WSL, uses the locked Pixi environment, and prevents the host Windows Python or Mojo installation from being selected accidentally.

Run `powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/mojagg.ps1 doctor` before changing code. Use `install` once on a new WSL distro. Use `search` and `files` for source discovery; they are intentionally limited to `python/`, `src/`, and `tests/`.

## What this is

mojagg replicates [numbagg](https://github.com/numbagg/numbagg) 1:1 (API + semantics) in Mojo — NaN-aware reductions, grouped aggregations, rolling/exp-moving windows — faster via explicit SIMD, cache-aware parallelism, and (planned) GPU backends. Python-first package backed by a compiled Mojo extension.

## Commands (all through the WSL wrapper)

| Task | Command |
|---|---|
| Build extension | `powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/mojagg.ps1 build` |
| Refresh locked dependencies | `powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/mojagg.ps1 update` |
| Mojo unit tests | `powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/mojagg.ps1 test-mojo` |
| Python parity tests | `powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/mojagg.ps1 test-python` |
| Lint everything | `powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/mojagg.ps1 lint` |
| Format | `powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/mojagg.ps1 format` |
| Lightweight CodSpeed suite | `powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/mojagg.ps1 bench-codspeed` |
| Manual public HTML report | `powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/mojagg.ps1 bench-public --profile quick` |

Use `--env py310`, `--env py311`, `--env py312`, `--env py313`, `--env py314`, or `--env py315` when a specific locked Python environment is required.

Python 3.15 uses Mojo 1.1 / MAX 26.6 until the stable Modular packages support it. The other environments use the shared `toolchain` feature.

## Repo layout

```
src/mojagg/            Mojo package
  core/                DispatchPolicy, SIMD and numerical helpers
  drivers/             guvectorize planner, runtime metadata, core views/batches, and worker execution
  nanfuncs/  groupby/  moving/   numerical kernels
  python/              *_native registries, dispatch.mojo, and shared runner.mojo
python/mojagg/         public signatures, configuration, dtype/axis validation, and result presentation
tests/mojo/  tests/python/    unit tests / parity tests vs numbagg
benchmarks/  public_benchmark.py, codspeed/ lightweight regression tests
scripts/               lint_mojo.py, release helpers
.github/workflows/     ci.yml, codspeed.yml, release.yml, dependabot, mojo-watch
```

## Performance rules (enforced in review)

- Kernels: no allocation in hot loops, SIMD with guarded tails and NaN masks, and worker-local workspace. See [the driver reference](docs/guvectorize.md).
- Dispatch thresholds come from benchmark data, never guesses; changes to `DispatchPolicy` require a benchmark diff in the PR.
- Never silently copy/cast user input. Unsupported dtype → raise with the supported list.

## Testing contract

- Parity = `np.testing.assert_allclose` against numbagg (equal-NaN) across: empty, all-NaN, min_count/ddof boundaries, negative labels, axis None/int/tuple, f32+f64.
- `tests/python/` is the executable spec of "100% numbagg compatibility".
- Reuse pinned tests/fixtures cloned from numbagg's GitHub repository, with
  source revision and license preserved. Compare results, shapes, dtypes and
  exception types directly against numbagg, not only NumPy. Benchmark the same
  inputs against numbagg too; clearly label operations without a numbagg equivalent.
- GPU-marked tests: `pytest -m gpu`, skipped without hardware.

## Conventions

- Public function names match numbagg exactly (`group_nansum`, `move_exp_nanvar`...). One op = one Mojo file.
- Internal APIs may change incompatibly. Prefer one current driver contract
  over compatibility overloads; public numerical semantics must still match numbagg.
- ruff for Python; `mojo format` for Mojo; `scripts/lint_mojo.py` enforces kernel conventions (naming, no prints, no allocs in hot loops).
- Conventional commits (`feat:`, `fix:`, `perf:`, ...) — the changelog is generated from them.
