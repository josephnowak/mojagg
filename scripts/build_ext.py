"""Build the mojagg Mojo native extension(s).

Compiles each src/mojagg/python/<name>.mojo binding into a shared library and
places it where `mojagg._native` can import it (next to the Python package).

Usage:
    pixi run build-ext            # rebuild out-of-date bindings
    pixi run build-ext --force    # invoke the compiler for every binding
    pixi run build-wheel          # build + package a wheel
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from hashlib import sha256
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
BINDINGS_DIR = SRC / "mojagg" / "python"
OUT_DIR = ROOT / "python" / "mojagg"  # where _native.py looks first
STAMP_DIR = ROOT / "build" / "mojagg-native"

EXT_SUFFIX = sysconfig.get_config_var("EXT_SUFFIX") or ".so"

# Binding modules to compile (one per family).
BINDINGS = ["nanfuncs_native", "groupby_native", "moving_native"]
FAMILIES = {name.removesuffix("_native"): name for name in BINDINGS}
FAMILY_REFERENCES = {key.encode(): name for key, name in FAMILIES.items()}
FAMILY_REFERENCES.update({name.encode(): name for name in BINDINGS})
FAMILY_TOKEN = re.compile(rb"\b(?:" + b"|".join(FAMILY_REFERENCES) + rb")\b")
MOJO_SOURCE_SUFFIXES = {".mojo", ".\U0001f525"}
MOJO_INPUT_SUFFIXES = MOJO_SOURCE_SUFFIXES | {".mojopkg", ".mojoc"}
LINKER_ENV = {
    "LIBRARY_PATH",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "SDKROOT",
    "MACOSX_DEPLOYMENT_TARGET",
}


def _fingerprint(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _source_fingerprints() -> dict[str, str] | None:
    shared: dict[str, str] = {}
    per_binding: dict[str, dict[str, str]] = {name: {} for name in BINDINGS}
    include_all = False
    for path in SRC.rglob("*"):
        if path.is_symlink() and path.is_dir():
            return None  # rglob does not scan sources in symlinked directories.
        suffix = path.suffix
        if suffix not in MOJO_INPUT_SUFFIXES or not path.is_file():
            continue
        relative = path.relative_to(SRC)
        name = None
        if len(relative.parts) >= 3 and relative.parts[0] == "mojagg":
            name = FAMILIES.get(relative.parts[1])
            if path.parent == BINDINGS_DIR and path.stem in BINDINGS:
                name = path.stem
        data = path.read_bytes()
        sources = shared if name is None else per_binding[name]
        sources[relative.as_posix()] = sha256(data).hexdigest()
        # Mojo does not emit a depfile. Keep the family boundary only when no
        # file mentions another family's module name and no imports are opaque.
        if suffix not in MOJO_SOURCE_SUFFIXES or any(
            FAMILY_REFERENCES[token] != name for token in FAMILY_TOKEN.findall(data)
        ):
            include_all = True

    if include_all:
        for sources in per_binding.values():
            shared.update(sources)
        return dict.fromkeys(BINDINGS, _fingerprint(shared))
    return {name: _fingerprint(shared | sources) for name, sources in per_binding.items()}


def _toolchain_fingerprint(mojo_exe: str) -> str:
    compiler = Path(mojo_exe).resolve()
    stat = compiler.stat()
    version = subprocess.check_output([mojo_exe, "--version"], cwd=ROOT, text=True).strip()
    lock = ROOT / "pixi.lock"
    return _fingerprint(
        {
            "compiler": [str(compiler), stat.st_size, stat.st_mtime_ns, version],
            "python": [sys.executable, sys.version, EXT_SUFFIX],
            "platform": [platform.system(), platform.machine()],
            "recipe": sha256(Path(__file__).read_bytes()).hexdigest(),
            "lock": sha256(lock.read_bytes()).hexdigest() if lock.is_file() else None,
            "env": {
                name: value
                for name, value in os.environ.items()
                if name != "MODULAR_CACHE_DIR"
                and (name.startswith(("MOJO_", "MODULAR_")) or name in LINKER_ENV)
            },
        }
    )


def get_target_mcpu() -> str | None:
    """Determine the compilation target CPU microarchitecture.

    Aligns with NumPy's CPU optimization strategy across supported devices:
    - macOS Apple Silicon (arm64/aarch64): defaults to 'apple-m1' (enables ARMv8.5-A,
      full FP16 vector arithmetic, dot product, and advanced NEON SIMD supported by 100% of
      Apple Silicon Macs M1-M5, replacing LLVM's restricted 'generic' baseline).
    - x86_64: defaults to 'x86-64-v3' (AVX2, FMA3, BMI1, BMI2 - Haswell/Zen and newer, 2013+),
      dropping legacy pre-AVX2 hardware while maximizing modern SIMD performance.
    - Linux aarch64: defaults to standard ARMv8-A baseline ('generic') or cloud server targets.
    Can be overridden via MOJAGG_TARGET_CPU env var or --mcpu command line option.
    """
    env_target = os.environ.get("MOJAGG_TARGET_CPU")
    if env_target:
        return env_target

    machine = platform.machine().lower()
    system = platform.system().lower()

    if system == "darwin" and machine in ("arm64", "aarch64"):
        return "apple-m1"

    if machine in ("x86_64", "amd64"):
        return "x86-64-v3"

    if machine in ("aarch64", "arm64"):
        return "generic"

    return None


def parse_mcpu_arg() -> str | None:
    for i, arg in enumerate(sys.argv):
        if arg == "--mcpu" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if arg.startswith("--mcpu="):
            return arg.split("=", 1)[1]
    return None


def mojo() -> str:
    exe = shutil.which("mojo")
    if exe:
        return exe
    # Fall back to the pixi/venv layout used in WSL.
    for cand in (ROOT / ".venv" / "bin" / "mojo", ROOT / ".pixi"):
        if cand.is_file():
            return str(cand)
    raise SystemExit("mojo toolchain not found on PATH; run inside pixi env")


def _compiler_args(mojo_exe: str, mcpu: str | None, binding: str) -> list[str]:
    cmd = [
        mojo_exe,
        "build",
        "--emit",
        "shared-lib",
        "-I",
        str(SRC),
        "-O3",
    ]
    if binding == "moving_native":
        # Rolling moments require separately rounded products. On ARM, a
        # fused subtract can turn a zero variance into a nonzero residual.
        cmd.extend(["--fp-mode", "contract=off"])
    if mcpu:
        cmd.extend(["--mcpu", mcpu])
    return cmd


def _stamp_path(out: Path) -> Path:
    return STAMP_DIR / f"{out.name}.key"


def _is_current(out: Path, key: str) -> bool:
    try:
        recorded = _stamp_path(out).read_text(encoding="ascii").split()
        if len(recorded) != 2 or recorded[0] != key:
            return False
        data = out.read_bytes()
    except (FileNotFoundError, UnicodeDecodeError):
        return False
    return bool(data) and sha256(data).hexdigest() == recorded[1]


def build_binding(args: list[str], src: Path, out: Path, key: str) -> None:
    start = perf_counter()
    # Do not let a failed build replace a working extension or its build key.
    with tempfile.TemporaryDirectory(prefix=".mojagg-build-", dir=OUT_DIR) as temp:
        candidate = Path(temp) / out.name
        cmd = [*args, "-o", str(candidate), str(src)]
        print("build:", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
        data = candidate.read_bytes()
        if not data:
            raise RuntimeError(f"Mojo produced an empty extension: {out.name}")
        with tempfile.TemporaryDirectory(dir=STAMP_DIR) as stamp_temp:
            stamp = Path(stamp_temp) / "key"
            stamp.write_text(f"{key} {sha256(data).hexdigest()}\n", encoding="ascii")
            candidate.replace(out)
            stamp.replace(_stamp_path(out))
    print(f"built: {out.name} ({perf_counter() - start:.2f} s)", flush=True)


def main() -> int:
    start = perf_counter()
    force = "--force" in sys.argv
    wheel = "--wheel" in sys.argv
    all_targets = "--all-targets" in sys.argv or os.environ.get("MOJAGG_ALL_TARGETS") == "1"
    explicit_mcpu = parse_mcpu_arg()
    mcpu = explicit_mcpu or get_target_mcpu()
    exe = mojo()

    machine = platform.machine().lower()
    # Multi-target compilation for x86_64 when packaging wheels or explicitly requested:
    # builds both baseline (x86-64-v3 / AVX2) and high-performance (x86-64-v4 / AVX-512)
    # extensions for runtime CPU dispatch without sacrificing compatibility.
    should_build_multi_target = (
        (wheel or all_targets)
        and machine in ("x86_64", "amd64")
        and explicit_mcpu is None
        and os.environ.get("MOJAGG_TARGET_CPU") is None
    )

    jobs = [(name, mcpu, name) for name in BINDINGS]
    if should_build_multi_target:
        jobs.extend((name, "x86-64-v4", f"{name}_v4") for name in BINDINGS)

    try:
        max_workers = int(os.environ.get("MOJAGG_BUILD_JOBS", str(len(jobs))))
    except ValueError as exc:
        raise SystemExit("MOJAGG_BUILD_JOBS must be a positive integer") from exc
    if max_workers < 1:
        raise SystemExit("MOJAGG_BUILD_JOBS must be a positive integer")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STAMP_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {OUT_DIR / f"{out_name}{EXT_SUFFIX}" for _, _, out_name in jobs}
    for name in BINDINGS:
        # Old ABIs and unrequested v4 variants must not shadow the current build.
        for suffix in (".so", ".dylib", ".pyd"):
            for old in OUT_DIR.glob(f"{name}*{suffix}"):
                if old not in outputs:
                    old.unlink(missing_ok=True)
                    _stamp_path(old).unlink(missing_ok=True)

    source_keys = _source_fingerprints()
    toolchain_key = _toolchain_fingerprint(exe)
    pending = []
    for name, target, out_name in jobs:
        args = _compiler_args(exe, target, name)
        src = BINDINGS_DIR / f"{name}.mojo"
        out = OUT_DIR / f"{out_name}{EXT_SUFFIX}"
        key = _fingerprint(
            [toolchain_key, source_keys[name] if source_keys else None, args, str(src), str(out)]
        )
        # A host-selected target can change without changes to the flags.
        if not force and source_keys and target not in (None, "native") and _is_current(out, key):
            print(f"up to date: {out.name}", flush=True)
        else:
            pending.append((args, src, out, key))

    if pending:
        max_workers = min(max_workers, len(pending))
        print(
            f"building {len(pending)} native extensions with {max_workers} parallel jobs",
            flush=True,
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(build_binding, *job) for job in pending]
            for future in concurrent.futures.as_completed(futures):
                future.result()
    print(f"native extensions ready in {perf_counter() - start:.2f} s", flush=True)

    if wheel:
        dist_dir = ROOT / "dist"
        dist_dir.mkdir(parents=True, exist_ok=True)
        wheel_cmd = [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "-w",
            str(dist_dir),
            str(ROOT),
        ]
        print("package wheel:", " ".join(wheel_cmd), flush=True)
        subprocess.run(wheel_cmd, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
