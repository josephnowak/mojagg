from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from scripts import build_ext


@pytest.fixture
def native_build(tmp_path, monkeypatch):
    src = tmp_path / "src"
    bindings = src / "mojagg" / "python"
    bindings.mkdir(parents=True)
    for name in build_ext.BINDINGS:
        (bindings / f"{name}.mojo").write_text("", encoding="utf-8")
    out = tmp_path / "python" / "mojagg"
    compiler = tmp_path / "mojo"
    compiler.touch()
    build = SimpleNamespace(
        outputs=out, built=[], wheels=[], version="1", failure=None, src=src, bindings=bindings
    )

    def run(cmd, *, cwd, check):
        if cmd[0] != str(compiler):
            build.wheels.append(cmd)
            return
        assert "-O3" in cmd
        dest = Path(cmd[cmd.index("-o") + 1])
        build.built.append(dest.name)
        dest.write_text(f"{dest.name} ({len(build.built)})", encoding="utf-8")
        if build.failure == dest.name:
            raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(build_ext, "ROOT", tmp_path)
    monkeypatch.setattr(build_ext, "SRC", src)
    monkeypatch.setattr(build_ext, "BINDINGS_DIR", bindings)
    monkeypatch.setattr(build_ext, "OUT_DIR", out)
    monkeypatch.setattr(build_ext, "STAMP_DIR", tmp_path / "build" / "mojagg-native")
    monkeypatch.setattr(build_ext, "EXT_SUFFIX", ".cpython-test.so")
    monkeypatch.setattr(build_ext, "mojo", lambda: str(compiler))
    monkeypatch.setattr(build_ext.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        build_ext,
        "subprocess",
        SimpleNamespace(run=run, check_output=lambda *args, **kwargs: build.version),
    )
    monkeypatch.setattr(build_ext.sys, "argv", ["build_ext.py"])
    for name in ("MOJAGG_TARGET_CPU", "MOJAGG_BUILD_JOBS", "MOJAGG_ALL_TARGETS"):
        monkeypatch.delenv(name, raising=False)
    return build


def _output_names(suffix=None):
    return {f"{name}{suffix or build_ext.EXT_SUFFIX}" for name in build_ext.BINDINGS}


def test_native_rebuild_tracks_only_relevant_sources(native_build):
    build = native_build
    build_ext.main()
    assert set(build.built) == _output_names()

    build.built.clear()
    build_ext.main()
    (build.outputs / "groupby.py").write_text("# pure Python change", encoding="utf-8")
    build_ext.main()
    assert not build.built

    group = build.src / "mojagg" / "groupby" / "nansum.mojo"
    group.parent.mkdir()
    group.write_text("# group-only change", encoding="utf-8")
    build_ext.main()
    assert build.built == [f"groupby_native{build_ext.EXT_SUFFIX}"]

    build.built.clear()
    group.unlink()
    build_ext.main()
    assert build.built == [f"groupby_native{build_ext.EXT_SUFFIX}"]

    build.built.clear()
    (build.bindings / "runner.mojo").write_text("# shared change", encoding="utf-8")
    build_ext.main()
    assert set(build.built) == _output_names()


def test_native_rebuild_is_conservative_about_cross_family_imports(native_build):
    build = native_build
    (build.bindings / "moving_native.mojo").write_text(
        "from mojagg.groupby.nansum import GroupNanSum\n", encoding="utf-8"
    )
    build_ext.main()
    build.built.clear()
    (build.bindings / "groupby_native.mojo").write_text("# changed", encoding="utf-8")
    build_ext.main()
    assert set(build.built) == _output_names()


@pytest.mark.parametrize("damage", ["missing_binary", "wrong_binary", "missing_key", "wrong_key"])
def test_native_rebuild_checks_binary_and_key(native_build, damage):
    build = native_build
    build_ext.main()
    build.built.clear()
    out = build.outputs / f"moving_native{build_ext.EXT_SUFFIX}"
    if damage == "missing_binary":
        out.unlink()
    elif damage == "wrong_binary":
        out.write_bytes(b"x" * out.stat().st_size)
    elif damage == "missing_key":
        build_ext._stamp_path(out).unlink()
    else:
        build_ext._stamp_path(out).write_bytes(b"\xff")

    build_ext.main()
    assert build.built == [out.name]


def test_failed_build_preserves_previous_binary_and_key(native_build):
    build = native_build
    build_ext.main()
    out = build.outputs / f"groupby_native{build_ext.EXT_SUFFIX}"
    stamp = build_ext._stamp_path(out)
    previous = out.read_bytes(), stamp.read_bytes()
    (build.bindings / "groupby_native.mojo").write_text("# changed", encoding="utf-8")
    build.failure = out.name
    with pytest.raises(subprocess.CalledProcessError):
        build_ext.main()
    assert (out.read_bytes(), stamp.read_bytes()) == previous

    build.built.clear()
    build.failure = None
    build_ext.main()
    assert build.built == [out.name]


def test_native_rebuild_tracks_compiler_flags_and_abi(native_build, monkeypatch):
    build = native_build
    build_ext.main()
    build.built.clear()
    build.version = "2"
    build_ext.main()
    assert set(build.built) == _output_names()

    build.built.clear()
    monkeypatch.setenv("MOJAGG_TARGET_CPU", "x86-64-v2")
    build_ext.main()
    assert set(build.built) == _output_names()

    build.built.clear()
    monkeypatch.setattr(build_ext.sys, "argv", ["build_ext.py", "--force"])
    build_ext.main()
    assert set(build.built) == _output_names()

    build.built.clear()
    monkeypatch.setattr(build_ext.sys, "argv", ["build_ext.py"])
    monkeypatch.setattr(build_ext, "EXT_SUFFIX", ".cpython-other.so")
    build_ext.main()
    assert set(build.built) == _output_names()
    assert {path.name for path in build.outputs.iterdir()} == _output_names()


def test_wheel_builds_variants_without_rebuilding_current_baseline(native_build, monkeypatch):
    build = native_build
    build_ext.main()
    build.built.clear()
    monkeypatch.setattr(build_ext.sys, "argv", ["build_ext.py", "--wheel"])
    build_ext.main()
    variants = {f"{name}_v4{build_ext.EXT_SUFFIX}" for name in build_ext.BINDINGS}
    assert set(build.built) == variants
    assert {path.name for path in build.outputs.iterdir()} == _output_names() | variants
    assert len(build.wheels) == 1

    build.built.clear()
    monkeypatch.setattr(build_ext.sys, "argv", ["build_ext.py"])
    build_ext.main()
    assert not build.built
    assert {path.name for path in build.outputs.iterdir()} == _output_names()
