import os
import shutil
import subprocess
import sys
from pathlib import Path

import mojagg


def test_source_import_without_native_extensions(tmp_path):
    shutil.copytree(
        Path(mojagg.__file__).parent,
        tmp_path / "mojagg",
        ignore=shutil.ignore_patterns("*.so", "*.pyd", "*.dylib", "__pycache__"),
    )
    script = """\
import mojagg

assert mojagg.__version__
try:
    mojagg.nansum([1.0, 2.0])
except ImportError as exc:
    assert "nanfuncs_native" in str(exc)
    assert "pixi run build-ext" in str(exc)
else:
    raise AssertionError("an unbuilt operation must raise ImportError")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
