"""Public SDK modules and checkout entrypoints preserve the installed namespace."""

from pathlib import Path
import subprocess
import sys
import textwrap

import pytest


ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    "", ".config", ".trajectory",
    ".control", ".control.send", ".control.receive", ".control.mocap", ".control.types",
    ".kinematics", ".kinematics.model", ".kinematics.solver", ".kinematics.types",
)
ENTRYPOINTS = ("examples/read_jntsdk_state.py", "examples/play_arms.py", "examples/solve_ik.py")


def test_cold_imports_load_public_modules_without_opening_transports(tmp_path):
    # A fresh isolated interpreter avoids pytest's import cache, PYTHONPATH,
    # and installed SDK copies. The caller's directory need not be the checkout.
    script = textwrap.dedent("""
        import ctypes
        import importlib
        from pathlib import Path
        import socket
        import sys

        def reject_io(*args, **kwargs):
            raise AssertionError("import must not open sockets or native libraries")

        socket.socket = reject_io
        ctypes.CDLL = reject_io
        root = Path(sys.argv[1]).resolve()
        source = root / "src"
        sys.path.insert(0, str(root))
        from tools.source_import import load_source_package
        package = load_source_package(root)
        assert load_source_package(root) is package
        assert package.__name__ == package.__package__ == "openloong"
        assert [Path(path).resolve() for path in package.__path__] == [source]
        assert Path(package.__file__).resolve() == source / "__init__.py"
        for suffix in sys.argv[2:]:
            name = "openloong" + suffix
            module = importlib.import_module(name)
            assert module.__name__ == module.__spec__.name == name, name
            assert Path(module.__file__).resolve().is_relative_to(source), (
                name, module.__file__)
            for exported in getattr(module, "__all__", ()):
                assert hasattr(module, exported), (name, exported)
        assert "src" not in sys.modules
    """)
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(ROOT), *MODULES],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_source_import_rejects_an_already_loaded_different_sdk(tmp_path):
    script = textwrap.dedent("""
        import importlib.util
        from pathlib import Path
        import sys
        from types import ModuleType

        root = Path(sys.argv[1]).resolve()
        sys.path.insert(0, str(root))
        from tools.source_import import load_source_package
        other = Path.cwd() / "installed/openloong/__init__.py"
        existing = ModuleType("openloong")
        existing.__file__ = str(other)
        existing.__path__ = [str(other.parent)]
        existing.__spec__ = importlib.util.spec_from_file_location(
            "openloong", other, submodule_search_locations=existing.__path__)
        sys.modules["openloong"] = existing
        try:
            load_source_package(root)
        except ImportError as error:
            assert "already loaded" in str(error), error
        else:
            raise AssertionError("must reject a different SDK before importing source modules")
        assert sys.modules["openloong"] is existing
        assert "openloong.control" not in sys.modules
    """)
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(ROOT)],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
def test_source_entrypoint_help_runs_outside_checkout_without_install(entrypoint, tmp_path):
    result = subprocess.run(
        [sys.executable, "-I", str(ROOT / entrypoint), "--help"],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, (entrypoint, result.returncode, result.stdout, result.stderr)
    assert "usage:" in result.stdout
