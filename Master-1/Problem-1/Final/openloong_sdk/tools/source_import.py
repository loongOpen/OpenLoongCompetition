"""Load the checkout's flat ``src`` directory as the public ``openloong`` package.

Repository scripts use this helper before importing the SDK. Installed users
continue to import ``openloong`` through the normal Python package mechanism.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType


def load_source_package(root: str | Path | None = None) -> ModuleType:
    """Load this checkout without installing it or changing its package name.

    A process may use one SDK copy only: an already imported package must have
    the same source file and package search directory. Package registration
    precedes execution so relative imports retain their canonical names.
    """
    root = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[1]
    source = root / "src"
    initializer = source / "__init__.py"
    if not initializer.is_file():
        raise ImportError(f"OpenLoong source package is missing: {initializer}")

    if "openloong" in sys.modules:
        package = sys.modules["openloong"]
        origin = getattr(package, "__file__", None)
        specification = getattr(package, "__spec__", None)
        paths = getattr(package, "__path__", ())
        if (origin is not None and Path(origin).resolve() == initializer
                and getattr(specification, "name", None) == "openloong"
                and getattr(specification, "origin", None) == str(initializer)
                and [Path(path).resolve() for path in paths] == [source]):
            return package
        raise ImportError(
            f"openloong is already loaded from {origin!r}; "
            f"refusing to mix it with the source package at {initializer}")

    specification = importlib.util.spec_from_file_location(
        "openloong", initializer, submodule_search_locations=[str(source)])
    if specification is None or specification.loader is None:
        raise ImportError(f"Could not load the OpenLoong source package: {initializer}")
    package = importlib.util.module_from_spec(specification)
    before = set(sys.modules)
    sys.modules["openloong"] = package
    try:
        specification.loader.exec_module(package)
    except BaseException:
        # A failed import must not leave a partial SDK available to later calls.
        for name in set(sys.modules) - before:
            if name == "openloong" or name.startswith("openloong."):
                del sys.modules[name]
        raise
    return package
