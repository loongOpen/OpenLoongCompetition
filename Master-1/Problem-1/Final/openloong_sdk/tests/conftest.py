"""Use the checkout's canonical SDK namespace during source test collection."""
from pathlib import Path

from tools.source_import import load_source_package


ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "src" / "__init__.py").is_file():
    load_source_package(ROOT)
