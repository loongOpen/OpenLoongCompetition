"""Shared SDK bootstrap helper for standalone teleop examples."""
from __future__ import annotations

import os
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if (
    "openloong" not in sys.modules
    and not os.environ.get("OPENLOONG_TEST_INSTALLED")
    and (_ROOT / "tools" / "source_import.py").is_file()
):
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from tools.source_import import load_source_package

    load_source_package(_ROOT)

from openloong import Configs, FeedbackClient, TeleopClient

__all__ = ["Configs", "FeedbackClient", "TeleopClient"]
