"""Ensure pytest never creates config.json or library_data inside the repository tree."""
from __future__ import annotations

import atexit
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

_TEST_ROOT = Path(tempfile.mkdtemp(prefix="retouch-pytest-"))
_CFG_PATH = _TEST_ROOT / "config.json"
_settings = {"library_dir": str(_TEST_ROOT / "library_data")}
if os.environ.get("RETOUCH_TEST_MODELS"):
    _settings["models_dir"] = os.environ["RETOUCH_TEST_MODELS"]
_CFG_PATH.write_text(json.dumps(_settings), encoding="utf-8")
os.environ["RETOUCH_CONFIG"] = str(_CFG_PATH)


@atexit.register
def _remove_test_library():
    # Windows will not remove SQLite files while the restored default connection is open.
    module = sys.modules.get("app.runtime")
    db = getattr(getattr(module, "runtime", None), "_db", None)
    if db is not None and db.library_dir.is_relative_to(_TEST_ROOT):
        db.close()
    shutil.rmtree(_TEST_ROOT, ignore_errors=True)
