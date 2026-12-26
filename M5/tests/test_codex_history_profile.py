"""Regression checks for the M5 Windows sandbox history deny profile."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest


M5_ROOT = Path(__file__).resolve().parents[1]
BASELINES = ("B0", "B1", "B2", "B3", "B4")


def load_isolation_module(baseline: str):
    path = M5_ROOT / "methods" / baseline / "src/mlg/m5/codex_formal_isolation.py"
    if not path.is_file():
        path = M5_ROOT / "methods/shared/src/mlg/m5/codex_formal_isolation.py"
    name = f"m5_{baseline.lower()}_codex_formal_isolation_test"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load isolation module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class CodexHistoryProfileTests(unittest.TestCase):
    def test_transient_sqlite_sidecars_are_not_deny_targets(self):
        previous = os.environ.get("CODEX_HOME")
        try:
            with tempfile.TemporaryDirectory(prefix="m5-codex-home-") as home:
                os.environ["CODEX_HOME"] = home
                for baseline in BASELINES:
                    with self.subTest(baseline=baseline):
                        module = load_isolation_module(baseline)
                        paths = tuple(module.codex_history_profile_paths())
                        names = {path.name for path in paths}
                        self.assertEqual(paths[0], Path(home).resolve())
                        self.assertTrue(set(module._HISTORY_DATABASES) <= names)
                        self.assertFalse(any(
                            path.name.endswith((".sqlite-wal", ".sqlite-shm"))
                            for path in paths
                        ))
                        profile = " ".join(module.permission_profile_config_args())
                        self.assertNotIn(".sqlite-wal", profile)
                        self.assertNotIn(".sqlite-shm", profile)
        finally:
            if previous is None:
                os.environ.pop("CODEX_HOME", None)
            else:
                os.environ["CODEX_HOME"] = previous


if __name__ == "__main__":
    unittest.main()
