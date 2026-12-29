"""Puts a Forge Neo checkout on the import path, in CPU mode. MAGI2_FORGE_DIR points at it; without one, the tests that
need Forge Neo are skipped."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORGE_DIR = Path(os.environ.get("MAGI2_FORGE_DIR", "D:/AI/sd-webui-forge-neo-amd"))
FIXTURES = ROOT / "tests" / "fixtures"


def setup() -> bool:
    for path in (str(ROOT), str(ROOT / "tests")):
        if path not in sys.path:
            sys.path.insert(0, path)
    if not (FORGE_DIR / "backend").is_dir():
        return False
    sys.path[1:1] = [str(FORGE_DIR), str(FORGE_DIR / "modules_forge" / "packages")]
    # Forge Neo reads its options from the command line while it is imported
    argv, sys.argv = sys.argv, [sys.argv[0], "--cpu"]
    try:
        import backend.memory_management  # noqa: F401
        import modules.shared  # noqa: F401
    finally:
        sys.argv = argv
    return True


FORGE = setup()
