from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path


class CollaborationProtocolError(RuntimeError):
    pass


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
