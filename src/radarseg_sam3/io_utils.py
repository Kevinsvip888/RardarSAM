from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def atomic_write_json(payload: Any, path: str | Path) -> None:
    """Write JSON atomically so interruption cannot leave a corrupt result."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)
