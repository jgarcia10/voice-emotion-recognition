import json
from pathlib import Path

from ser.export import load_exported


class Registry:
    def __init__(self, weights_dir: Path):
        self.dir = Path(weights_dir)
        self.index = json.loads((self.dir / "index.json").read_text())
        self._ids = {m["id"] for m in self.index}
        self._cache = {}

    def get(self, run_id: str):
        if run_id not in self._ids:
            raise KeyError(run_id)
        if run_id not in self._cache:
            self._cache[run_id] = load_exported(self.dir, run_id)
        return self._cache[run_id]

    def ids_for(self, language: str) -> list[str]:
        return [m["id"] for m in self.index if m["language"] == language]
