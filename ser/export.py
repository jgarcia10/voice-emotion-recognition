import json
import shutil
from pathlib import Path

import torch

from ser.config import RUNS_DIR, STATS_DIR, WEIGHTS_DIR
from ser.models import build_model


def _headline(run_id: str) -> dict:
    try:
        stats = json.loads((STATS_DIR / f"{run_id}.json").read_text())
    except FileNotFoundError:
        raise SystemExit("run `python -m ser.evaluate` first")
    return {"uar": stats["metrics"]["uar"], "accuracy": stats["metrics"]["accuracy"]}


def export_all() -> list[dict]:
    index = []
    for run in sorted(p for p in RUNS_DIR.iterdir() if (p / "card.json").exists()):
        card = json.loads((run / "card.json").read_text())
        dest = WEIGHTS_DIR / card["id"]
        dest.mkdir(parents=True, exist_ok=True)
        state = torch.load(run / "model.pt", map_location="cpu")
        if card["arch"] == "resnet_ft":
            state = {k: v for k, v in state.items() if k.startswith("head.")}
        torch.save(state, dest / "model.pt")
        shutil.copy(run / "card.json", dest / "card.json")
        index.append({k: card[k] for k in ("id", "arch", "language", "classes", "input_kind")}
                     | {"speaker_independent": card.get("speaker_independent", True)}
                     | _headline(card["id"]))
    (WEIGHTS_DIR / "index.json").write_text(json.dumps(index, indent=2))
    return index


def load_exported(weights_dir: Path, run_id: str):
    card = json.loads((weights_dir / run_id / "card.json").read_text())
    model = build_model(card["arch"], len(card["classes"]))
    state = torch.load(weights_dir / run_id / "model.pt", map_location="cpu")
    model.load_state_dict(state, strict=card["arch"] != "resnet_ft")
    return model.eval(), card


if __name__ == "__main__":
    for entry in export_all():
        print(entry["id"], f"UAR {entry['uar']:.3f}")
