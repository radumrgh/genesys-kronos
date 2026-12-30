from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch

MODEL_NAMES = ("forward_model",)


class NeuralCheckpointManager:
    """Saves and loads the PyTorch weights of each agent's world model.

    Directory layout:
        {base_dir}/{agent_id}/
            manifest.json
            forward_model.pt

    Older saves may also hold weights of models that no longer exist; those
    files are left alone and never read.
    """

    def __init__(self, base_dir: str | Path = "data/checkpoints") -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save(self, agent_id: str, forward_model: Any | None = None) -> None:
        """Persist the model state to disk."""
        folder = self.base_dir / agent_id
        folder.mkdir(parents=True, exist_ok=True)
        saved: dict[str, bool] = {}
        if forward_model is not None:
            torch.save(forward_model.state_dict(), folder / "forward_model.pt")
            saved["forward_model"] = True
        # Small manifest so that loaders know what exists
        (folder / "manifest.json").write_text(
            json.dumps(saved, indent=2), encoding="utf-8"
        )

    def load(self, agent_id: str) -> dict[str, Any]:
        """Return model name -> state_dict; missing or corrupt files are skipped."""
        folder = self.base_dir / agent_id
        try:
            manifest = json.loads(
                (folder / "manifest.json").read_text(encoding="utf-8")
            )
        except (json.JSONDecodeError, OSError):
            return {}

        result: dict[str, Any] = {}
        for name in MODEL_NAMES:
            if manifest.get(name):
                try:
                    result[name] = torch.load(folder / f"{name}.pt", weights_only=True)
                except Exception:
                    pass  # missing or corrupted checkpoint, skip
        return result

    def delete(self, agent_id: str) -> None:
        """Remove all checkpoints for an agent."""
        shutil.rmtree(self.base_dir / agent_id, ignore_errors=True)
