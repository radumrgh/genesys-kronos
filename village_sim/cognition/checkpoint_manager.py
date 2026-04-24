from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


class NeuralCheckpointManager:
    """Saves and loads PyTorch model weights for per-agent neural components.

    Directory layout:
        {base_dir}/{agent_id}/
            forward_model.pt
            mbrl.pt
            adaptive_voxel_cnn.pt
            visual_encoder.pt
            continuous_policy.pt
    """

    def __init__(self, base_dir: str | Path = "data/checkpoints") -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _agent_dir(self, agent_id: str) -> Path:
        d = self.base_dir / agent_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save(
        self,
        agent_id: str,
        forward_model: Any | None = None,
        mbrl: Any | None = None,
        adaptive_voxel_cnn: Any | None = None,
        visual_encoder: Any | None = None,
        continuous_policy: Any | None = None,
    ) -> None:
        """Persist all available model states to disk."""
        ad = self._agent_dir(agent_id)
        saved: dict[str, bool] = {}

        if forward_model is not None and hasattr(forward_model, "state_dict"):
            torch.save(forward_model.state_dict(), ad / "forward_model.pt")
            saved["forward_model"] = True

        if mbrl is not None and hasattr(mbrl, "state_dict"):
            torch.save(mbrl.state_dict(), ad / "mbrl.pt")
            saved["mbrl"] = True

        if adaptive_voxel_cnn is not None and hasattr(adaptive_voxel_cnn, "state_dict"):
            torch.save(adaptive_voxel_cnn.state_dict(), ad / "adaptive_voxel_cnn.pt")
            saved["adaptive_voxel_cnn"] = True

        if visual_encoder is not None and hasattr(visual_encoder, "state_dict"):
            torch.save(visual_encoder.state_dict(), ad / "visual_encoder.pt")
            saved["visual_encoder"] = True

        if continuous_policy is not None and hasattr(continuous_policy, "state_dict"):
            torch.save(continuous_policy.state_dict(), ad / "continuous_policy.pt")
            saved["continuous_policy"] = True

        # Write a small JSON manifest so loaders know what exists
        manifest = ad / "manifest.json"
        manifest.write_text(json.dumps(saved, indent=2), encoding="utf-8")

    def load(self, agent_id: str) -> dict[str, Any]:
        """Load all available model states from disk.

        Returns a dict keyed by model name -> state_dict.
        Missing files are silently skipped.
        """
        ad = self.base_dir / agent_id
        result: dict[str, Any] = {}
        manifest_file = ad / "manifest.json"

        if not manifest_file.exists():
            return result

        try:
            manifest: dict[str, bool] = json.loads(
                manifest_file.read_text(encoding="utf-8")
            )
        except (json.JSONDecodeError, OSError):
            return result

        for name, exists in manifest.items():
            if not exists:
                continue
            pt_file = ad / f"{name}.pt"
            if pt_file.exists():
                try:
                    result[name] = torch.load(pt_file, weights_only=False)
                except Exception:
                    pass  # corrupted checkpoint, skip
        return result

    def delete(self, agent_id: str) -> None:
        """Remove all checkpoints for an agent."""
        ad = self.base_dir / agent_id
        if ad.exists():
            import shutil

            shutil.rmtree(ad)
