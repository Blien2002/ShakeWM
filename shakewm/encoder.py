"""Pinned official single-image EMA teacher, with explicit mock for CPU fixtures."""
import importlib
import json
from pathlib import Path
from zipfile import is_zipfile
import sys
import torch
from torch import nn
from torch.nn import functional as F
from .config import file_sha256

# Immutable V-JEPA 2.1 source revision used to build the official teacher.
UPSTREAM_COMMIT = "204698b45b3712590f06245fbfba32d3be539812"


class FrozenTeacher(nn.Module):
    """Base class for fixed image encoders that never receive training gradients."""

    def train(self, mode=True):
        """Keep the encoder in evaluation mode even when its parent model trains."""
        return super().train(False)

    @torch.no_grad()
    def encode_numpy(self, rgb):
        """Encode a uint8 NHWC RGB batch and return CPU float features.

        `rgb` has shape `[batch, height, width, 3]`; subclasses return
        `[batch, patches, feature_dim]`.
        """
        x = torch.as_tensor(rgb.copy(), device=self.device).permute(0, 3, 1, 2).float() / 255
        return self(x).float().cpu()


class MockTeacher(FrozenTeacher):
    """Deterministic pooled-RGB encoder for synthetic CPU pipeline checks only."""

    def __init__(self, grid=2, feature_dim=8, device="cpu"):
        """Set the synthetic feature grid, channel count, and execution device."""
        super().__init__()
        self.device = torch.device(device)
        self.grid, self.feature_dim = grid, feature_dim
        projection = torch.sin(torch.arange(3 * feature_dim).float().reshape(3, feature_dim))
        self.register_buffer("projection", projection)
        self.to(self.device).eval()
        self.contract = {"kind": "SYNTHETIC_MOCK_NOT_VJEPA", "version": 1, "patches": grid ** 2,
                         "feature_dim": feature_dim, "grid": grid, "preprocessing": "RGB float [0,1]; adaptive average pool"}

    def forward(self, x):
        """Pool each RGB image into a grid and project its three color channels."""
        pooled = F.adaptive_avg_pool2d(x, (self.grid, self.grid)).flatten(2).transpose(1, 2)
        return pooled @ self.projection


def official_architecture(source_root=None, giant=False):
    """Instantiate the hash-verified official ViT-B architecture without loading weights."""
    root = Path(source_root) if source_root else Path(__file__).resolve().parents[1] / "third_party/vjepa2"
    if not (root / "app/vjepa_2_1/models/vision_transformer.py").is_file():
        raise FileNotFoundError("official source unavailable; use an editable checkout installation")
    lock = json.loads((Path(__file__).resolve().parents[1] / "upstream.lock.json").read_text())
    if lock["commit"] != UPSTREAM_COMMIT or any(file_sha256(root / p) != sha for p, sha in lock["sha256"].items()):
        raise ValueError("pinned official source hash mismatch")
    sys.path.insert(0, str(root.resolve()))
    module = importlib.import_module("app.vjepa_2_1.models.vision_transformer")
    if not Path(module.__file__).resolve().is_relative_to(root.resolve()):
        raise RuntimeError("an unrelated app module shadows the pinned V-JEPA source")
    factory = module.vit_giant_xformers if giant else module.vit_base
    return factory(patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2,
                           use_sdpa=True, use_SiLU=False, wide_SiLU=True, uniform_power=False,
                           use_rope=True, img_temporal_dim_size=1, interpolate_rope=True)


def clean_state(state):
    """Remove known wrapper prefixes from checkpoint keys and reject collisions."""
    cleaned = {}
    for original, value in state.items():
        key = original
        for prefix in ["module.", "backbone."]:
            if key.startswith(prefix):
                key = key[len(prefix):]
        if key in cleaned:
            raise ValueError("checkpoint prefix cleaning produced duplicate keys")
        cleaned[key] = value
    return cleaned


class OfficialTeacher(FrozenTeacher):
    """Frozen V-JEPA 2.1 EMA image encoder with strict checkpoint and shape checks."""

    def __init__(self, checkpoint_path, device="cpu", expected_sha256=None, giant=False):
        """Load the local EMA checkpoint and bind its checksum into the feature contract."""
        super().__init__()
        if checkpoint_path is None:
            raise ValueError("official teacher requires an explicit local official checkpoint")
        sha = file_sha256(checkpoint_path)
        if expected_sha256 is not None and sha != expected_sha256:
            raise ValueError("checkpoint checksum mismatch")
        self.device = torch.device(device)
        self.encoder = official_architecture(giant=True) if giant else official_architecture()
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=is_zipfile(checkpoint_path))
        key = "target_encoder" if giant else "ema_encoder"
        if key not in state:
            raise ValueError(f"official encoder checkpoint must contain {key}")
        self.encoder.load_state_dict(clean_state(state[key]), strict=True)
        self.requires_grad_(False)
        self.to(self.device).eval()
        self.contract = {"kind": "official_vjepa2_1_vit_giant_384" if giant else "official_vjepa2_1_vit_base_384", "upstream_commit": UPSTREAM_COMMIT,
                         "weight_sha256": sha, "checkpoint_key": key, "input_size": 256,
                         "patches": 256, "feature_dim": 1408 if giant else 768, "grid": 16, "layer": "last_norm",
                         "extra_norm": False, "token_order": "row_major", "temporal_mode": "single_image_T1",
                         "preprocessing": "RGB [0,1]; require 256x256; ImageNet mean/std; no crop"}

    @torch.no_grad()
    def forward(self, x):
        """Encode `[B, 3, 256, 256]` RGB tensors into 256 patches of 768 features."""
        if tuple(x.shape[1:]) != (3, 256, 256):
            raise ValueError("official image input must be [B,3,256,256]")
        if not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError("input must be finite RGB float [0,1]")
        mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        # T=1 selects the official image branch, never bidirectional video features.
        z = self.encoder(((x - mean) / std).unsqueeze(2))
        if tuple(z.shape) != (len(x), 256, self.contract["feature_dim"]) or not torch.isfinite(z).all():
            raise RuntimeError("official 256px teacher shape/numeric contract failed")
        return z


@torch.no_grad()
def encode_tubelets(teacher, main, wrist):
    """Encode each two-frame interval and camera independently. Return [T,2P,D]."""
    import numpy as np

    if main.dtype != np.uint8 or wrist.dtype != np.uint8 or main.shape != wrist.shape:
        raise ValueError("expected matching uint8 main/wrist tubelets")
    if main.ndim != 5 or main.shape[1] != 2 or main.shape[-1] != 3:
        raise ValueError("expected [tubelets,2,height,width,3]")
    frames = np.stack((main, wrist), axis=1)
    x = torch.as_tensor(frames, device=teacher.device).flatten(0, 1).permute(0, 4, 1, 2, 3).float() / 255
    if isinstance(teacher, MockTeacher):
        z = teacher(x.mean(2))
    else:
        if x.shape[-2:] != (256, 256):
            raise ValueError("official video input requires 256x256 frames")
        mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
        std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
        z = teacher.encoder((x - mean) / std)
    expected = (2 * len(main), teacher.contract["patches"], teacher.contract["feature_dim"])
    if z.shape != expected or not torch.isfinite(z).all():
        raise ValueError("invalid tubelet teacher result")
    return z.reshape(len(main), 2 * expected[1], expected[2]).float().cpu()
