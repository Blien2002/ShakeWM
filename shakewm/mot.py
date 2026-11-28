"""Single-stage exogenous predictor. Visual patches never enter the physical expert."""

import math
from zipfile import is_zipfile

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig, PHYSICAL_MODES
from .encoder import clean_state
from .imu import IMUTokens
from .model import Block, rope_positions


def mlp(dim_in, hidden, dim_out):
    return nn.Sequential(nn.Linear(dim_in, hidden), nn.GELU(), nn.Linear(hidden, dim_out))


def zero_linear(dim_in, dim_out):
    layer = nn.Linear(dim_in, dim_out)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class IMUBlock(nn.Module):
    """Both history and slot queries attend exclusively to causal historical keys and values."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(25)
        self.attn = nn.MultiheadAttention(25, 5, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(25), mlp(25, 100, 25))

    def forward(self, history, slots, future_mask):
        t = history.size(1)
        queries = torch.cat((history, slots), dim=1)
        keys = self.norm(history)
        update, _ = self.attn(self.norm(queries), keys, keys, attn_mask=future_mask, need_weights=False)
        x = queries + update
        return (x + self.ff(x)).split(t, dim=1)


class PhysicalShakeWM(nn.Module):
    """Predict absolute next-tubelet visual features and standardized physical targets."""

    def __init__(self, config=None):
        super().__init__()
        config = ModelConfig(imu_mode="physical") if config is None else config
        if config.imu_mode not in PHYSICAL_MODES:
            raise ValueError("physical model requires a physical variant")
        self.config = config
        self.variant = config.imu_mode
        self.physics_dim = 12 if self.variant == "impulse" else 25
        self.visual_in = nn.Linear(config.feature_dim, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.depth))
        self.norm = nn.LayerNorm(config.width, eps=1e-6 if config.visual_family == "vjepa2_ac" else 1e-5)
        self.visual_out = nn.Linear(config.width, config.feature_dim)
        self.view = nn.Parameter(torch.zeros(2, config.width))
        if self.variant == "hist_concat":
            self.history_tokens = IMUTokens(config.width, "v0")
        else:
            self.imu_enc = mlp(self.physics_dim, 50, 25)
            self.slot = nn.Parameter(torch.randn(25) * 0.02)
            self.imu_blocks = nn.ModuleList(IMUBlock() for _ in self.blocks)
            self.modulation = nn.ModuleList(
                zero_linear(25, config.width * (1 if self.variant == "impulse" else 3)) for _ in self.blocks
            )
            self.imu_head = mlp(25, 50, self.physics_dim)

    def load_visual(self, path):
        """Load every visual tensor, rejecting incomplete or dimension-incompatible predictors."""
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=is_zipfile(path))
        raw = clean_state(saved.get("predictor", saved.get("model", saved)))
        if "predictor_embed.weight" in raw and self.config.visual_family != "vjepa2_ac":
            raise ValueError("official AC weights require visual_family=vjepa2_ac")
        if (
            "visual_in.weight" in raw
            and saved.get("config", {}).get("model", {}).get("visual_family", "shakewm") != self.config.visual_family
        ):
            raise ValueError("visual predictor family mismatch")
        visual = {}
        target = self.state_dict()
        for name in target:
            if not name.startswith(("blocks.", "norm.", "visual_in.", "visual_out.")):
                continue
            source = name
            if name not in raw:
                source = (
                    name.replace("blocks.", "predictor_blocks.")
                    .replace(".attention.", ".attn.")
                    .replace(".mlp.0.", ".mlp.fc1.")
                    .replace(".mlp.2.", ".mlp.fc2.")
                    .replace("visual_in.", "predictor_embed.")
                    .replace("visual_out.", "predictor_proj.")
                )
                if name.startswith("norm."):
                    source = "predictor_" + name
            if source not in raw or raw[source].shape != target[name].shape:
                raise ValueError(f"missing/incompatible visual predictor tensor {source} for {name}")
            visual[name] = raw[source]
        prefix = "predictor_blocks." if "predictor_embed.weight" in raw else "blocks."
        depths = {int(name.split(".")[1]) for name in raw if name.startswith(prefix)}
        if depths != set(range(len(self.blocks))):
            raise ValueError("predictor depth mismatch")
        self.load_state_dict(visual, strict=False)

    def forward(self, z, p, *, oracle_next=None):
        visual, physical, _ = self._predict(z, p, oracle_next, None)
        return visual, physical

    def _predict(self, z, p, oracle_next, cache):
        b, steps, n, d = z.shape
        t = p.size(1)
        offset = t - steps
        g = self.config.grid
        expected_imu = (b, t, 20, 6) if self.variant == "hist_concat" else (b, t, self.physics_dim)
        if (
            (n, d) != (2 * g * g, self.config.feature_dim)
            or p.shape != expected_imu
            or not steps
            or offset < 0
            or (cache is None and offset != 0)
        ):
            raise ValueError("expected paired visual history [B,T,2P,D] and matching physical history")
        x = (self.visual_in(z).unflatten(2, (2, g * g)) + self.view[:, None, :]).flatten(2, 3)
        coords = rope_positions(steps, g, offset, z.device).reshape(steps, -1, 3)
        spatial = coords[:, 2:].repeat(1, 2, 1)
        if self.variant == "hist_concat":
            if cache is None:
                eligible = torch.ones((b, t, 2), dtype=torch.bool, device=p.device)
                tokens = self.history_tokens(b, t, short=p, eligible=eligible)
            else:
                tokens = self.history_tokens(b, steps, future=True)
            x = torch.cat((tokens, x), dim=2)
            spatial = torch.cat((coords[:, :2], spatial), dim=1)
        if self.variant == "oracle":
            if oracle_next is None or oracle_next.shape != p.shape:
                raise ValueError("oracle variant requires explicitly aligned ground-truth next physics")
            oracle = self.imu_enc(oracle_next)
        elif oracle_next is not None:
            raise ValueError("future measurements are reserved for the oracle ablation")
        block_size = x.size(2)
        pos = spatial.flatten(0, 1)
        x = x.flatten(1, 2)
        if self.variant != "hist_concat":
            hist = self.imu_enc(p)
            time = torch.arange(t, device=z.device).float()[:, None]
            freq = torch.exp(-math.log(10000) * torch.arange(13, device=z.device) / 13)
            angles = time * freq
            timing = torch.cat((angles.sin(), angles[:, :12].cos()), dim=-1).to(hist)
            hist = hist + timing
            slots = (self.slot + timing).expand(b, -1, -1)
            mask = torch.ones((t, t), device=z.device, dtype=torch.bool).triu(1).repeat(2, 1)
        updated = []
        for i, block in enumerate(self.blocks):
            modulation = None
            if self.variant != "hist_concat":
                hist, slots = self.imu_blocks[i](hist, slots, mask)
                condition = oracle if self.variant == "oracle" else slots
                field = self.modulation[i](condition[:, offset:])
                if self.variant == "impulse":
                    x = (x.unflatten(1, (steps, n)) + field.unsqueeze(2)).flatten(1, 2)
                else:
                    modulation = field
            args = (x, pos, None if cache is None else cache[i], block_size, False, modulation)
            if self.training and self.config.activation_checkpoint:
                x, kv = checkpoint(block, *args, use_reentrant=False)
            else:
                x, kv = block(*args)
            updated.append(kv)
        patches = x.reshape(b, steps, block_size, -1)[:, :, -n:]
        return (
            self.visual_out(self.norm(patches)),
            (None if self.variant == "hist_concat" else self.imu_head(slots[:, offset:])),
            updated,
        )

    def _forecast(self, z, p, horizon, truth=None, teacher_probability=0.0):
        if horizon < 1:
            raise ValueError("horizon must be positive")
        visuals, physics = [], []
        cache = None
        for h in range(horizon):
            next_p = torch.cat((p[:, 1:], truth[:, h : h + 1]), 1) if self.variant == "oracle" else None
            z_all, p_all, cache = self._predict(z, p, next_p, cache)
            future = z_all[:, -1:]
            visuals.append(future)
            predicted = None if p_all is None else p_all[:, -1:]
            if predicted is not None:
                physics.append(predicted)
            if h + 1 == horizon:
                break
            feedback = predicted
            if self.variant == "hist_concat":
                feedback = torch.zeros_like(p[:, -1:])
            elif self.variant == "oracle":
                feedback = truth[:, h : h + 1]
            elif teacher_probability:
                keep = torch.rand((len(z), 1, 1), device=z.device) < teacher_probability
                feedback = torch.where(keep, truth[:, h : h + 1], predicted)
            z, p = future, torch.cat((p, feedback), 1)
        return torch.cat(visuals, 1), torch.cat(physics, 1) if physics else None

    @torch.no_grad()
    def rollout(self, z, p, horizon):
        if self.variant == "oracle":
            raise ValueError("oracle requires oracle_rollout")
        return self._forecast(z, p, horizon)

    @torch.no_grad()
    def oracle_rollout(self, z, p, future_p):
        if self.variant != "oracle":
            raise ValueError("only oracle checkpoints accept future IMU")
        return self._forecast(z, p, future_p.size(1), future_p)
