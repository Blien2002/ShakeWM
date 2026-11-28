"""Prepare synchronized two-camera video features and physical targets once per episode."""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from .config import digest_json, file_sha256
from .data import load_episode, read_manifest
from .encoder import MockTeacher, encode_tubelets
from .physics import FEATURES, PEAK_JERK, physics_targets


def aligned_physics(episode):
    """Pair RGB (t-50 ms,t) with IMU (t-100 ms,t]. Expose the actual sensor-ready time."""
    times = episode["rgb_time"]
    if not np.allclose(np.diff(times), 0.05, atol=1e-6, rtol=0):
        raise ValueError("expected two synchronized 20 Hz views")
    ends = np.arange(2, len(times), 2)
    ts = times[ends]
    acq = episode["imu_acquisition_time"]
    right = np.searchsorted(acq, ts + 1e-8)
    indices = right[:, None] + np.arange(-20, 0)
    p = np.zeros((len(ends), len(FEATURES)), np.float32)
    valid = episode["rgb_valid"][ends] & episode["rgb_valid"][ends - 1] & (indices[:, 0] >= 0)
    ready = np.full(len(ends), np.inf)
    raw = np.zeros((len(ends), 20, 6), np.float32)
    if len(acq):
        indices = indices.clip(0, len(acq) - 1)
        expected = ts[:, None] + np.arange(-19, 1) / 200
        valid &= np.isclose(acq[indices], expected, atol=1e-6, rtol=0).all(1)
        valid &= episode["imu_live"][indices].all(1) & (ts <= episode["end_time"] + 1e-8)
        ready = np.maximum(ts, episode["imu_delivery_time"][indices[:, -1]])
        raw[valid] = episode["imu"][indices[valid]]
        p[valid] = physics_targets(raw[valid])
    return ends, p, valid, ready, raw


def score_windows(p, valid, ts, ready, end, config):
    rows = []
    for origin in range(config.context - 1, len(p) - 1, config.window_stride):
        start = origin - config.context + 1
        if not valid[start : origin + 1].all() or ready[start : origin + 1].max() >= min(end + 1e-8, ts[origin + 1]):
            continue
        length = int(np.cumprod(valid[origin + 1 : origin + 1 + config.horizon]).sum())
        if length:
            rows.append((start, length, p[start : origin + 1 + length, PEAK_JERK].max()))
    return np.asarray(rows, dtype=[("start", "i8"), ("length", "i4"), ("score", "f4")])


def prepare_cache(manifest_path, output, teacher, config, batch_size=4):
    manifest, root = read_manifest(manifest_path)
    if isinstance(teacher, MockTeacher) and not manifest.get("synthetic"):
        raise ValueError("mock tubelet features require a synthetic manifest")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    teacher_spec = dict(
        teacher.contract,
        temporal_mode="two_frame_video",
        views=["main", "wrist"],
        patches=2 * teacher.contract["patches"],
    )
    index = dict(
        schema="shakewm.tubelets.v2",
        teacher=teacher_spec,
        features=FEATURES,
        synthetic=manifest.get("synthetic", False),
        manifest_hash=digest_json(manifest),
        windows=[config.context, config.horizon, config.window_stride],
        episodes=[],
    )
    train, training_scores, train_raw = [], [], []
    for number, row in enumerate(manifest["episodes"]):
        episode = load_episode(root / row["path"])
        if "rgb_wrist" not in episode or episode["rgb"].shape != episode["rgb_wrist"].shape:
            raise ValueError("dual-view input required; import native recordings with --camera both")
        ends, p, valid, ready, raw = aligned_physics(episode)
        if not len(ends):
            continue
        directory = output / str(number)
        directory.mkdir()
        z = np.lib.format.open_memmap(
            directory / "z.npy",
            mode="w+",
            dtype="float16",
            shape=(len(ends), teacher_spec["patches"], teacher_spec["feature_dim"]),
        )
        for start in range(0, len(ends), batch_size):
            pairs = ends[start : start + batch_size, None] + [-1, 0]
            z[start : start + len(pairs)] = encode_tubelets(teacher, episode["rgb"][pairs], episode["rgb_wrist"][pairs])
        del z
        np.save(directory / "p.npy", p)
        np.save(directory / "raw.npy", raw)
        ts = episode["rgb_time"][ends]
        toppled = episode.get("toppled", np.zeros(len(episode["rgb_time"]), bool))
        if toppled.shape != episode["rgb_valid"].shape or toppled.dtype != bool:
            raise ValueError("optional toppled must be a boolean annotation per RGB frame")
        toppling = toppled[ends] | toppled[ends - 1]
        np.savez(
            directory / "timing.npz",
            toppling=toppling,
            valid=valid,
            time=ts,
            ready=ready,
            end=float(episode["end_time"]),
        )
        windows = score_windows(p, valid, ts, ready, float(episode["end_time"]), config)
        np.save(directory / "windows.npy", windows)
        if row["split"] == "train" and valid.any():
            training_scores.extend(windows["score"].tolist())
            selected = raw[valid].reshape(-1, 6).astype("float64")
            train_raw.append((len(selected), selected.sum(0), np.square(selected).sum(0)))
            train.append(p[valid].astype("float64"))
        index["episodes"].append(
            dict(
                directory=str(number),
                id=row["id"],
                split=row["split"],
                annotated_toppling="toppled" in episode,
                termination=row.get("termination"),
                state_id=row["state_id"],
                checksums={f.name: file_sha256(f) for f in directory.iterdir()},
            )
        )
    if not train or not training_scores:
        raise ValueError("no valid training tubelets")
    index["jerk_cuts"] = np.quantile(training_scores, [0.5, 0.9]).tolist()
    count = sum(n for n, _, _ in train_raw)
    raw_mean = sum(s for _, s, _ in train_raw) / count
    raw_std = np.sqrt(np.maximum(sum(s for _, _, s in train_raw) / count - raw_mean**2, 1e-12))
    index["raw_normalization"] = dict(mean=raw_mean.tolist(), std=raw_std.tolist())
    train = np.concatenate(train)
    index["normalization"] = dict(mean=train.mean(0).tolist(), std=train.std(0).clip(1e-6).tolist(), count=len(train))
    (output / "index.json").write_text(json.dumps(index, allow_nan=False))
    return index


@lru_cache(maxsize=8)
def read_latents(directory):
    return np.load(directory / "z.npy", mmap_mode="r", allow_pickle=False)


class PhysicsWindows(Dataset):
    """Only contiguous history and valid forecast prefixes, including terminal short horizons."""

    def __init__(self, directory, split, context, horizon, stride=1, raw_history=False):
        root = Path(directory)
        self.index = json.loads((root / "index.json").read_text())
        if self.index["schema"] != "shakewm.tubelets.v2" or self.index["features"] != list(FEATURES):
            raise ValueError("incompatible tubelet cache")
        if self.index["windows"] != [context, horizon, stride]:
            raise ValueError("prepare the cache with matching context, horizon and stride")
        self.raw_history = raw_history
        self.context, self.horizon = context, horizon
        self.windows, self.scores, self.episodes = [], [], []
        stats = self.index["normalization"]
        mean, std = (np.array(stats[k], np.float32) for k in ("mean", "std"))
        for row in self.index["episodes"]:
            if row["split"] != split:
                continue
            path = root / row["directory"]
            for name, checksum in row["checksums"].items():
                if file_sha256(path / name) != checksum:
                    raise ValueError(f"tubelet cache checksum mismatch: {path / name}")
            p = np.load(path / "p.npy")
            with np.load(path / "timing.npz") as timing:
                ts, ready, toppling = (timing[k] for k in ("time", "ready", "toppling"))
            number = len(self.episodes)
            self.episodes.append((path, (p - mean) / std, row, ts, ready, toppling))
            for start, length, score in np.load(path / "windows.npy"):
                self.windows.append((number, int(start), int(length)))
                self.scores.append(float(score))
        if not self.windows:
            raise ValueError(f"no eligible {split} forecast windows")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        number, start, length = self.windows[i]
        path, p, row, ts, ready, toppling = self.episodes[number]
        c = self.context
        # Padding repeats a valid value and is excluded from every metric and loss.
        ix = start + np.arange(c + self.horizon).clip(max=c + length - 1)
        item = dict(
            z=torch.from_numpy(read_latents(path)[ix].astype("float32")),
            p=torch.from_numpy(p[ix]),
            mask=torch.arange(self.horizon) < length,
            score=self.scores[i],
            episode=row["id"],
            toppling=bool(toppling[start + c : start + c + length].any()),
            origin=ts[start + c - 1],
            available_at=ready[start : start + c].max(),
        )
        if self.raw_history:
            stats = self.index["raw_normalization"]
            mean, std = (np.asarray(stats[k], np.float32) for k in ("mean", "std"))
            raw = np.load(path / "raw.npy", mmap_mode="r")[ix[:c]]
            item["raw"] = torch.from_numpy((raw - mean) / std)
        return item


def bucket_sampler(scores, cuts, balanced, batch_size, generator):
    buckets = np.searchsorted(cuts, scores, side="left")
    counts = np.bincount(buckets, minlength=3)
    weights = 1 / counts[buckets] if balanced else np.ones(len(scores))
    return WeightedRandomSampler(weights, batch_size, replacement=True, generator=generator)


def history_at_chunk(z, physical, times, ready, valid, chunk_time, context, normalization):
    """Select a complete *available* context on one recording's clock, for a single VLA stream.

    z is the tensor of encoded tubelets; physical contains once-compressed targets before Z-score.
    Return batched histories and the RGB endpoint on which forecast interval numbers are based.
    """
    times, ready, valid = np.asarray(times), np.asarray(ready), np.asarray(valid)
    if (
        len(z) != len(times)
        or physical.shape != (len(times), len(FEATURES))
        or ready.shape != times.shape
        or valid.shape != times.shape
        or context < 1
    ):
        raise ValueError("inconsistent visual/physical history")
    available = np.flatnonzero(valid & (times <= chunk_time) & (ready <= chunk_time))
    if len(available) < context:
        raise ValueError("insufficient delivered history at action chunk start")
    ix = available[-context:]
    if not (np.diff(ix) == 1).all() or not np.allclose(np.diff(times[ix]), 0.1, rtol=0, atol=1e-6):
        raise ValueError("gap in the latest delivered context")
    stats = [torch.as_tensor(normalization[k], device=z.device, dtype=torch.float32) for k in ("mean", "std")]
    p = torch.as_tensor(physical, device=z.device, dtype=torch.float32)[ix]
    return z[ix].unsqueeze(0), ((p - stats[0]) / stats[1]).unsqueeze(0), float(times[ix[-1]])
