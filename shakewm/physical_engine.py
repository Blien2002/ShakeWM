"""Train and evaluate one physical predictor with the same fixed-origin sensor contract."""

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import digest_json, file_sha256
from .engine import load_checkpoint, make_optimizer, precision, save_checkpoint, to_device
from .mot import PhysicalShakeWM
from .tubelets import PhysicsWindows, bucket_sampler


def errors(pred, target):
    return (pred.float() - target.float()).abs().flatten(2).mean(-1)


def objective(model, batch, config, step):
    c, h = config.data.context, config.train.rollout_steps
    z, p = batch["z"], batch["p"][..., : model.physics_dim]
    probability = max(0.0, 1 - step / (0.2 * config.train.steps))
    history = batch.get("raw", p[:, :c])
    z_tf, p_tf = model(z[:, :c], history, oracle_next=p[:, 1 : c + 1] if model.variant == "oracle" else None)
    future_p = p[:, c : c + h]
    z_roll, p_roll = model._forecast(z[:, :c], history, h, future_p, probability)
    mask = batch["mask"][:, :h]
    terms = dict(z_tf=errors(z_tf, z[:, 1 : c + 1]).mean(), z_roll=errors(z_roll, z[:, c : c + h])[mask].mean())
    loss = terms["z_tf"] + terms["z_roll"]
    if p_tf is not None:
        terms.update(p_tf=errors(p_tf, p[:, 1 : c + 1]).mean(), p_roll=errors(p_roll, future_p)[mask].mean())
        loss = loss + config.train.physics_weight * (terms["p_tf"] + terms["p_roll"])
    return loss, {**{k: v.detach().item() for k, v in terms.items()}, "teacher_probability": probability}


@torch.no_grad()
def evaluate_physics(model, dataset, config, device, cuts):
    model.eval()
    c, h = config.data.context, config.data.horizon
    groups = {"all": {}, "high_impact": {}, "toppling": {}}
    for batch in DataLoader(dataset, batch_size=config.train.batch_size):
        batch = to_device(batch, device)
        z, p = batch["z"], batch["p"][..., : model.physics_dim]
        with precision(device, config.train.bf16):
            if model.variant == "oracle":
                zp, pp = model.oracle_rollout(z[:, :c], p[:, :c], p[:, c:])
            else:
                zp, pp = model.rollout(z[:, :c], batch.get("raw", p[:, :c]), h)
        metrics = {"latent_l1": errors(zp, z[:, c:]), "copy_last_l1": errors(z[:, c - 1 : c], z[:, c:])}
        if pp is not None:
            metrics["physical_l1"] = errors(pp, p[:, c:])
        for name, group in groups.items():
            mask = batch["mask"]
            if name == "high_impact":
                mask = mask & (batch["score"] > cuts[-1])[:, None]
            if name == "toppling":
                mask = mask & batch["toppling"][:, None]
            for key, values in {"count": torch.ones_like(mask, dtype=torch.long), **metrics}.items():
                group[key] = group.get(key, 0) + values.masked_fill(~mask, 0).sum(0).cpu()
    for group in groups.values():
        counts = group.pop("count").tolist()
        for k, v in group.items():
            group[k] = [float(total / n) if n else None for total, n in zip(v, counts)]
        group["count"] = counts
    return dict(
        protocol="fixed_origin_tubelets",
        variant=model.variant,
        synthetic=dataset.index["synthetic"],
        physical_units="train z-score",
        score="maximum log1p peak jerk over window",
        train_cuts=cuts,
        horizon_seconds=[(i + 1) / 10 for i in range(h)],
        **groups,
    )


def run(args, config):
    if getattr(args, "no_imu", False) or args.normalization:
        raise ValueError("physical runs use the cache normalization and explicit model variants")
    split = "train" if args.command == "train" else args.split
    d, t = config.data, config.train
    ds = PhysicsWindows(
        args.cache, split, d.context, d.horizon, d.window_stride, config.model.imu_mode == "hist_concat"
    )
    index = ds.index
    if args.manifest:
        from .data import read_manifest

        if digest_json(read_manifest(args.manifest)[0]) != index["manifest_hash"]:
            raise ValueError("cache belongs to a different manifest")
    spec = index["teacher"]
    if (spec["feature_dim"], spec["patches"]) != (config.model.feature_dim, 2 * config.model.grid**2):
        raise ValueError("teacher and visual expert dimensions disagree")
    model = PhysicalShakeWM(config.model).to(args.device)
    identity = digest_json(index)
    out = Path(args.output)
    if args.command == "eval":
        state = load_checkpoint(args.checkpoint, model, config, identity, spec, device=args.device)
        report = evaluate_physics(model, ds, config, args.device, state["normalization"]["jerk_cuts"])
        report.update(
            split=split,
            windows=len(ds),
            toppling_annotated_episodes=sum(r["annotated_toppling"] for r in index["episodes"] if r["split"] == split),
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, allow_nan=False))
        return
    cuts = index["jerk_cuts"]
    stats = {**index["normalization"], "jerk_cuts": cuts}
    if args.visual_checkpoint and args.resume:
        raise ValueError("choose visual initialization or resume")
    if args.visual_checkpoint:
        model.load_visual(args.visual_checkpoint)
    elif not args.resume and not index["synthetic"]:
        raise ValueError("production training requires --visual-checkpoint with compatible predictor weights")
    optimizer, scheduler = make_optimizer(model, config)
    generator = torch.Generator().manual_seed(t.seed + 1)
    step = 0
    out.mkdir(parents=True, exist_ok=True)
    if (out / "latest.pt").exists() and not args.resume:
        raise FileExistsError("use --resume or a new output directory")
    if args.resume:
        state = load_checkpoint(
            args.resume, model, config, identity, spec, optimizer, scheduler, generator, args.device
        )
        step = state["global_step"]
    sampler = bucket_sampler(ds.scores, cuts, t.balanced_sampling, t.batch_size, generator)
    loader = DataLoader(ds, sampler=sampler, batch_size=t.batch_size)
    if not args.resume or not (out / "provenance.json").exists():
        weights = args.resume or args.visual_checkpoint
        provenance = dict(
            cache_hash=identity,
            teacher=spec,
            synthetic=index["synthetic"],
            initialization="resume" if args.resume else ("visual_checkpoint" if weights else "random"),
            weights_sha256=file_sha256(weights) if weights else None,
            training_jerk_cuts=cuts,
            balanced=t.balanced_sampling,
        )
        (out / "provenance.json").write_text(json.dumps(provenance, indent=2))
    (out / "config.json").write_text(json.dumps(config.to_dict(), indent=2))
    finish = min(t.steps, args.stop_after) if args.stop_after is not None else t.steps
    if finish < step or finish < 1:
        raise ValueError("invalid stop-after")
    while step < finish:
        batch = to_device(next(iter(loader)), args.device)
        optimizer.zero_grad(set_to_none=True)
        with precision(args.device, t.bf16):
            loss, terms = objective(model, batch, config, step)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        step += 1
        with (out / "train.jsonl").open("a") as f:
            f.write(json.dumps(dict(step=step, loss=loss.item(), **terms), allow_nan=False) + "\n")
    save_checkpoint(
        out / "latest.pt", model, optimizer, scheduler, step, config, stats, spec, identity, generator, args.device
    )
