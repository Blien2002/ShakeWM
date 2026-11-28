"""Run with python -m shakewm.cli (train/eval/cache/fixtures/fit-norm)."""
import argparse
import json
from pathlib import Path
import time
import torch
from torch.utils.data import default_collate
from .config import PHYSICAL_MODES, Config, digest_json
from .data import WindowDataset, build_cache, create_synthetic, fit_normalization, read_manifest
from .encoder import MockTeacher, OfficialTeacher
from .engine import (evaluate, load_checkpoint, make_optimizer, save_checkpoint, seed_all,
                     train_microbatch)
from .model import ShakeWM
from .native import import_native, plan_splits


def make_teacher(args, config):
    """Construct the configured synthetic or official frozen image encoder."""
    if args.encoder == "mock":
        return MockTeacher(config.model.grid, config.model.feature_dim, args.device)
    if config.model.imu_mode in PHYSICAL_MODES and (config.model.grid, config.model.feature_dim) == (16, 1408):
        return OfficialTeacher(args.encoder_checkpoint, args.device, args.encoder_sha256, giant=True)
    if (config.model.grid, config.model.feature_dim) != (16, 768):
        raise ValueError("official teacher requires production 256x768 feature dimensions")
    return OfficialTeacher(args.encoder_checkpoint, args.device, args.encoder_sha256)


def parser():
    """Define CLI commands and the arguments shared by cache/train/eval."""
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fixtures", help="Create explicitly synthetic sensor fixtures")
    f.add_argument("--output", required=True)
    f.add_argument("--seconds", type=float, default=2.0)
    f.add_argument("--image-size", type=int, default=32)
    n = sub.add_parser("fit-norm")
    n.add_argument("--manifest", required=True); n.add_argument("--output", required=True)
    for name in ["plan-native-splits", "import-native"]:
        native = sub.add_parser(name)
        native.add_argument("--source", nargs="+", required=True)
        native.add_argument("--output", required=True)
        if name == "import-native":
            native.add_argument("--split-plan")
            native.add_argument("--camera", choices=["main", "wrist", "both"], default="main")
    for name in ["prepare-physics", "cache", "train", "eval"]:
        s = sub.add_parser(name)
        s.add_argument("--config", required=True)
        s.add_argument("--manifest", required=name in {"prepare-physics", "cache"})
        s.add_argument("--output", required=True)
        s.add_argument("--device", default="cpu")
        s.add_argument("--threads", type=int, default=2)
        s.add_argument("--encoder", choices=["official", "mock"], default="official")
        s.add_argument("--encoder-checkpoint")
        s.add_argument("--encoder-sha256")
        if name in {"train", "eval"}:
            s.add_argument("--ablation", choices=["hist_concat", "impulse", "physical_uniform", "full", "oracle"])
            s.add_argument("--cache", help="Frozen feature cache; omit for online encoding")
            s.add_argument("--normalization", help="Legacy single-camera normalization")
            s.add_argument("--allow-mock-for-contract-test", action="store_true",
                           help="Explicitly diagnostic only: permit mock features on real recordings")
        if name == "train":
            s.add_argument("--resume")
            s.add_argument("--visual-checkpoint", help="Initialize the physical model visual expert")
            s.add_argument("--stop-after", type=int, help="Stop early without changing the configured schedule")
        if name == "eval":
            s.add_argument("--checkpoint", required=True)
            s.add_argument("--split", choices=["train", "val", "test"], default="test")
            s.add_argument("--no-imu", action="store_true", help="Mask-at-test diagnostic; not independently trained RGB-only")
    return p


def main(argv=None):
    """Dispatch data-preparation commands or run cache, training, and evaluation.

    `argv=None` lets argparse read the process command line; tests and callers may
    pass an explicit argument list. Training samples windows, updates the predictor,
    and saves a resumable checkpoint plus JSONL metrics.
    """
    args = parser().parse_args(argv)
    if args.command == "plan-native-splits":
        plan = plan_splits(args.source)
        with Path(args.output).open("x") as f:
            f.write(json.dumps(plan, indent=2) + "\n")
        print(json.dumps({"actual_state_counts": plan["actual_state_counts"], "heldout_available": plan["heldout_available"]})); return
    if args.command == "import-native":
        manifest, report = import_native(args.source, args.output, args.split_plan, args.camera)
        print(json.dumps({"episodes": len(manifest["episodes"]), "heldout_available": report["heldout_available"],
                          "actual_state_counts": report["actual_state_counts"]})); return
    if args.command == "fixtures":
        print(create_synthetic(args.output, args.seconds, args.image_size)); return
    if args.command == "fit-norm":
        value = fit_normalization(args.manifest)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(value, indent=2) + "\n")
        print(json.dumps({"count": value["count"], "source": value["source"]})); return
    torch.set_num_threads(args.threads)
    config = Config.load(args.config)
    seed_all(config.train.seed)
    if getattr(args, "ablation", None):
        if config.model.imu_mode not in PHYSICAL_MODES:
            raise ValueError("--ablation requires a physical config")
        config.model.imu_mode = {"full": "physical", "physical_uniform": "physical"}.get(args.ablation, args.ablation)
        config.train.balanced_sampling = args.ablation in {"full", "oracle"}
    if config.model.imu_mode in PHYSICAL_MODES:
        from .physical_engine import run
        from .tubelets import prepare_cache
        if args.command == "prepare-physics":
            index = prepare_cache(args.manifest, args.output, make_teacher(args, config), config.data)
            print(json.dumps({"episodes": len(index["episodes"]), "teacher": index["teacher"]}))
            return
        if args.command == "cache" or not args.cache:
            raise ValueError("physical training/evaluation requires --cache from prepare-physics")
        return run(args, config)
    if args.command == "prepare-physics":
        raise ValueError("prepare-physics requires a dual-view physical config")
    if not args.manifest or (args.command != "cache" and not args.normalization):
        raise ValueError("legacy run requires --manifest and train/eval also require --normalization")
    if args.command == "cache":
        teacher = make_teacher(args, config)
        index = build_cache(args.manifest, args.output, config.data, teacher)
        print(json.dumps({"episodes": len(index["episodes"]), "teacher": index["teacher"]})); return
    # A cache carries its frozen-teacher contract; online mode constructs the teacher here.
    normalization = json.loads(Path(args.normalization).read_text())
    teacher = None if args.cache else make_teacher(args, config)
    split = "train" if args.command == "train" else args.split
    dataset = WindowDataset(args.manifest, split, config.data, normalization, args.cache, teacher)
    if not len(dataset):
        raise ValueError(f"no eligible {split} windows: {dataset.coverage}")
    if dataset.teacher["patches"] != config.model.grid ** 2 or dataset.teacher["feature_dim"] != config.model.feature_dim:
        raise ValueError("teacher/model feature contract mismatch")
    # This guard prevents diagnostic mock features from being mistaken for real V-JEPA inputs.
    mock_on_real = not dataset.manifest.get("synthetic", False) and dataset.teacher["kind"].startswith("SYNTHETIC")
    if mock_on_real and not args.allow_mock_for_contract_test:
        raise ValueError("mock features require a manifest explicitly marked synthetic")
    model = ShakeWM(config.model).to(args.device)
    manifest_hash = dataset.manifest_hash
    if args.command == "eval":
        saved = load_checkpoint(args.checkpoint, model, config, manifest_hash, dataset.teacher, device=args.device)
        if saved["normalization"] != normalization:
            raise ValueError("checkpoint normalization mismatch")
        report = evaluate(model, dataset, config, args.device, config.train.batch_size, args.no_imu)
        report.update(split=args.split, heldout=args.split != "train", mock_on_real_contract_test=mock_on_real)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k != "windows"}, allow_nan=False)); return

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "latest.pt").exists() and not args.resume:
        raise FileExistsError("run checkpoint exists; use --resume or another output directory")
    optimizer, scheduler = make_optimizer(model, config)
    generator = torch.Generator().manual_seed(config.train.seed + 1)
    step = 0
    if args.resume:
        saved = load_checkpoint(args.resume, model, config, manifest_hash, dataset.teacher,
                                optimizer, scheduler, generator, args.device)
        if saved["normalization"] != normalization:
            raise ValueError("checkpoint normalization mismatch")
        step = saved["global_step"]
    (output / "config.json").write_text(json.dumps(config.to_dict(), indent=2) + "\n")
    (output / "coverage.json").write_text(json.dumps(dataset.coverage, indent=2) + "\n")
    (output / "provenance.json").write_text(json.dumps({"teacher": dataset.teacher, "manifest_hash": manifest_hash,
        "synthetic": dataset.manifest.get("synthetic", False), "torch": str(torch.__version__),
        "mock_on_real_contract_test": mock_on_real,
        "device": args.device, "sampler": "uniform windows with replacement; RNG saved"}, indent=2) + "\n")
    finish = min(config.train.steps, args.stop_after) if args.stop_after else config.train.steps
    model.train()
    while step < finish:
        cuda = torch.device(args.device).type == "cuda"
        if cuda:
            torch.cuda.synchronize(args.device)
            torch.cuda.reset_peak_memory_stats(args.device)
        step_started = time.perf_counter()
        # Sample training-window indices uniformly with replacement using checkpointed RNG state.
        indices = torch.randint(len(dataset), (config.train.batch_size,), generator=generator).tolist()
        batch = default_collate([dataset[i] for i in indices])
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        metrics = train_microbatch(model, batch, config, args.device)
        # `norm` is the pre-clipping global gradient norm, recorded for diagnostics.
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip, error_if_nonfinite=True)
        optimizer.step(); scheduler.step(); step += 1
        if cuda:
            torch.cuda.synchronize(args.device)
        metrics.update(global_step=step, learning_rate=optimizer.param_groups[0]["lr"],
                       grad_norm=float(norm), seconds=time.perf_counter() - started,
                       data_seconds=started - step_started, total_step_seconds=time.perf_counter() - step_started)
        if cuda:
            metrics.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(args.device),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved(args.device))
        with (output / "train.jsonl").open("a") as f:
            f.write(json.dumps(metrics, allow_nan=False) + "\n")
        print(json.dumps(metrics, allow_nan=False), flush=True)
    save_checkpoint(output / "latest.pt", model, optimizer, scheduler, step, config, normalization,
                    dataset.teacher, manifest_hash, generator, args.device)


if __name__ == "__main__":
    main()
