"""Train the AI-TOD-v2 YOLO26s-P2 detector used for DADF inference."""

import argparse
import csv
import gc
import hashlib
import json
import os
import shutil
import tempfile
from copy import deepcopy
from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
MODEL = CONFIGS / "yolo26s-p2.yaml"
OFFICIAL_SHA256 = "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b"


def initialize(source, options):
    """Transfer the common PAN and both sets of detection towers by stride."""
    import torch
    import yaml
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils import ROOT
    from ultralytics.utils.torch_utils import init_seeds

    patch = yaml.safe_load(MODEL.read_text(encoding="utf-8"))
    base = yaml.safe_load((ROOT / patch["base"]).read_text(encoding="utf-8"))
    if any(source.yaml[key] != base[key] for key in ("backbone", "head")):
        raise ValueError("The installed YOLO26 topology differs from the official checkpoint")
    base.update(scale=patch["scale"], nc=patch["nc"])
    cfg = deepcopy(base)
    cfg["head"][-1:] = patch["replacement"]
    seed = options["seed"]
    init_seeds(seed, deterministic=options["deterministic"])
    model = DetectionModel(cfg, verbose=False)
    model.end2end = True
    old, head = source.model[-1], model.model[-1]
    head.max_det = options["max_det"]
    if (len(source.model), old.nc, old.stride.tolist()) != (24, 80, [8, 16, 32]):
        raise ValueError("Expected the official three-level COCO YOLO26s model")
    if (len(model.model), head.nc, head.stride.tolist(), head.f) != (27, 8, [4, 8, 16, 32], [25, 16, 19, 22]):
        raise ValueError("Unexpected P2 graph. Check the Ultralytics version and model patch.")

    # Match the random eight-class logits of the three-level control model.
    # Constructing this reference must leave the P2 model's RNG stream intact.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        reference = DetectionModel(base, verbose=False).state_dict()

    state = model.state_dict()
    mapping, logits = {}, {}
    for key, tensor in source.float().state_dict().items():
        dest = key
        if key.startswith("model.23."):
            _, _, branch, level, suffix = key.split(".", 4)
            stride = old.stride[int(level)].item()
            index = head.stride.tolist().index(stride)
            dest = f"model.26.{branch}.{index}.{suffix}"
            if branch.endswith("cv3") and suffix in {"2.weight", "2.bias"}:
                logits[dest] = reference[key]
                continue
        if dest not in state or state[dest].shape != tensor.shape:
            raise ValueError(f"Incompatible shared tensor {key} -> {dest}")
        mapping[dest] = key
        state[dest] = tensor
    state.update(logits)
    model.load_state_dict(state, strict=True)

    fresh = {"fusion": 0, "p2": 0, "p3_to_p5_class_outputs": 0}
    total = copied = 0
    for name, value in model.named_parameters():
        total += value.numel()
        if name in mapping:
            copied += value.numel()
        elif name in logits:
            fresh["p3_to_p5_class_outputs"] += value.numel()
        elif name.startswith("model.25."):
            fresh["fusion"] += value.numel()
        elif name.startswith("model.26.") and name.split(".")[3] == "0":
            fresh["p2"] += value.numel()
        else:
            raise ValueError(f"Unaccounted parameter {name}")
    if (copied, total) != (9_947_864, 10_224_416):
        raise RuntimeError(f"Unexpected parameter transfer {copied}/{total}")

    report = {
        "source": "Official YOLO26s COCO",
        "source_sha256": OFFICIAL_SHA256,
        "seed": seed,
        "strides": head.stride.tolist(),
        "transferred_tensors": len(mapping),
        "transferred_parameters": copied,
        "total_parameters": total,
        "parameter_transfer_fraction": copied / total,
        "fresh_counts": fresh,
        "fresh_policy": (
            "P2 and fusion use the model constructor and Detect bias initialization. "
            "P3-P5 class outputs use a fresh eight-class YOLO26s at the same seed. "
            "COCO logits are excluded from both detection branches."
        ),
    }
    print(f"Partial initialization: {copied:,}/{total:,} parameters ({copied / total:.4%})")
    print(json.dumps(report, indent=2))
    return model, dict(report, tensor_mapping=mapping)


def train(args, recipe):
    from ultralytics.models.yolo.detect.train import DetectionTrainer

    first, second = recipe["schedule"]
    options = recipe["train"]
    if first["start"] != 1 or first["end"] + 1 != second["start"] or second["end"] != options["epochs"]:
        raise ValueError("The two stages must cover every epoch exactly once")

    class P2Trainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            if self.data["nc"] != len(recipe["names"]) or any(
                self.data["names"][i] != name for i, name in enumerate(recipe["names"])
            ):
                raise ValueError(f"Expected AI-TOD-v2 category order {recipe['names']}")
            if self.resume:
                model = super().get_model(cfg, weights=None, verbose=verbose)
                model.load_state_dict(weights.float().state_dict(), strict=True)
                model.end2end = True
                model.model[-1].max_det = options["max_det"]
                return model
            model, report = initialize(weights, options)
            report.update(batch_schedule=recipe["schedule"], validation_batch=recipe["validation_batch"])
            (self.save_dir / "transfer.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            return model

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode == "val":
                batch_size = recipe["validation_batch"]
            elif batch_size != (second if self.resume else first)["batch"]:
                raise RuntimeError("Unexpected training batch size. Check GPU memory.")
            return super().get_dataloader(dataset_path, batch_size, rank, mode)

        def resume_training(self, ckpt):
            super().resume_training(ckpt)
            if self.resume and (
                self.start_epoch != first["end"]
                or not self.optimizer.state
                or self.ema.updates != ckpt["updates"]
                or self.best_fitness != ckpt["best_fitness"]
                or self.scaler.state_dict() != ckpt["scaler"]
            ):
                raise RuntimeError("Failed to restore the first stage training state")

        def final_eval(self):
            # Ultralytics strips optimizer state here. Defer until the last epoch.
            if self.resume:
                super().final_eval()

    def stop_at_switch(trainer):
        if trainer.epoch + 1 == first["end"]:
            trainer.stop = True

    def continue_timer(trainer):
        # Keep elapsed seconds cumulative in the shared results.csv.
        with trainer.csv.open(encoding="utf-8") as stream:
            trainer.train_time_start -= float(list(csv.DictReader(stream))[-1]["time"])

    common = dict(data=str(args.data.resolve()), device=args.device)
    trainer = P2Trainer(overrides=dict(
        options, **common, model=str(MODEL), pretrained=str(args.weights), batch=first["batch"],
        project=str(args.project.resolve()), name=args.name,
    ))
    trainer.add_callback("on_fit_epoch_end", stop_at_switch)
    trainer.train()

    # Keep the transition checkpoint separate from the new last.pt.
    run = trainer.save_dir
    checkpoint = run / "weights" / f"after-epoch{first['end']}.pt"
    shutil.copyfile(trainer.last, checkpoint)
    del trainer
    gc.collect()
    resumed = P2Trainer(overrides=dict(
        **common, model=str(checkpoint), resume=str(checkpoint), batch=second["batch"], save_dir=str(run),
    ))
    resumed.add_callback("on_train_start", continue_timer)
    resumed.train()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Local official yolo26s.pt")
    parser.add_argument("--data", type=Path, help="AI-TOD-v2 YOLO dataset YAML")
    parser.add_argument("--device", default="0", help="Single GPU index or cpu")
    parser.add_argument("--project", type=Path, default=Path("runs"))
    parser.add_argument("--name", default="aitod-p2")
    parser.add_argument("--check-init", action="store_true", help="Verify initialization on CPU and exit")
    args = parser.parse_args()
    if not args.check_init and (args.data is None or not args.data.is_file()):
        parser.error("Training requires --data with a local dataset YAML")
    if "," in args.device:
        parser.error("Use one device for the two-stage training schedule")
    args.weights = args.weights.expanduser().resolve()
    if not args.weights.is_file() or args.weights.suffix != ".pt":
        parser.error("Provide a local official yolo26s.pt file")
    digest = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    if digest != OFFICIAL_SHA256:
        parser.error(f"YOLO26s SHA-256 mismatch. Expected {OFFICIAL_SHA256}, got {digest}")

    import yaml

    recipe = yaml.safe_load((CONFIGS / "train.yaml").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(YOLO_CONFIG_DIR=tmp, YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
        if args.check_init:
            from ultralytics.nn.tasks import load_checkpoint

            source, _ = load_checkpoint(str(args.weights), device="cpu")
            initialize(source, recipe["train"])
        else:
            train(args, recipe)


if __name__ == "__main__":
    main()
