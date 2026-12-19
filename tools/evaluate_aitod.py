"""Run the pinned AI-TOD evaluator against COCO bounding-box detections."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# The original evaluator is supplied separately. It imports the COCO mask API.
SOURCE_SHA256 = "2c3f84612f448dccf085c72f20711f5fb8dcac3022e8f24cdf04af283a24fa1e"


def load_evaluator(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Evaluator SHA-256 mismatch. Use the exact source file linked in README.md.")
    spec = importlib.util.spec_from_file_location("pycocotools._dadf_aitod", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The upstream accumulator still uses np.float. Keep this alias local.
    module.np = SimpleNamespace(**{**vars(np), "float": float})
    return module.COCOeval


def average(values):
    valid = values[values >= 0]
    return float(100 * valid.mean()) if valid.size else None


def evaluate(source, annotations, detections):
    from pycocotools.coco import COCO

    evaluator = load_evaluator(source)
    gt = COCO(str(annotations))
    gt.dataset.setdefault("info", {})
    rows = json.loads(detections.read_bytes())
    labels = set(gt.getCatIds())
    if any(row["category_id"] not in labels for row in rows):
        raise ValueError("Detection category IDs must match the annotation file")
    if rows:
        dt = gt.loadRes(rows)
    else:
        dt = COCO()
        dt.dataset = dict(images=gt.dataset["images"], categories=gt.dataset["categories"],
                          annotations=[])
        dt.createIndex()
    ev = evaluator(gt, dt, "bbox")
    if ev.params.maxDets != [1, 100, 1500]:
        raise ValueError("Unexpected AI-TOD detection limits")
    ev.evaluate()
    ev.accumulate()
    precision = ev.eval["precision"]
    recall = ev.eval["recall"]
    bands = {}
    for index, name in enumerate(ev.params.areaRngLbl):
        p = precision[:, :, :, index, -1]
        bands[name] = dict(AP=average(p), AP50=average(p[0]), AP75=average(p[5]),
                           AR=average(recall[:, :, index, -1]))
    return dict(units="percent", images=len(ev.params.imgIds), evaluator_sha256=SOURCE_SHA256,
                max_dets=ev.params.maxDets, bands=bands)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluator", type=Path, required=True, help="Pinned upstream cocoeval.py")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.resolve() in {
        p.resolve() for p in (args.evaluator, args.annotations, args.detections)
    }:
        parser.error("Choose an output path distinct from all inputs")
    result = evaluate(args.evaluator, args.annotations, args.detections)
    text = json.dumps(result, indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
