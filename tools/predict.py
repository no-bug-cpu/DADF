"""Collect two aligned views from a local end-to-end YOLO26 detector.

Each output image has an image_id and two lists, original and shifted.
Rows are [x1, y1, x2, y2, score, category_id] in original image pixels.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from types import ModuleType


VISDRONE_SHA256 = "1ed1df4dcae0cd089e10257636fa4c616e99b1e757e7a906f96dad95c591f8ad"


def image_index(root, annotations):
    """Use only image metadata and category IDs from a COCO file."""
    if annotations is None:
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
        images = [
            {"id": p.stem, "file_name": p.name}
            for p in root.iterdir() if p.is_file() and p.suffix.lower() in extensions
        ]
        categories = []
    else:
        with annotations.open(encoding="utf-8-sig") as stream:
            data = json.load(stream)
        images = data["images"]
        categories = [c["id"] for c in data.get("categories", [])]
    if not images:
        raise ValueError("No images found")
    if any(type(im["id"]) not in (int, str) for im in images):
        raise ValueError("Image IDs must be integers or strings")
    if len({im["id"] for im in images}) != len(images):
        raise ValueError("Image IDs or file stems must be unique")
    if len({im["file_name"] for im in images}) != len(images):
        raise ValueError("Duplicate image file names")
    if any(type(c) is not int or c < 0 for c in categories) or len(set(categories)) != len(categories):
        raise ValueError("Category IDs must be unique nonnegative integers")
    return sorted(images, key=lambda im: im["file_name"]), sorted(categories)


def prepare(path, metadata, profile):
    """Return the padded RGB image and the inverse transform parameters."""
    import cv2
    import numpy as np

    # Reading the bytes first also supports non-ASCII file names on Windows.
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    h, w = image.shape[:2]
    if (h, w) != (metadata.get("height", h), metadata.get("width", w)):
        raise ValueError(f"Image dimensions disagree with annotations for {path}")

    if profile == "aitod":
        if w != 800 or h > 800:
            raise ValueError(f"AI-TOD requires width 800 and height <= 800 for {path}")
        # Native pixels, with any missing rows padded at the bottom.
        out_h = out_w = 800
        rh, rw, top, left = h, w, 0, 0
    else:
        # VisDrone validation uses rectangular batches of one and half a stride
        # of extra padding before rounding the canvas up to a multiple of 32.
        scale = 1280 / max(h, w)
        rh, rw = (min(1280, math.ceil(n * scale)) for n in (h, w))
        if scale != 1:
            image = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_LINEAR)
        ratio = h / w
        out_h, out_w = (32 * math.ceil(40 * min(1, r) + 0.5) for r in (ratio, 1 / ratio))
        top, left = (out_h - rh) // 2, (out_w - rw) // 2

    padded = cv2.copyMakeBorder(
        image, top, out_h - rh - top, left, out_w - rw - left,
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    # The reference scale_boxes call uses the rounded height gain on both axes.
    return cv2.cvtColor(padded, cv2.COLOR_BGR2RGB), (h, w, rh / h, left, top)


def shift_view(batch):
    """Translate the detector input two pixels right and down without wrapping."""
    import torch

    shifted = torch.full_like(batch, 114 / 255)
    shifted[:, :, 2:, 2:] = batch[:, :, :-2, :-2]
    return shifted


def decode(predictions, transform, offset, category_ids):
    """Undo translation before removing padding, rescaling and clipping."""
    import torch

    h, w, gain, left, top = transform
    boxes = predictions[predictions[:, 4] > 0.001]
    boxes[:, :4] -= offset
    boxes[:, [0, 2]] -= left
    boxes[:, [1, 3]] -= top
    boxes[:, :4] /= gain
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, h)
    # Retain degenerate detections and their ranks, as in the transfer evaluation.
    boxes[:, 2:4] = torch.maximum(boxes[:, :2], boxes[:, 2:4])
    rows = boxes.tolist()
    for row in rows:
        label = int(row[5])
        if label != row[5] or not 0 <= label < len(category_ids):
            raise ValueError(f"Unexpected detector class {row[5]}")
        row[5] = category_ids[label]
    return rows


def load_detector(weights, profile):
    """Load a trusted checkpoint, including the original VisDrone training wrapper."""
    from ultralytics.nn.tasks import DetectionModel, load_checkpoint

    # Only this exact checkpoint used a subclass that overrode init_criterion
    # alone. Its inference graph is the standard DetectionModel graph.
    if (profile == "visdrone" and "methods" not in sys.modules
            and hashlib.sha256(weights.read_bytes()).hexdigest() == VISDRONE_SHA256):
        wrapper = ModuleType("methods")
        wrapper.MethodDetectionModel = DetectionModel
        sys.modules["methods"] = wrapper
        try:
            return load_checkpoint(weights, device="cpu", fuse=False)[0]
        finally:
            del sys.modules["methods"]
    return load_checkpoint(weights, device="cpu", fuse=False)[0]


def collect(args, images, categories):
    import cv2
    import numpy as np
    import torch

    batch_size, cap = (4, 1500) if args.profile == "aitod" else (1, 500)
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = args.profile == "aitod"

    model = load_detector(args.weights, args.profile)
    if not getattr(model, "end2end", False) or model.task != "detect":
        raise ValueError("Expected an end-to-end YOLO detection checkpoint")
    # Fuse before converting to channels-last for versions that view convolution
    # weights as contiguous matrices when folding batch normalization.
    model = model.eval().float().to(memory_format=torch.contiguous_format)
    head = model.model[-1]
    category_ids = args.category_ids or categories or list(range(head.nc))
    if len(category_ids) != head.nc or len(set(category_ids)) != head.nc or min(category_ids) < 0:
        raise ValueError(f"Expected {head.nc} distinct nonnegative IDs in detector class order")
    if categories and not set(category_ids).issubset(categories):
        raise ValueError("Unknown category ID in --category-ids")
    head.max_det = cap
    head.fuse()
    model = model.fuse(verbose=False).to(args.device, memory_format=torch.channels_last)

    def forward(x):
        # The one-to-one head already returns ranked detections. No NMS.
        with torch.inference_mode():
            y = model(x)[0].cpu()
        if y.shape != (len(x), cap, 6) or not torch.isfinite(y).all():
            raise ValueError(f"Expected finite detector output of shape ({len(x)}, {cap}, 6)")
        if (y[:, :, 4] < 0).any() or (y[:, :, 4] > 1).any():
            raise ValueError("Detector scores must be in [0, 1]")
        if (y[:, 1:, 4] > y[:, :-1, 4]).any():
            raise ValueError("Detections must be in descending score order")
        return y

    for start in range(0, len(images), batch_size):
        group = images[start:start + batch_size]
        frames = [prepare(args.images / im["file_name"], im, args.profile) for im in group]
        rgb, transforms = zip(*frames)
        pixels = np.stack(rgb)
        batch = torch.frombuffer(pixels, dtype=torch.uint8).reshape(pixels.shape)
        batch = batch.permute(0, 3, 1, 2).float().div_(255)
        batch = batch.to(args.device, memory_format=torch.channels_last)
        original = forward(batch)
        shifted = forward(shift_view(batch))
        for im, transform, a, b in zip(group, transforms, original, shifted):
            yield {
                "image_id": im["id"],
                "original": decode(a, transform, 0, category_ids),
                "shifted": decode(b, transform, 2, category_ids),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("aitod", "visdrone"), required=True,
                        help="AI-TOD-v2 (800, cap 1500) or VisDrone (1280 rectangular, cap 500)")
    parser.add_argument("--weights", type=Path, required=True, help="Trusted local detector .pt file")
    parser.add_argument("--images", type=Path, required=True, help="Root directory of the input images")
    parser.add_argument("--annotations", type=Path,
                        help="COCO JSON with images and categories. Otherwise use file stems as IDs")
    parser.add_argument("--category-ids", type=int, nargs="+", metavar="ID",
                        help="IDs in model class order. Defaults to sorted COCO IDs or zero-based classes")
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu (default) or cuda:0")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON file")
    args = parser.parse_args()
    if not args.weights.is_file() or args.weights.suffix.lower() != ".pt":
        parser.error("--weights must be an existing local .pt file")
    if not args.images.is_dir():
        parser.error("--images must be a directory")
    if args.output.suffix.lower() != ".json" or (
        args.annotations and args.output.resolve() == args.annotations.resolve()
    ):
        parser.error("--output must be a JSON file separate from --annotations")

    images, categories = image_index(args.images, args.annotations)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Stream large splits and publish the file only after both views succeed.
    with tempfile.TemporaryDirectory(dir=args.output.parent.resolve()) as tmp:
        os.environ.update(YOLO_CONFIG_DIR=tmp, YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
        pending = Path(tmp) / "views.json"
        with pending.open("w", encoding="utf-8") as stream:
            stream.write("[\n")
            for index, item in enumerate(collect(args, images, categories)):
                if index:
                    stream.write(",\n")
                stream.write(json.dumps(item, allow_nan=False, separators=(",", ":")))
                if (index + 1) % 256 == 0:
                    print(f"Processed {index + 1}/{len(images)} images", file=sys.stderr)
            stream.write("\n]\n")
        pending.replace(args.output)
    print(f"Wrote {len(images)} image pairs to {args.output}")


if __name__ == "__main__":
    main()
