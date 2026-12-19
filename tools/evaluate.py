"""Evaluate COCO bounding boxes and optionally audit close pairs at a fixed FP budget.

Both JSON inputs use [left, top, width, height] in the same pixel coordinates.
The annotations object contains images, categories and annotations. The detections
array contains image_id, category_id, bbox and score. IDs must match exactly.
Clipped detections with zero width or height retain their rank as false positives.

The NumPy evaluator reports all-area COCO-style percentages. Paper comparisons
on AI-TOD-v2 require the authors' evaluator with maxDets [1, 100, 1500].
VisDrone uses its own ignored regions, VOC integration and category weights.
Neither official evaluation is implemented here.

For --pairs, provide detections after the intended confidence filter. Pair
members have the same class, area < 64 px^2 and center distance <= 8 px.
They share a stride-8 cell at some but not all of offsets (0,0), (4,0), (0,4)
and (4,4). Each object can contribute to several pairs. Use the annotation
area when present, otherwise the box area. Omit ignored and crowd GT. Matching
uses all valid objects, in descending score order, at same-class IoU >= 0.50.
At a budget of B false positives per image on N images, retain scores strictly
above the (B*N + 1)-th highest false score, including no ties at that cutoff.
If the budget is never exceeded, retain everything. The pair rate is 100 times
the fraction of eligible pairs with two distinct matches above the cutoff.
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np


IOU = np.linspace(0.50, 0.95, 10)
RECALL = np.linspace(0, 1, 101)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _index(rows, name):
    result = {}
    types = (int, str) if name == "images" else (int,)
    for row in rows:
        key = row.get("id")
        if type(key) not in types or key in result:
            raise ValueError(f"{name} contain an invalid or duplicate ID")
        result[key] = row
    if not result:
        raise ValueError(f"{name} must be nonempty")
    return result


def _group(rows, images, categories, detections=False):
    """Keep the original order within each image for reproducible score ties."""
    grouped = defaultdict(list)
    for i, row in enumerate(rows):
        label = ("detection" if detections else "annotation") + f" {i}"
        for field, valid in (("image_id", images), ("category_id", categories)):
            if type(row.get(field)) not in (int, str) or row[field] not in valid:
                raise ValueError(f"{label} has an unknown {field}")
        box = row.get("bbox")
        if (not isinstance(box, list) or len(box) != 4 or not all(map(_number, box))
                or min(box[2:]) < 0 or (not detections and min(box[2:]) == 0)):
            raise ValueError(f"{label} has invalid xywh bbox dimensions")
        if detections:
            if not _number(row.get("score")):
                raise ValueError(f"{label} requires a finite score")
        elif "area" in row and (not _number(row["area"]) or row["area"] <= 0):
            raise ValueError(f"{label} requires a positive area")
        grouped[row["image_id"]].append(row)
    return grouped


def _corners(rows, dtype=np.float64):
    boxes = np.asarray([r["bbox"] for r in rows], dtype=dtype).reshape(-1, 4)
    boxes[:, 2:] += boxes[:, :2]
    return boxes


def _overlaps(pred, gt, crowd=None):
    """Use intersection over detection area for crowd regions."""
    size = np.minimum(pred[:, None, 2:], gt[:, 2:]) - np.maximum(pred[:, None, :2], gt[:, :2])
    inter = np.maximum(0, size).prod(axis=2)
    area = (pred[:, 2:] - pred[:, :2]).prod(axis=1)[:, None]
    denom = area + (gt[:, 2:] - gt[:, :2]).prod(axis=1) - inter
    if crowd is not None:
        denom[:, crowd] = area
    return np.divide(inter, denom, out=np.zeros_like(inter), where=denom > 0)


def _coco_matches(labels, predictions):
    """Match one image/category. Flags are TP (+1), FP (0), or ignored (-1)."""
    scores = np.asarray([r["score"] for r in predictions], dtype=float)
    flags = np.zeros((len(scores), len(IOU)), dtype=np.int8)
    crowd = np.array([bool(r.get("iscrowd")) for r in labels], dtype=bool)
    ignored = crowd | np.array([bool(r.get("ignore")) for r in labels], dtype=bool)
    if len(labels) and len(scores):
        overlap = _overlaps(_corners(predictions), _corners(labels), crowd)
        used = np.zeros((len(labels), len(IOU)), dtype=bool)
        for i in np.flatnonzero(overlap.max(axis=1) >= IOU[0]):
            # Regular GT precede ignored GT. COCO resolves equal overlaps to
            # the last eligible GT. Each IoU threshold has its own assignments.
            candidates = np.flatnonzero(overlap[i] >= IOU[0])
            order = np.lexsort((-candidates, -overlap[i, candidates], ignored[candidates]))
            for j in candidates[order]:
                take = (flags[i] == 0) & ~used[j] & (IOU <= overlap[i, j])
                flags[i, take] = -1 if ignored[j] else 1
                if not crowd[j]:
                    used[j, take] = True
    return int((~ignored).sum()), scores, flags


def _category_metrics(entries):
    total = sum(n for n, _, _ in entries)
    if not total:
        return None
    order = np.argsort(-np.concatenate([s for _, s, _ in entries]), kind="stable")
    flags = np.concatenate([f for _, _, f in entries])[order]
    precision = np.zeros((len(IOU), len(RECALL)))
    recall = np.zeros(len(IOU))
    for t, column in enumerate(flags.T):
        if not len(column):
            break
        tp = np.cumsum(column == 1)
        fp = np.cumsum(column == 0)
        curve = tp / np.maximum(tp + fp, 1)
        envelope = np.maximum.accumulate(curve[::-1])[::-1]
        sample = np.searchsorted(tp / total, RECALL)
        valid = sample < len(curve)
        precision[t, valid] = envelope[sample[valid]]
        recall[t] = tp[-1] / total
    return [precision.mean(), precision[0].mean(), precision[5].mean(), recall.mean()]


def _neighbors(boxes, area, image, margin):
    """Enumerate all same-category pairs whose stride-8 cell relation changes.

    Boxes are already grouped by category. The AI-TOD convention uses the
    shorter side for the upper margin on both axes. Set margin=0 to disable
    that filter when working with other input canvases.
    """
    eligible = area < 64
    if margin:
        limit = min(image["height"], image["width"]) - margin
        eligible &= (boxes[:, :2] >= margin).all(1) & (boxes[:, 2:] <= limit).all(1)
    centers = ((boxes[:, :2] + boxes[:, 2:]) / 2).astype(float)
    ids = np.flatnonzero(eligible)
    ids = ids[np.argsort(centers[ids, 0])]
    # A pair must share a cell at one phase and separate at another.
    offsets = np.array([[0, 0], [4, 0], [0, 4], [4, 4]])
    cells = (centers[:, None, :] + offsets) // 8
    x = centers[ids, 0]
    for k, a in enumerate(ids):
        stop = np.searchsorted(x, x[k] + 8, side="right")
        for b in ids[k + 1:stop]:
            delta = centers[a] - centers[b]
            if delta @ delta <= 64:
                same = (cells[a] == cells[b]).all(axis=1)
                if same.any() and not same.all():
                    yield a, b


def _pair_scores(labels, predictions, image, margin):
    """Independent audit. Drop ignored GT and prefer the first GT on IoU ties."""
    labels = [r for r in labels if not r.get("ignore") and not r.get("iscrowd")]
    boxes = _corners(labels, np.float32)
    area = np.array([r.get("area", r["bbox"][2] * r["bbox"][3]) for r in labels],
                    dtype=np.float32)
    scores = np.asarray([r["score"] for r in predictions], dtype=float)
    hits = np.full(len(labels), -np.inf)
    matched = np.zeros(len(scores), dtype=bool)
    overlap = _overlaps(_corners(predictions), boxes.astype(float))
    candidates = (overlap >= 0.5).any(axis=1)
    for i in np.flatnonzero(candidates):
        eligible = np.flatnonzero((overlap[i] >= 0.5) & ~np.isfinite(hits))
        if len(eligible):
            j = eligible[np.argmax(overlap[i, eligible])]
            hits[j] = scores[i]
            matched[i] = True
    pairs = [min(hits[a], hits[b]) for a, b in _neighbors(boxes, area, image, margin)]
    return hits, scores[~matched], scores[candidates & ~matched], np.asarray(pairs)


def _audit(entries, images, max_dets, budget, margin):
    hits, fp, duplicates, pairs = (
        np.concatenate(parts) for parts in zip(*entries)
    ) if entries else (np.empty(0),) * 4
    cap = images * budget
    cutoff = float(-np.partition(-fp, cap)[cap]) if len(fp) > cap else -np.inf
    count = int((fp > cutoff).sum())
    detected = int((pairs > cutoff).sum())
    return {
        "max_dets_per_image": max_dets, "margin": margin, "fp_budget_per_image": budget,
        "strict_score_cutoff": cutoff if math.isfinite(cutoff) else None,
        "false_positives": count, "fp_per_image": count / images,
        "duplicate_false_positives": int((duplicates > cutoff).sum()),
        "ground_truths": len(hits), "R50": float(100 * (hits > cutoff).mean()) if len(hits) else None,
        "eligible_pairs": len(pairs), "detected_pairs": detected,
        "pair_rate": 100 * detected / len(pairs) if len(pairs) else None,
    }


def evaluate(annotations, detections, max_dets=100, pairs=False, fp_per_image=5, margin=32):
    """Return JSON-ready metrics. Undefined rates are represented by None."""
    if max_dets <= 0 or fp_per_image < 0 or margin < 0:
        raise ValueError("max_dets must be positive and budget and margin nonnegative")
    if not isinstance(annotations, dict) or not isinstance(detections, list):
        raise ValueError("expected a COCO annotations object and a list of detections")
    images = _index(annotations["images"], "images")
    categories = _index(annotations["categories"], "categories")
    gt = _group(annotations["annotations"], images, categories)
    dt = _group(detections, images, categories, detections=True)
    records = defaultdict(list)
    audit = []
    for image_id in sorted(images, key=lambda key: (isinstance(key, str), key)):
        image = images[image_id]
        if pairs and margin and any(not _number(image.get(d)) or image[d] <= 0
                                    for d in ("height", "width")):
            raise ValueError("the pair margin requires positive image width and height")
        labels, predictions, limited = defaultdict(list), defaultdict(list), defaultdict(list)
        for row in gt[image_id]:
            labels[row["category_id"]].append(row)
        ranked = sorted(dt[image_id], key=lambda r: -r["score"])
        for rank, row in enumerate(ranked):
            category = row["category_id"]
            predictions[category].append(row)
            if pairs and rank < max_dets:
                limited[category].append(row)
        for c in labels.keys() | predictions.keys():
            records[c].append(_coco_matches(labels[c], predictions[c][:max_dets]))
            if pairs:
                audit.append(_pair_scores(labels[c], limited[c], image, margin))
    values = [_category_metrics(entries) for entries in records.values()]
    values = [row for row in values if row is not None]
    metrics = (100 * np.mean(values, axis=0)).tolist() if values else [None] * 4
    result = {
        "protocol": "COCO-style bbox, all areas, 101 recall points, IoU 0.50:0.05:0.95",
        "units": "percent", "images": len(images), "evaluated_categories": len(values),
        "max_dets_per_image_per_category": max_dets,
        **dict(zip(("AP", "AP50", "AP75", "AR"), metrics)),
    }
    if pairs:
        result["pairs"] = _audit(audit, len(images), max_dets, fp_per_image, margin)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotations", type=Path, required=True, help="COCO instance JSON")
    parser.add_argument("--detections", type=Path, required=True, help="COCO bbox result JSON")
    parser.add_argument("--output", type=Path, help="also write the JSON report to this file")
    parser.add_argument("--max-dets", type=int, default=100,
                        help="per image and category for AP/AR, per image for pairs (default 100)")
    parser.add_argument("--pairs", action="store_true", help="enable the close-pair diagnostic")
    parser.add_argument("--fp-per-image", type=int, default=5, help="average FP budget for pairs (default 5)")
    parser.add_argument("--margin", type=int, default=32,
                        help="pair margin in pixels on both axes of the shorter side (0 disables)")
    args = parser.parse_args()
    try:
        if args.output and args.output.resolve() in {args.annotations.resolve(), args.detections.resolve()}:
            parser.error("the report must have a different path from both inputs")
        report = evaluate(json.loads(args.annotations.read_bytes()), json.loads(args.detections.read_bytes()),
                          args.max_dets, args.pairs, args.fp_per_image, args.margin)
        text = json.dumps(report, indent=2, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
