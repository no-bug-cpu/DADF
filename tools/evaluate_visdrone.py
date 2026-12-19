"""VisDrone challenge scoring, following the pinned official MATLAB functions.

The official calcAccuracy repeats each category once per image containing it.
This implementation reports both that aggregation and category-macro AP.
"""
import json
from pathlib import Path

import numpy as np

THRESHOLDS = np.asarray([float(f'{.5 + .05*i:.2f}') for i in range(10)])
MAX_DETS = (1, 10, 100, 500)


def drop_ignored_regions(gt, detections, height, width):
    gt = np.asarray(gt, dtype=np.float64).reshape(-1, 8)
    detections = np.asarray(detections, dtype=np.float64).reshape(-1, 6)
    foreground = gt[gt[:, 5] != 0].copy()
    regions = np.maximum(1, gt[gt[:, 5] == 0, :4])
    if not len(regions):
        return foreground, detections.copy()
    if not np.equal(regions, np.floor(regions)).all():
        raise ValueError("Expected integer ignore regions")
    mask = np.zeros((height, width), dtype=np.int64)
    for x, y, w, h in regions.astype(np.int64):
        # Original MATLAB rectangles include both endpoints, and use 1-based indices.
        mask[y-1:min(height, y+h), x-1:min(width, x+w)] = 1
    integral = mask.cumsum(axis=0).cumsum(axis=1)

    def keep(boxes):
        if not len(boxes):
            return np.zeros(0, dtype=bool)
        # MATLAB round ties away from zero, unlike np.round.
        values = boxes[:, :4]
        positions = np.maximum(1, np.sign(values)*np.floor(np.abs(values)+.5)).astype(np.int64)
        x = np.clip(positions[:, 0], 1, width)
        y = np.clip(positions[:, 1], 1, height)
        w, h = positions[:, 2], positions[:, 3]
        right = np.minimum(width, x+w)
        bottom = np.clip(y+h, 1, height)
        area = (integral[y-1, x-1] + integral[bottom-1, right-1]
                - integral[y-1, right-1] - integral[bottom-1, x-1])
        return area/(h*w) < .5
    return foreground[keep(foreground)], detections[keep(detections)]


def overlaps(detections, gt, ignored):
    a, b = detections[:, :4], gt[:, :4]
    end_a, end_b = a[:, :2]+a[:, 2:], b[:, :2]+b[:, 2:]
    wh = np.maximum(np.minimum(end_a[:, None], end_b[None]) - np.maximum(a[:, None, :2], b[None, :, :2]), 0)
    intersection = wh.prod(2)
    area_a, area_b = a[:, 2:].prod(1), b[:, 2:].prod(1)
    denominator = area_a[:, None]+area_b[None]-intersection
    denominator[:, ignored] = np.broadcast_to(area_a[:, None], denominator.shape)[:, ignored]
    return np.divide(intersection, denominator, out=np.zeros_like(intersection), where=intersection > 0)


def match_flags(gt, detections, threshold):
    """Equivalent greedy matches to evalRes. Ties select the last eligible regular GT."""
    gt = np.asarray(gt, dtype=np.float64).reshape(-1, 5)
    detections = np.asarray(detections, dtype=np.float64).reshape(-1, 5)
    gt = gt[np.argsort(gt[:, 4], kind='stable')].copy()
    detections = detections[np.argsort(-detections[:, 4], kind='stable')].copy()
    ignored = gt[:, 4] == 1
    quality = overlaps(detections, gt, ignored)
    used = np.zeros(len(gt), dtype=bool)
    flags = np.zeros(len(detections), dtype=np.int64)
    for index, row in enumerate(quality):
        eligible = (~ignored) & (~used) & (row >= threshold)
        if eligible.any():
            best = row[eligible].max()
            selected = np.flatnonzero(eligible & (row == best))[-1]
            used[selected] = True
            flags[index] = 1
        elif np.any(ignored & (row >= threshold)):
            flags[index] = -1
    gt[:, 4] = np.where(ignored, -1, used.astype(int))
    return gt, np.column_stack((detections, flags))


def voc_ap(recall, precision):
    recall = np.r_[0., recall, 1.]
    precision = np.r_[0., precision, 0.]
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    positions = np.flatnonzero(recall[1:] != recall[:-1])+1
    return float(np.sum((recall[positions]-recall[positions-1])*precision[positions]))


def prepare_arrays(ground_truths, detections, dimensions):
    prepared_gt, prepared_dt = [], []
    for gt, dt, (height, width) in zip(ground_truths, detections, dimensions, strict=True):
        gt, dt = drop_ignored_regions(gt, dt, int(height), int(width))
        if not np.isin(gt[:, 4], [0, 1]).all():
            raise ValueError("Expected VisDrone label flags of 0 or 1")
        gt[:, 4] = 1-gt[:, 4]
        dt = dt[np.argsort(-dt[:, 4], kind='stable')]
        prepared_gt.append(gt)
        prepared_dt.append(dt)
    return prepared_gt, prepared_dt


def evaluate_prepared(ground_truths, detections):
    assert len(ground_truths) == len(detections) > 0
    ap = np.zeros((10, 10), dtype=np.float64)
    ar = np.zeros((10, 10, 4), dtype=np.float64)
    frequencies = np.zeros(10, dtype=np.int64)
    gt_counts = np.zeros(10, dtype=np.int64)
    for category in range(1, 11):
        entries = []
        for gt, dt in zip(ground_truths, detections):
            current_gt = gt[gt[:, 5] == category, :5]
            frequencies[category-1] += len(current_gt) > 0
            gt_counts[category-1] += len(current_gt)
            # Cap all categories together, before filtering the current category.
            dt = dt[:500]
            ranks = np.flatnonzero(dt[:, 5] == category)
            entries.append((current_gt, dt[ranks, :5], ranks))
        denominator = max(1, gt_counts[category-1])
        for t, threshold in enumerate(THRESHOLDS):
            scores, flags, ranks = [], [], []
            for gt, dt, rank in entries:
                _, matched = match_flags(gt, dt, threshold)
                scores.extend(matched[:, 4])
                flags.extend(matched[:, 5])
                ranks.extend(rank)
            scores, flags, ranks = map(np.asarray, (scores, flags, ranks))
            order = np.argsort(-scores, kind='stable')
            sorted_flags = flags[order]
            tp = np.cumsum(sorted_flags == 1)
            fp = np.cumsum(sorted_flags == 0)
            recall = tp/denominator
            precision = tp/np.maximum(1, tp+fp)
            ap[category-1, t] = voc_ap(recall, precision)*100
            # Prefix matches are unchanged when lower-ranked detections are absent.
            for m, maximum in enumerate(MAX_DETS):
                ar[category-1, t, m] = np.sum((flags == 1) & (ranks < maximum))/denominator*100
    available = frequencies > 0
    if not available.any():
        raise ValueError("No evaluable categories")
    def summary(weights):
        return dict(AP=float(np.average(ap[available].mean(1), weights=weights)),
            AP50=float(np.average(ap[available, 0], weights=weights)),
            AP75=float(np.average(ap[available, 5], weights=weights)),
            **{f'AR{maximum}': float(np.average(ar[available, :, m].mean(1), weights=weights))
               for m, maximum in enumerate(MAX_DETS)})
    return dict(official=summary(frequencies[available]), category_macro_diagnostic=summary(None),
        per_class={str(i+1): dict(gt=int(gt_counts[i]), images=int(frequencies[i]),
            AP=float(ap[i].mean()) if available[i] else None,
            AP50=float(ap[i, 0]) if available[i] else None,
            AP75=float(ap[i, 5]) if available[i] else None) for i in range(10)},
        ap_matrix=ap.tolist(), ar_matrix=ar.tolist(),
        protocol=dict(toolkit_commit='005445782213e20cb91bc50a597db3dd949e749a',
            AP='VOC integral',
            aggregation='official repeated category indices, weighted by category image frequency',
            gt_denominator='all category rows surviving dropObjectsInIgr, as original calcAccuracy',
            max_dets=list(MAX_DETS), thresholds=THRESHOLDS.tolist()))


def evaluate(images, labels, predictions):
    """Use image metadata from a COCO file and the original VisDrone TXT labels."""
    import math

    # Preserve the evaluation split order for stable sorting of tied scores.
    meta = list(images)
    if not meta or len({im["id"] for im in meta}) != len(meta):
        raise ValueError("Supply a nonempty split with unique image IDs")
    names = [Path(im["file_name"]).stem + ".txt" for im in meta]
    if len(set(names)) != len(meta) or set(names) != {p.name for p in labels.glob("*.txt")}:
        raise ValueError("The image list must match the split's raw TXT files exactly")
    grouped = {im["id"]: [] for im in meta}
    for row in predictions:
        category = row["category_id"]
        box = row["bbox"]
        score = row["score"]
        if type(category) is not int or not 1 <= category <= 10:
            raise ValueError("Map the VisDrone detector classes to IDs 1 to 10")
        if (len(box) != 4 or not all(map(math.isfinite, box)) or min(box[2:]) < 0
                or not 0 <= score <= 1):
            raise ValueError("Invalid COCO detection")
        if row["image_id"] not in grouped:
            raise ValueError("Unexpected image ID in detections")
        grouped[row["image_id"]].append([*box, score, category])
    truth, detections, sizes = [], [], []
    for im, name in zip(meta, names):
        lines = (labels / name).read_text(encoding="utf-8-sig").splitlines()
        rows = [[float(n) for n in line.rstrip(",").split(",")[:8]] for line in lines if line.strip()]
        truth.append(np.asarray(rows, dtype=float).reshape(-1, 8))
        detections.append(np.asarray(grouped[im["id"]], dtype=float).reshape(-1, 6))
        sizes.append((im["height"], im["width"]))
    gt, dt = prepare_arrays(truth, detections, sizes)
    result = evaluate_prepared(gt, dt)
    result["images"] = len(gt)
    return result


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path, help="COCO JSON with image metadata")
    parser.add_argument("--labels", required=True, type=Path, help="Split directory of VisDrone TXT labels")
    parser.add_argument("--detections", required=True, type=Path, help="COCO detections, categories 1 to 10")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and (args.output.suffix != ".json" or
                        args.output.resolve() in (args.annotations.resolve(), args.detections.resolve())):
        parser.error("Use a separate JSON file for the report")
    result = evaluate(json.loads(args.annotations.read_bytes())["images"], args.labels,
                      json.loads(args.detections.read_bytes()))
    print(json.dumps(result["official"], indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
