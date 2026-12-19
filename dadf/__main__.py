"""Stream paired image predictions to a COCO detections file."""

import argparse
import json
from pathlib import Path
import tempfile

from .fusion import METHODS, fuse


def read_images(handle):
    """Read one object at a time from a JSON array of per-image view pairs."""
    decoder = json.JSONDecoder()
    buf = ""
    eof = False

    def extend():
        nonlocal buf, eof
        chunk = handle.read(256 * 1024)
        eof = not chunk
        buf += chunk

    def token():
        nonlocal buf
        buf = buf.lstrip()
        while not buf and not eof:
            extend()
            buf = buf.lstrip()
        return buf[:1]

    if token() != "[":
        raise ValueError("Expected a JSON array of view pairs")
    buf = buf[1:]
    first = True
    while token() != "]":
        if not first:
            if token() != ",":
                raise ValueError("Missing comma or closing bracket")
            buf = buf[1:]
        if token() != "{":
            raise ValueError("Expected a per-image object")
        while True:
            try:
                item, stop = decoder.raw_decode(buf)
                break
            except json.JSONDecodeError:
                if eof or len(buf) > 16 * 1024 * 1024:
                    raise
                extend()
        buf = buf[stop:]
        first = False
        yield item
    buf = buf[1:]
    if token():
        raise ValueError("Unexpected content after JSON array")


def convert(source, destination, method, max_dets):
    if source.resolve() == destination.resolve():
        raise ValueError("Input and output paths must differ")
    destination.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    count = 0
    with tempfile.TemporaryDirectory(dir=destination.parent.resolve()) as td:
        pending = Path(td) / "predictions.json"
        with source.open(encoding="utf-8-sig") as src, pending.open("w", encoding="utf-8") as dst:
            dst.write("[")
            for item in read_images(src):
                image_id = item["image_id"]
                if type(image_id) not in (int, str) or image_id in seen:
                    raise ValueError(f"Invalid or duplicate image ID {image_id!r}")
                seen.add(image_id)
                boxes = fuse(item["original"], item["shifted"], method=method, max_dets=max_dets)
                for x1, y1, x2, y2, score, category in boxes.tolist():
                    dst.write(",\n" if count else "\n")
                    json.dump({
                        "image_id": image_id, "category_id": int(category),
                        "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score,
                    }, dst, allow_nan=False, separators=(",", ":"))
                    count += 1
            dst.write("\n]\n")
        pending.replace(destination)
    return len(seen), count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("views", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=METHODS, default="dadf")
    parser.add_argument("--max-dets", type=int, default=1500, help="Per-image limit before decay")
    args = parser.parse_args()
    if not 1 <= args.max_dets <= 1500:
        parser.error("--max-dets must be between 1 and 1500")
    images, detections = convert(args.views, args.output, args.method, args.max_dets)
    print(f"{args.method}: {images} images, {detections} detections written to {args.output}")


if __name__ == "__main__":
    main()
