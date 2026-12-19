# DADF · Density-Adaptive Dual-View Fusion

DADF is an inference-time method for small-object detection. It runs one detector on an image and a slightly shifted copy. A nearby, independently localized object can support a weak prediction. Highly overlapping predictions with almost coincident centers receive a duplicate penalty.

The core implementation uses NumPy and accepts detections from any model that supplies aligned boxes. The optional detector tools implement the YOLO26s-P2 workflow used in our experiments.

## Try two synthetic images

Use Python 3.10 or newer. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m dadf examples/views.json outputs/dadf.json
python tools/evaluate.py --annotations examples/instances.json --detections outputs/dadf.json --max-dets 1500 --pairs --output outputs/metrics.json
python -m unittest discover -s tests
```

The example yields four detections across two images. In image 1 the two distinct objects score approximately 0.4191 and 0.2303. The overlapping duplicate scores 0.0150. The evaluator finds one eligible pair, one successful double detection and one duplicate false positive. These are synthetic checks. No image files, model downloads or GPU are needed.

## Use the Python API

```python
from dadf import fuse

original = [[40, 40, 46, 48, 0.24, 1], [44.5, 40, 50.5, 48, 0.76, 1]]
shifted = [[40.2, 40, 46.2, 48, 0.27, 1], [44.5, 40, 50.5, 48, 0.74, 1]]
detections = fuse(original, shifted, method="dadf", max_dets=1500)
```

Each input is a sequence of rows `[x1, y1, x2, y2, confidence, category_id]`. Both views must already be clipped and aligned to **original image pixels**. Undo the shift on the model input canvas before undoing resizing and padding. Do not undo the shift again after running [predict.py](tools/predict.py). Use integer class IDs, scores in [0, 1] and at most 1,500 rows per view. An empty view is valid. The output has the same column order and contains float32 rows sorted by descending score.

The CLI takes an array of objects with `image_id`, `original` and `shifted` as in [views.json](examples/views.json). It streams the per-image records into a COCO detection list with boxes in `[x, y, width, height]` format. Image IDs and category IDs must agree with the evaluation annotations.

## Compare fusion rules

Reuse one view file to keep detector weights and decoded candidates fixed. Select the method with `--method`.

| Method | Operation |
| --- | --- |
| `raw` | Single-view P2 predictions |
| `sdv` | SDV-Vote with cross-view matching and coordinate voting for duplicates |
| `uniform` | Scale and cross-view agreement calibration followed by duplicate decay |
| `dadf` | Local support from distinct nearby objects, adaptive calibration and duplicate decay |

```bash
python -m dadf examples/views.json outputs/p2.json --method raw
python -m dadf examples/views.json outputs/sdv.json --method sdv
python -m dadf examples/views.json outputs/uniform.json --method uniform
python -m dadf examples/views.json outputs/dadf.json --method dadf
```

### How DADF works

1. Match same-class boxes across views at IoU ≥ 0.50. Greedily rank candidate pairs by IoU times the geometric mean of the two scores. Average coordinates using the two confidences as weights. Average scores, assigning zero to a missing view.
2. For scale `s = max(1, sqrt(width × height))` and cross-view IoU `q`, compute `f = q^0.65 × s / (s + 6)`. Use `q = 0.60` for an unmatched box.
3. A supporting neighbour must be matched in both views, have the same class and score at least 0.15. Both scales must be at most 10 pixels and within a factor of two. Require IoU ≤ 0.25 and center distance between half the smaller scale and 10 pixels. Only the strongest qualifying neighbour contributes. The [support function](dadf/fusion.py) attenuates evidence from distant neighbours and limits changes to already confident predictions.
4. Calibrate the paired score `p` as `ε + (p − ε) × [f + (1 − f) × g]`, with `ε = 0.001`. With no support, `g = 0`. Retain the top K predictions. For a same-class duplicate with IoU > 0.50 and center distance at most one quarter of the smaller square-root area, multiply its score by `1 − IoU` once. Preserve the leading box coordinates.

## Run the detector

Install the optional [detector dependencies](requirements-detector.txt) in a separate environment with a compatible PyTorch build. The reference training environment used Python 3.10, PyTorch 2.10.0, torchvision 0.25.0 and Ultralytics 8.4.193. Use trusted local checkpoints only.

```bash
python tools/predict.py --profile aitod --weights weights/aitod-p2.pt --images data/aitod/images/val --annotations data/aitod/val.json --device cuda:0 --output outputs/aitod-views.json
python -m dadf outputs/aitod-views.json outputs/aitod-dadf.json --max-dets 1500
python tools/predict.py --profile visdrone --weights weights/vis-p2.pt --images data/visdrone/images --annotations data/visdrone/val.json --category-ids 1 2 3 4 5 6 7 8 9 10 --device cuda:0 --output outputs/vis-views.json
python -m dadf outputs/vis-views.json outputs/vis-dadf.json --max-dets 500
```

| Profile | Input | View construction | K |
| --- | --- | --- | ---: |
| AI-TOD-v2 | 800 px wide, bottom padding to 800 if needed | (+2, +2) input pixels | 1500 |
| VisDrone | 1280 px long side with rectangular padding | (+2, +2) input pixels | 500 |
| Private shrimp data | Aligned detections supplied by the caller | (+2, +2) input pixels | 300 |

The predictor uses the one-to-one detection head in FP32 with no extra NMS. The fill value is 114. Keep scores strictly above 0.001. The annotation file supplies image metadata and class IDs. Without it, the predictor uses filename stems as string IDs and zero-based class indices. Set `--category-ids` to list external IDs in detector class order when sorted COCO IDs do not match the model.

## Train the AI-TOD-v2 P2 detector

Prepare local YOLO-format labels and a dataset YAML. Match the eight class names and their order in [train.yaml](configs/train.yaml). Supply the official YOLO26s COCO checkpoint. The training entry point verifies its SHA-256 before loading.

```bash
python tools/train.py --weights weights/yolo26s.pt --check-init
python tools/train.py --weights weights/yolo26s.pt --data data/aitod/data.yaml --device 0 --project runs --name aitod-p2
```

The expected source digest is `646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b`. The [P2 patch](configs/yolo26s-p2.yaml) extends the native YOLO26s head. Load the patch through [train.py](tools/train.py). The script maps compatible parameters by layer and stride, transfers 9,947,864 of 10,224,416 parameters (97.30%) and records fresh parameters and the full mapping in `transfer.json`.

The training schedule uses SGD with initial learning rate 0.01, seed 17 and a single 100-epoch schedule. The training batch size changes from 2 to 8 after epoch 17. Validation uses batch size 4. The transition checkpoint is retained in the run directory. This training entry point covers AI-TOD-v2. The other profiles use existing detector outputs or checkpoints.

## Evaluation and scope

```bash
python tools/evaluate.py --annotations data/aitod/val.json --detections outputs/aitod-dadf.json --max-dets 1500 --pairs --fp-per-image 5 --output outputs/aitod-check.json
```

The included tool reports all-area COCO-style AP, AP50, AP75 and AR as percentages. It reads both JSON files into memory. The optional [pair diagnostic](tools/evaluate.py) counts two distinct same-class matches at IoU ≥ 0.50 under a fixed mean false-positive budget. Eligible small objects change their shared stride-8 cell assignment across grid offsets. The default boundary margin is 32 pixels.

### AI-TOD-v2

For dataset-specific AP, download the pinned [AI-TOD cocoeval.py](https://raw.githubusercontent.com/jwwangchn/cocoapi-aitod/44a230ae5197cb89bf9e5e62f313cac3ad30c7af/aitodpycocotools/aitodpycocotools/cocoeval.py) as `third_party/cocoeval.py`. The adapter verifies its SHA-256, uses detection limits 1, 100 and 1500, and reports each size band separately.

```bash
python -m pip install pycocotools==2.0.11
python tools/evaluate_aitod.py --evaluator third_party/cocoeval.py --annotations data/aitod/val.json --detections outputs/aitod-dadf.json --output outputs/aitod-ap.json
```

### VisDrone

Use original VisDrone TXT annotations, including ignore regions, in one directory per split. The COCO file supplies image IDs, filenames, heights and widths. Preserve the original evaluation order in its `images` list because the stable sort uses it to break score ties. Use categories 1 through 10 for the predictions. The evaluator follows the challenge protocol with ignored regions, VOC integration and category weighting by image frequency. It also returns an unweighted diagnostic separately.

```bash
python tools/evaluate_visdrone.py --annotations data/visdrone/val.json --labels data/visdrone/annotations/val --detections outputs/vis-dadf.json --output outputs/vis-ap.json
```

### Checks against saved predictions

The fusion interface was checked against archived outputs for 2,804 AI-TOD-v2 validation images. DADF, uniform calibration and SDV-Vote matched their reference implementations element by element on the same cached input pairs. The VisDrone replay covered 548 validation and 1,610 test-dev images. The DADF prediction hashes matched the original runs, and AP and AR agreed within 1e-10 percentage points with the same image order. These checks used cached detector outputs. The training entry point was checked for weight initialization and the batch transition without running a new 100-epoch training job.

This code distribution excludes images, non-synthetic annotations, trained weights, private aquaculture data and individual-image predictions. Obtain datasets and dependencies from their respective providers.
