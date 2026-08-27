# KT / HANDOFF PROMPT — Floor Plan Segmentation Service

You are setting up a new, separate project: a standalone service that takes
a 2D floor plan image and returns detected rooms/walls/doors/windows. This
is written to be moved into its own repository once that repository exists
— nothing here assumes it lives inside `floor-video-generator`.

IMPORTANT — same philosophy as the sibling project (`floor-video-generator`):

This is an R&D/MVP project. Do NOT over-engineer it. Do NOT reach for
production infrastructure (Kubernetes, autoscaling, a model-serving
cluster, a training pipeline) before the simplest version works end to
end. Get one floor plan through the whole pipeline first, look at the
output, then improve.

---

## 1. Why this exists

`floor-video-generator` currently requires a human to manually trace every
wall/room/door/window by hand (its Milestone 1). Its own KT doc already
names the next step it was deferring:

> Phase 1B — AI-assisted annotation: AI proposes annotations, human
> corrects them. Manual corrections have higher authority than AI
> predictions. Initially use existing vision/OCR models rather than
> training custom models.

This project builds that missing piece as an independent service, not as
code embedded inside `floor-video-generator` — so it can be reused by any
client, tested on its own, and swapped for a different model later without
touching the client.

## 2. What "done" looks like for the MVP

```text
User uploads a floor plan image to this service
        |
        v
Service runs a model (YOLO first) over the image
        |
        v
Service returns detected regions: class + location + confidence
```

That's it. No accuracy target yet, no UI, no auth. The objective is to
prove the plumbing: image in, structured detections out.

## 3. Project structure

```text
project/
├── server/          # FastAPI app wrapping the model, exposes POST /segment
├── models/           # downloaded/trained model weights (gitignored)
├── notebooks/         # exploration, not part of the served app
└── docs/
```

Do not split this into multiple services. One small FastAPI app that loads
a model at startup and serves one endpoint is enough.

## 4. The one endpoint

```text
POST /segment
  body: multipart form, one image file

  response:
  {
    "detections": [
      {
        "class": "door" | "window" | "wall" | "room",
        "confidence": 0.91,
        "bbox": [x1, y1, x2, y2],
        "mask": [[x, y], ...] | null   // polygon, only if using a -seg model
      },
      ...
    ]
  }
```

Keep this response format independent of whatever model produced it — a
client should never need to know it was YOLO specifically.

## 5. Model choice for the MVP

Start with **Ultralytics YOLO** (a `-seg` variant, e.g. `yolov8n-seg` or
newer, not the plain detector) — rooms are polygons, not boxes, so an
instance-segmentation model gives you a usable room outline directly
instead of just a rectangle around it. Walls/doors/windows are small and
closer to box-shaped, so a plain box detection is probably fine for those
even from a `-seg` model's boxes.

Do not train a custom model for the MVP. Two options, in order of
preference:

1. Look for an existing floor-plan-specific pretrained model or dataset
   and run it as-is first. **`CubiCasa/CubiCasa5k`**
   (https://github.com/CubiCasa/CubiCasa5k) is a confirmed real option: 5000
   annotated floor plans across 80+ object categories, with a **pretrained
   checkpoint already available** (linked from its README, no training
   required) for a multi-task room/wall/icon segmentation model
   ("Raster-to-Vector" architecture). This is the strongest known Milestone
   2 candidate — use its pretrained weights rather than training on the
   dataset from scratch. Caveat: the repo's own tooling targets an old stack
   (Python 3.6.5, PyTorch 1.0.0, CUDA 9) — that's fine for their training
   pipeline, but for *this* service only the model definition
   (`floortrans/models.py`) and post-processing code
   (`floortrans/post_prosessing.py`) need to be lifted out and run under a
   current PyTorch for plain inference; the LMDB/Jupyter/training-only
   dependencies in their `requirements.txt` aren't needed here.
2. If nothing usable exists, run a generic pretrained YOLO checkpoint just
   to prove the server plumbing (upload → inference → JSON response) even
   if its class labels are wrong for floor plans. Fix accuracy in the next
   milestone, not this one.

## 6. The recommended AI pipeline (state-of-the-art, for later milestones)

The MVP (Milestone 1-2, section 5) is deliberately just YOLO-seg — get plumbing
working first. But the accuracy ceiling of a single YOLO-seg model is limited.
Modern floor-plan-vectorization pipelines get much higher accuracy by combining
several specialized models instead of asking one model to do everything. Keep
this in mind as the target architecture once the MVP proves out, but do NOT
build all of this up front — it's several models' worth of scope.

1. **Semantic segmentation (walls + room polygons).** Instead of bounding
   boxes, classify every pixel. Models: **U-Net (with a ResNet encoder)**,
   **SegFormer**, or **Mask R-CNN**. Output is a color-coded mask — black
   lines classified as "wall", enclosed white space classified as "room
   footprint".
2. **Object detection (doors, windows, fixtures).** Model: **YOLO**, trained
   to recognize architectural symbols specifically — the swinging arc of a
   door, sliding closet doors, bathroom fixtures — as tight boxes. This is
   the same role YOLO plays in the MVP, just narrowed to symbols rather than
   also being asked to do room segmentation.
3. **OCR (room labels + dimensions).** Models: **PaddleOCR** or **EasyOCR**.
   Reads explicit text on the plan (e.g. "BEDROOM 11X12") and extracts the
   bounding box of the words.
4. **Vectorization + geometry post-processing.** Take the pixel masks from
   step 1 and use classical CV (e.g. OpenCV's `findContours`) to convert
   jagged pixel edges into clean vector polygons (GeoJSON or SVG). Then
   match the OCR text boxes from step 3 to the room polygons by position to
   definitively label a polygon "Bedroom" or "Bath" rather than leaving it
   an unlabeled shape.

This is a hybrid pipeline, not a single model — each stage's output feeds
the next, and step 4 is classical CV, not ML. Section 4's response schema
(`class`/`confidence`/`bbox`/`mask`) should still be able to represent this
output; OCR-derived room labels and vector polygons are a superset of what
Milestone 1-2 produces, not a breaking change to the contract.

## 7. What NOT to build yet

- No training pipeline (that's a separate, later milestone once you know
  the pretrained/off-the-shelf model isn't good enough).
- No Docker/Kubernetes/autoscaling — one process on one machine.
- No auth/API keys for the MVP unless the server is reachable from outside
  your own machine.
- No attempt to directly output `floor-video-generator`'s `Wall`/`Door`/
  `Window`/`Room` schema from inside this service — keep this service's
  output format generic (section 4). Translating raw detections into that
  specific schema is the *client's* job (section 9), so this service stays
  reusable by any client, not just this one.

## 8. Milestones

**Milestone 1 — Plumbing.** Server accepts an image, runs any working YOLO
checkpoint (even a generic, non-floor-plan one), returns raw detections as
JSON in the section 4 shape. Success = you can `curl` an image to the
server and get back a non-empty, well-formed detections list.

**Milestone 2 — Relevant detections.** Swap in a floor-plan-appropriate
model/checkpoint so the classes returned are actually wall/room/door/
window, not generic object-detection classes.

**Milestone 3 — Accuracy pass.** Test against `floor-video-generator`'s
own real floor plan(s) (currently in `data/uploads/` there) and a few
others. Identify concrete failure modes before trying to fix them.

## 9. Client integration (the consuming side, not built here)

`floor-video-generator`'s own KT doc already defines the target pattern for
this (section 9-10 of that doc): **AI proposes, human confirms** — AI
output is never silently treated as canonical. When wiring this service
into that project (or any client):

1. Call `POST /segment` with the uploaded floor plan image.
2. Translate the raw detections (section 4 shape) into that project's
   `Wall`/`Door`/`Window`/`Room` schema (`backend/schemas.py` there) —
   this translation step lives in the *client*, not in this service.
3. Show the proposals to the user for correction before saving them as the
   project's canonical annotations — do not auto-save AI output.
4. Optionally carry provenance (`{"source": "ai", "confidence": 0.87,
   "confirmed_by_user": false}`) so it's visible which annotations were
   AI-proposed vs. hand-drawn, matching the pattern already named in the
   sibling KT doc.

## 10. Keep the model swappable

Expose this service behind one stable HTTP contract (section 4) so the
model behind it (YOLO now, something else later) can change without any
client caring — the same "provider abstraction" principle the sibling
project uses for its video generator.

## 11. Current task

Start ONLY with **Milestone 1**: get a floor plan image into a running
FastAPI server, through a YOLO checkpoint (any working one), and back out
as JSON in the section 4 shape. Report back before moving to Milestone 2:

1. What model/checkpoint you used and why.
2. The exact request/response you tested with.
3. How to run the server locally.
4. What you'd need to do to get real floor-plan-relevant classes (Milestone
   2), based on what you found while doing Milestone 1.
