# YOLO Migration Progress Tracker

## Project Status: Migration complete, hardening in progress

This document tracks what has actually landed. The earlier version of this file
was a planning document with every task marked "Not Started"; that was superseded
by `yolov10-migration-progress.md` and then went stale in turn. Task descriptions
are kept so the phase structure still means something, but each status now reflects
the state of the repository as verified by running it.

Verification standard: a task counts as done only if it has been run, not merely
written.

---

### Phase 1: Framework Selection & Planning — DONE

#### Task 1.1: Research and finalize model choice
YOLOv10 selected and integrated. YOLO26 has since been added as a second
backend. Decision rationale is in `model-selection-report.md`.

**Status:** Complete

#### Task 1.2: Development environment setup guide
Written in `environment-setup.md`. Note that it predates the runtime upgrade
described in Task 2.1 and describes the old TensorFlow environment.

**Status:** Complete, but out of date

#### Task 1.3: Backup current implementation
Pre-migration state is recoverable from git history. No separate
`Project/backup/` archive was created.

**Status:** Complete in substance, no archive

---

### Phase 2: Dependencies & Environment — DONE (restructured)

#### Task 2.1: Update project dependencies
The environment was rebuilt on pixi: Python 3.12.16, torch 2.15.0+cpu,
torchvision 0.29.2, ultralytics 8.4.231, numpy 2.5, opencv 5.1. TensorFlow
2.3 was dropped entirely, which removed the ceiling that pinned the project to
old Python and old numpy.

Two pixi environments are supported:

- `default` (CPU torch) — `pixi install`
- `gpu` (CUDA 12.6 torch) — `pixi install -e gpu`

torch is declared per-feature rather than at the root, because the CPU and CUDA
builds live on different indexes and one environment can only resolve one of them.

**Status:** Complete

#### Task 2.2: Update project structure
`yolov10/` holds the live pipeline, `appearance/` the re-ID encoder, `deep_sort/`
the tracker. `core/` is the legacy TensorFlow path.

**Status:** Complete

#### Task 2.3: Update configuration system
`yolov10/config.py` validates model variants and rejects unknown names.

**Status:** Complete

---

### Phase 3: Core Integration — DONE

#### Task 3.1: Detection adapter interface
`yolov10/detection_adapter.py` converts Ultralytics output into the DeepSORT
detection format (`x, y, w, h`).

**Status:** Complete

#### Task 3.2: Replace inference pipeline
`yolov10/inference.py` drives detection; `object_tracker.py` runs
detection → tracking → visualisation on CPU or CUDA.

**Status:** Complete

#### Task 3.3: Model loading and saving
`ModelLoader` selects weights from `--model <variant>`, preferring
`checkpoints/<variant>.pt` and falling back to a bare filename that Ultralytics
downloads. `save_model.py` exports.

**Status:** Complete

---

### Phase 4: Performance Optimization — PARTIAL

#### Task 4.1: Hardware-specific optimizations
Batch inference (`--batch_mode`), frame preloading and memory guards are
implemented. CUDA support resolves through the `gpu` environment; the CUDA
environment has not been exercised on real GPU hardware yet.

**Status:** Partial — CUDA path is lock-verified, not run-verified

#### Task 4.2: Performance benchmarking suite
Not built. Current numbers come from ad hoc runs.

**Status:** Not started

---

### Phase 5: Testing & Validation — PARTIAL

#### Task 5.1: Unit testing
`pytest` is configured. `tests/test_evaluation_metrics.py` covers the evaluation
metrics (11 tests) and `test_yolov10_integration.py` remains a smoke check.

**Status:** Partial — metrics covered, tracker and detectors not

#### Task 5.2: Integration testing
Full runs on `data/video/demo.mp4` (1367 frames) and `demo2.mp4` succeed on CPU
and produce expected CSV and video output.

**Status:** Partial — manual runs only, no automated regression

#### Task 5.3: Tracking evaluation harness — DONE
`evaluate.py` runs the real pipeline over a clip and reports plausibility and
stability metrics that need no ground truth: tracks, median and peak simultaneous
tracks, fragments, long tracks, re-ID events, duplicate detections, roster
breaches and mean confidence. `--roster` supplies the 5v5/7v7 prior, `--json`
saves a run and `--compare` diffs a later run against it.

`evaluation/pipeline.py` mirrors `object_tracker.py`'s single-frame loop rather
than re-implementing it. Verified against that pipeline's own CSV output on
demo.mp4: yolo26n gives 36 tracks, median 7, peak 10, re-ID 4 and yolov10n 35,
median 6, peak 10, re-ID 5 — identical to the independent CSV analysis.

**Status:** Done for single-frame runs. Batch mode is not measured, and no
metric yet uses ground truth.

---

### Phase 6: Final Implementation — PARTIAL

#### Task 6.1: Documentation and deployment guide
README contains two conflicting "Command Line Args Reference" sections and
AGENTS.md is missing current flags and packages. Both need rewriting.

**Status:** Not started

#### Task 6.2: Clean-up and code removal
Nine files still import TensorFlow (`core/`, `tools/`, `convert_*.py`). They are
excluded from mypy but still present and still reference a dependency that is no
longer installed. `Project/progress-tracker.md` and
`Project/yolov10-migration-progress.md` previously contradicted each other; this
file replaces the former.

**Status:** Not started

---

### Phase 7: Advanced Features — NOT STARTED

Multi-model support beyond the two Ultralytics backends, and a trained re-ID
encoder rather than ImageNet features, are the open items here.

#### Known limitation: appearance encoder

`appearance/encoder.py` uses an ImageNet-pretrained trunk (MobileNetV3-Small or
ResNet18) rather than a model trained for re-identification. This is better than
the random-feature placeholder it replaced — distinct track IDs on
`data/video/demo.mp4` dropped from 49 to 35 on identical footage — but it is not
a trained re-ID model, so distinguishing same-team players by kit or shoes is
only partially served. A fine-tuned re-ID model is the next step if track quality
on team-coloured kits proves insufficient.

---

## Summary

| Phase | Status |
|-------|--------|
| 1. Framework selection | Complete |
| 2. Dependencies & environment | Complete |
| 3. Core integration | Complete |
| 4. Performance optimization | Partial |
| 5. Testing & validation | Partial |
| 6. Documentation & clean-up | Not started |
| 7. Advanced features | Not started |

Next: rewrite the README and AGENTS.md, then clear the lint debt
(242 ruff findings, 28 mypy errors, all pre-existing), then decide the fate of
the TensorFlow code in `core/`.