# InkCircuit YOLOv10x baseline benchmark

**Verdict. Retain the checkpoint as the V2 baseline and for controlled use with review. Gather a credible holdout and plan targeted fine-tuning before relying on it for general-purpose V2 detection.** The independently collected logic corpus measures six classes. The local corpus supplies useful analog diagnostics with unresolved training overlap. Neither establishes production accuracy across the 58-class taxonomy.

Evaluated on 10 December 2026.

## Clean evaluation

| Corpus | Scored images | Instances | mAP@50 | mAP@50–95 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| External DLC-OD, six mapped logic classes | 294 | 1044 | 0.516 | 0.175 | 0.632 | 0.562 | 0.595 |
| Local analog diagnostic, three mapped classes | 163 | 853 | 0.868 | 0.445 | 0.834 | 0.959 | 0.892 |

External results use **587 TP, 342 FP and 457 FN** at confidence 0.25 and IoU 0.50. Exploratory image-bootstrap 95% intervals are 0.578–0.686 for precision, 0.510–0.614 for recall and 0.545–0.642 for F1. These intervals condition on this corpus and do not capture uncertainty across drafters or templates.

The embedded training artifact reports historical validation mAP@50 of 0.86790 and mAP@50–95 of 0.70654. Those numbers come from training metadata. The lower or higher scores in a different taxonomy and dataset cannot isolate domain shift from class mix or annotation differences.

All 295 public DLC-OD images and all 170 local images were inferred. One external image and 7 local images were excluded from scoring for invalid or unavailable labels. No threshold was selected from either evaluated corpus. The local score excludes c2.jpg because it has no annotation sidecar.

On the publisher’s 29-image test subset, mAP@50 was 0.545 and mAP@50–95 was 0.185. This subset is included in the full external result above.

## Latency and memory

CPU FP32, batch 1, square 640 px input after letterboxing. External end-to-end per-image latency after warm-up was 4,806.3 ms median and 7,897.6 ms p95, including preprocessing and postprocessing. Disk decoding, model loading and one-time warm-up are outside the per-image timer. The benchmark processes share the CPU, so this is observed throughput under benchmark load.

A separate serial CPU run after both sweeps stopped measured 3,625.7 ms median and 4,113.3 ms p95 over 15 deterministically selected external images. Sampled process memory reached 390.9 MiB. See [serial_cpu_latency.json](serial_cpu_latency.json).

The checkpoint is 61.3 MiB. Maximum process RSS sampled after inference was 402.3 MiB, compared with 214.8 MiB before model load. RSS covers the Python process and runtime allocations, and sampling can miss transient peaks. Measurements used the available CPU build of PyTorch.

## Scoring and rating rules

- Precision, recall and F1 are micro-averaged at confidence 0.25 and IoU 0.50. Predictions used for AP are retained down to 0.001, with a cap of 956 per image and per-class score-ordered one-to-one matching.
- AP uses a 101-point interpolated precision envelope. mAP averages equally over classes with ground truth. mAP@50–95 also averages over IoUs 0.50, 0.55, …, 0.95. The exact evaluator and detection cap can differ from the training-time tool.
- The confusion matrix uses score-ordered class-agnostic matching at IoU 0.50 with an unmatched row and column. Its diagonal and FP/FN margins can differ from class-aware AP and fixed-threshold counts because a cross-class prediction can take the best overlap.
- Provisional ratings on the independent corpus require at least 30 instances. Reliable requires precision and recall ≥0.85, AP50 ≥0.90 and AP50–95 ≥0.65. Poorly performing means recall or AP50 below 0.50. Remaining supported classes need improvement. Classes without adequate independent support are insufficient. These are proposed screening thresholds, not release gates or statistical confidence bounds.
- The full class table includes absent classes with zero instances and blank unavailable AP. Plots and confusion matrix cover only scored classes. JSON predictions additionally retain every model class.
- In each diagnostic or cross-dataset scope, the evaluator retains all predictions for mapped classes. This treats mapped-class predictions on an unscored label as false positives when no mapped reference matches. cross-taxonomy overlap is analyzed separately.

## Class-level results on the external corpus

| Class | Instances | AP50 | AP50–95 | Precision | Recall | F1 | Rating |
|---|---:|---:|---:|---:|---:|---:|---|
| xor | 133 | 0.318 | 0.144 | 0.457 | 0.398 | 0.426 | Poorly performing |
| and | 314 | 0.752 | 0.269 | 0.796 | 0.570 | 0.664 | Needs improvement |
| or | 198 | 0.628 | 0.203 | 0.492 | 0.783 | 0.604 | Needs improvement |
| not | 151 | 0.583 | 0.139 | 0.741 | 0.662 | 0.699 | Needs improvement |
| nand | 118 | 0.531 | 0.202 | 0.850 | 0.432 | 0.573 | Poorly performing |
| nor | 130 | 0.284 | 0.095 | 0.628 | 0.377 | 0.471 | Poorly performing |

### Local analog diagnostic by class

| Class | Instances | AP50 | AP50–95 | Precision | Recall | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| voltage.dc | 113 | 0.677 | 0.443 | 0.465 | 1.000 | 130 | 0 |
| resistor | 583 | 0.927 | 0.391 | 0.946 | 0.940 | 31 | 35 |
| inductor | 157 | 1.000 | 0.501 | 0.987 | 1.000 | 2 | 0 |

Ratings are based on the external logic domain only. 52 of 58 classes are insufficiently evaluated under this protocol. See [per_class_metrics.csv](per_class_metrics.csv) for all classes, and [GENERALIZATION_REPORT.md](GENERALIZATION_REPORT.md) for separate robustness and domain evidence.
