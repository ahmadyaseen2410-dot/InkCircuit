# Re-running the benchmark

Run from the InkCircuit repository root with its existing Python environment. The program loads trusted Ultralytics detection weights, performs inference and writes into a new output directory. Use only checkpoints from trusted sources because PyTorch checkpoint loading can execute serialized code.

```powershell
.\.venv\Scripts\python.exe benchmarks/yolov10x_baseline/benchmark.py `
  --weights modela/weights/yolo/finetuned.pt `
  --images inputs --labels inputs `
  --mapping benchmarks/yolov10x_baseline/local_mapping.json `
  --exclude-gt circuit6.png --device auto --imgsz 640 --conf 0.25 `
  --output benchmarks/local-rerun
```

Use a source taxonomy mapping JSON with numeric source IDs as keys and checkpoint class names as values. Image and label roots may have parallel subfolders. The evaluator matches a label by the relative image path with its final suffix changed to `.txt`. Use an empty sidecar for an intentionally annotated background image. Missing, invalid, ambiguous or explicitly excluded sidecars leave an image eligible for inference without a supervised score. Set `--evidence held_out` only after checking provenance. The default assigns diagnostic evidence. Keep reference label semantics and dataset groups fixed when comparing models.

For DLC-OD, download the archive from the source link in DATASET_AUDIT.md. Arrange the train, valid and test image folders under one scratch image root and arrange their label folders under a parallel scratch label root. Use `dlc_mapping.json` and the same image and confidence settings as the measured benchmark. The source data can stay untouched. The checked-in manifest preserves image hashes and source folder names.

Use `--robustness-only --robustness-limit 24` for the measured analog perturbation cohort. It selects valid labeled images by sorted SHA-256 of relative filenames, then applies six deterministic conditions. `--robustness` runs clean inference and robustness together. Set `--device cpu` or a CUDA index such as `0` explicitly as needed. The default automatically selects CUDA if available. `--ap-floor`, `--max-det`, `--threads` and minimum class support are configurable. Use `--help` for the full interface. Avoid changing operating thresholds based on a final evaluation corpus.

Raw prediction JSON lists boxes in image coordinates as `x1, y1, x2, y2, confidence, class_id`. Ground-truth rows end with the mapped model class ID and omit confidence. An unscored image has null ground truth. Per-class scores and the confusion matrix include the background policy described in BENCHMARK_REPORT.md.

