# Reusable InkCircuit assets

| Asset | Dependencies and reuse |
|---|---|
| `ass_comp.py` | Component detection with `modela/weights/yolo/finetuned.pt`, OCR with `modela/weights/parseq/best_parseq.pt`, local PARSeq and `assets/meta/parseq_charset.txt`. Reusable OCR value/unit parsing and symbol-to-text association. |
| `modela/weights/yolo/best.pt`, `inkcircuit_baseline.pt`, `modela/weights_yolo_parseq.zip` | Baseline and distributed checkpoints. Baseline tools explicitly use `best.pt`. Preserve checkpoint provenance and the original bundle. |
| `inputs/` | 333 existing files including hand-drawn circuit images and annotation sidecars. Keep source pairs and sample images together. |
| `download_dataset.py`, `validate_data.py`, `visualize_data.py`, `analyse.py`, `checkdim.py` | Download, inspect and validate CGHD samples and pilot data. The checkout has no local `datasets/` tree. |
| `prepare_dataset.py`, `check.py`, `optimize.py`, `optimized_split.json`, `applyfit.py`, `evaluate1.py` | CGHD preparation from `datasets/cghd` through `cghd_ready` and `cghd_final`, split optimization and validation. |
| `analyse_model.py`, `detect.py`, `test_batch.py`, `test_finetuned.py`, `test_ocr.py` | Model inspection and integration diagnostics. The one-image detector and OCR scripts have site-specific defaults. |
| `preprocess.py`, `optimizedcopy.py`, `stage3_junctions.py` | CLAHE, crop and HAWP junction experiments. The HAWP workflow needs its external code, config and weights. |
| `lite_connectivity.py`, `crossover_connectivity.py` | Component masking, wire extraction, contact search, crossover pairing and confidence diagnostics. Earlier techniques are under `archive/legacy/connectivity/`. |
| `auto_simulate.py`, `review_simulate.py`, `inkcircuit.py` | Candidate validation, reviewed graph flow, SPICE generation and Ngspice integration. The alternate HCD CLI also supports reviewed graph or final JSON input and depends on external HCD resources for learned stages. |
| `visual_simulate.py`, `inkcircuit_web/digital_simulate.py` | Image overlays, log parsing, electrical values, schematic rendering and topology export. |
| `outputs/ocr/`, `outputs/connectivity/`, `outputs/lite*/`, `outputs/web_jobs/` | Reusable metadata, reviewed and candidate graphs, diagnostics and recorded job outcomes. Retained in place because standalone readers and the job history can depend on these paths. |
| `outputs/optimization/`, `outputs/stage3/`, `outputs/evaluation/` and dataset diagnostics | Potential comparative data for future evaluation and regression work. |
| `inkcircuit_web/tests/test_web.py` | Fixture coverage for upload handling, job isolation, stage failures, static UI and exports. |
| `archive/legacy/c2_demo/` | Original fixed-input netlist, parse and render examples. Their fixed relative paths resolve from the repository root. |

The OCR acceptance threshold, wire heuristics and electrical assumptions remain as measured in the baseline. Model weights, installed dependencies and training scripts were preserved without retraining.

