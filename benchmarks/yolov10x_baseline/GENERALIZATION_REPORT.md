# Generalization and robustness

## Cross-dataset evidence

Independent DLC-OD drawings expose the model to a different source and emphasis on logic diagrams. Its six directly mapped classes scored 0.516 mAP@50 and 0.175 mAP@50–95 across 294 valid images. No verified author IDs or topology split are available for these predictions. This measures transfer to an external logic corpus and cannot establish how performance changes for individually unseen templates, authors, or analog topologies.

## Paired perturbations

Deterministic perturbations use the same 24 labeled local analog images selected by sorted filename SHA-256 for each condition and the paired clean baseline. They are a diagnostic stress test rather than evidence of previously unseen drafters. Rotation and affine skew apply the same geometric transform to boxes. The other conditions keep the source coordinate system.

- Rotation: 90° counterclockwise. Skew: a deterministic horizontal shear and small compression on the original canvas.
- Low resolution: downsample to at most 320 px longest edge, then restore the original dimensions. Blur: Gaussian sigma 2 px at the 640 px reference scale.
- Noise: seeded Gaussian intensity noise with standard deviation 18/255. Shadows: a smooth brightness gradient with up to 55% darkening.

| Corpus | Scored images | Instances | mAP@50 | mAP@50–95 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| matched clean | 24 | 122 | 0.876 | 0.493 | 0.838 | 0.975 | 0.902 |
| rotate90 | 24 | 122 | 0.326 | 0.104 | 0.492 | 0.500 | 0.496 |
| skew | 24 | 122 | 0.883 | 0.446 | 0.818 | 0.959 | 0.883 |
| low resolution | 24 | 122 | 0.759 | 0.429 | 0.750 | 0.885 | 0.812 |
| blur | 24 | 122 | 0.446 | 0.139 | 0.481 | 0.525 | 0.502 |
| noise | 24 | 122 | 0.775 | 0.427 | 0.723 | 0.836 | 0.776 |
| shadow | 24 | 122 | 0.856 | 0.485 | 0.812 | 0.959 | 0.880 |

The largest measured mAP@50 drop was under rotate90, from 0.876 on the matched clean cohort to 0.326. These observations apply to the chosen perturbation strengths and annotated analog cohort. The saved panels show missed symbols as well as cases where the model placed a visually plausible box that fell below the IoU threshold.

See [paired mAP comparison](robustness_summary.png) for the clean and perturbed conditions.

## Density, repeat symbols, drawing shape and external split

Box aspect ratio is only a coarse orientation proxy. Counts refer to mapped ground-truth instances. The density bins use mapped symbols per image, so text and other classes do not enter those counts. Different styles and orientations can covary with class mix and image capture.

| Condition | Slice | Bin | Instances | Recall |
|---|---|---|---:|---:|
| clean | box shape proxy | near-square box | 956 | 0.565 |
| clean | box shape proxy | tall box | 20 | 0.300 |
| clean | box shape proxy | wide box | 68 | 0.603 |
| clean | mapped instances per image | 1–3 | 207 | 0.382 |
| clean | mapped instances per image | 4–7 | 392 | 0.579 |
| clean | mapped instances per image | 8+ | 445 | 0.631 |
| clean | same-class multiplicity | multiple | 868 | 0.586 |
| clean | same-class multiplicity | single | 176 | 0.443 |
| clean | source split | test | 106 | 0.509 |
| clean | source split | train | 716 | 0.563 |
| clean | source split | valid | 222 | 0.586 |

Annotated analog-slice results are in [diagnostics/local/stratified_recall.csv](diagnostics/local/stratified_recall.csv). Electrical symbols that have no direct mapping, physical orientation metadata and per-author or per-topology strata remain unevaluated.
