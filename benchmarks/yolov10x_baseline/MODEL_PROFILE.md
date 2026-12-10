# Model profile

| Field | Verified value |
|---|---|
| Weights | `modela/weights/yolo/finetuned.pt` |
| SHA-256 | `037938731a23759cc4402841aa504a1df5637e8edd38123005ed816520a8b0d8` |
| Checkpoint bytes | 64,281,401 (61.30 MiB) |
| Architecture and head | yolov10x.yaml, end-to-end v10Detect |
| Parameters | 31,766,588 total in the checkpoint network before inference fusion |
| Detection strides | 8, 16, 32 |
| Training input size | 640 px, three channels |
| Runtime | PyTorch 2.0.1+cpu, Ultralytics 8.3.232 |
| Model checkpoint date | 2026-12-08T17:02:08.115979 |

## Classes

IDs come from the loaded checkpoint. Grounds and supply references are grouped under structural elements. The last category includes probes and symbol modifiers.

### Text (1)

| ID | Name | External scored instances | Rating |
|---:|---|---:|---|
| 0 | `text` | 0 | Insufficient evaluation data |

### Structural elements (5)

| ID | Name | External scored instances | Rating |
|---:|---|---:|---|
| 1 | `junction` | 0 | Insufficient evaluation data |
| 2 | `crossover` | 0 | Insufficient evaluation data |
| 3 | `terminal` | 0 | Insufficient evaluation data |
| 4 | `gnd` | 0 | Insufficient evaluation data |
| 5 | `vss` | 0 | Insufficient evaluation data |

### Electrical components, symbols and component modifiers (52)

| ID | Name | External scored instances | Rating |
|---:|---|---:|---|
| 6 | `voltage.dc` | 0 | Insufficient evaluation data |
| 7 | `voltage.ac` | 0 | Insufficient evaluation data |
| 8 | `voltage.battery` | 0 | Insufficient evaluation data |
| 9 | `resistor` | 0 | Insufficient evaluation data |
| 10 | `resistor.adjustable` | 0 | Insufficient evaluation data |
| 11 | `resistor.photo` | 0 | Insufficient evaluation data |
| 12 | `capacitor.unpolarized` | 0 | Insufficient evaluation data |
| 13 | `capacitor.polarized` | 0 | Insufficient evaluation data |
| 14 | `capacitor.adjustable` | 0 | Insufficient evaluation data |
| 15 | `inductor` | 0 | Insufficient evaluation data |
| 16 | `inductor.ferrite` | 0 | Insufficient evaluation data |
| 17 | `inductor.coupled` | 0 | Insufficient evaluation data |
| 18 | `transformer` | 0 | Insufficient evaluation data |
| 19 | `diode` | 0 | Insufficient evaluation data |
| 20 | `diode.light_emitting` | 0 | Insufficient evaluation data |
| 21 | `diode.thyrector` | 0 | Insufficient evaluation data |
| 22 | `diode.zener` | 0 | Insufficient evaluation data |
| 23 | `diac` | 0 | Insufficient evaluation data |
| 24 | `triac` | 0 | Insufficient evaluation data |
| 25 | `thyristor` | 0 | Insufficient evaluation data |
| 26 | `varistor` | 0 | Insufficient evaluation data |
| 27 | `transistor.bjt` | 0 | Insufficient evaluation data |
| 28 | `transistor.fet` | 0 | Insufficient evaluation data |
| 29 | `transistor.photo` | 0 | Insufficient evaluation data |
| 30 | `operational_amplifier` | 0 | Insufficient evaluation data |
| 31 | `operational_amplifier.schmitt_trigger` | 0 | Insufficient evaluation data |
| 32 | `optocoupler` | 0 | Insufficient evaluation data |
| 33 | `integrated_circuit` | 0 | Insufficient evaluation data |
| 34 | `integrated_circuit.ne555` | 0 | Insufficient evaluation data |
| 35 | `integrated_circuit.voltage_regulator` | 0 | Insufficient evaluation data |
| 36 | `xor` | 133 | Poorly performing |
| 37 | `and` | 314 | Needs improvement |
| 38 | `or` | 198 | Needs improvement |
| 39 | `not` | 151 | Needs improvement |
| 40 | `nand` | 118 | Poorly performing |
| 41 | `nor` | 130 | Poorly performing |
| 42 | `probe` | 0 | Insufficient evaluation data |
| 43 | `probe.current` | 0 | Insufficient evaluation data |
| 44 | `probe.voltage` | 0 | Insufficient evaluation data |
| 45 | `switch` | 0 | Insufficient evaluation data |
| 46 | `relay` | 0 | Insufficient evaluation data |
| 47 | `socket` | 0 | Insufficient evaluation data |
| 48 | `fuse` | 0 | Insufficient evaluation data |
| 49 | `speaker` | 0 | Insufficient evaluation data |
| 50 | `motor` | 0 | Insufficient evaluation data |
| 51 | `lamp` | 0 | Insufficient evaluation data |
| 52 | `microphone` | 0 | Insufficient evaluation data |
| 53 | `antenna` | 0 | Insufficient evaluation data |
| 54 | `crystal` | 0 | Insufficient evaluation data |
| 55 | `mechanical` | 0 | Insufficient evaluation data |
| 56 | `magnetic` | 0 | Insufficient evaluation data |
| 57 | `optical` | 0 | Insufficient evaluation data |

## Training evidence

Embedded arguments name `/content/datasets/cghd_final/data.yaml` and identify the initialization checkpoint as `/content/drive/MyDrive/InkCircuit/training/pilot_v1/weights/best.pt`. They record AdamW, learning rate 5e-05, batch 4, 25 requested epochs, patience 7, seed 42, image size 640 and validation split `val`. The checkpoint embeds 18 epoch rows. The best logged validation mAP@50–95 occurred at epoch 11.

Checkpoint-reported validation precision 0.87193, recall 0.80721, mAP@50 0.86790, and mAP@50–95 0.70654. These are historical validation results from the saved artifact. The exact image lists and metric setting files were unavailable.

The repository's other YOLO checkpoint, `modela/weights/yolo/best.pt`, exposes the same class list. Its own metadata records `train4`, `yolov10x.pt` and `/autodl-fs/data/yolo_component_dataset/data.yaml`. Those metadata do not identify it as the missing `pilot_v1` stage. The existing `outputs/evaluation/baseline/` plots are associated with the repository's validation script for `best.pt` and were not reused as fine-tuned test metrics.

The full argument dictionary, validation metrics and epoch history are kept in [checkpoint.json](checkpoint.json).
