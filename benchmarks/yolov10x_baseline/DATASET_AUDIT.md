# Dataset and leakage audit

## Training split evidence

The fine-tuned checkpoint names `cghd_final/data.yaml` and stores validation metrics but carries no image-level train, validation or test manifest. The repository's `applyfit.py` reads `optimized_split.json` and assembles a drafter-disjoint split. Its planned 27/3/3 drafter grouping reserves 22, 25 and 9 for validation and −1, 15 and 18 for test. The repository copy of the split establishes intent. The checkpoint alone cannot authenticate the exact manifest used in the training notebook.

A pinned current public CGHD tree inventory finds drafter_-1: 144, drafter_15: 96, drafter_18: 96 raw image/XML pairs for the proposed test drafters, before the repository conversion filters. The downloader's reproducible 150-image pilot sampling rule, when replayed against that public inventory, selects drafter_-1: 2, drafter_15: 0, drafter_18: 6 images from those drafters. This is a leakage risk indicator. The actual earlier checkpoint, dataset revision and pilot training split are unavailable, so these images cannot be certified holdout. The pinned inventory is preserved in [cghd_public_inventory.json](cghd_public_inventory.json). [CGHD public tree](https://huggingface.co/datasets/lowercaseonly/cghd/tree/44a246d1dc41758ff46c26bd69dccd43d2055eba)

The preparer drops whole images containing unsupported class names or invalid boxes. Existing `outputs/dataset_analysis/class_distribution.csv` is a historical raw class tally, and `issues.csv` records earlier missing and invalid annotations. Its vocabulary includes text, junction, and also labels outside the 58-class model such as explanatory and unknown. Those historical counts do not establish the trained or test class distribution.

CGHD contains multiple photos per drawing and multiple drawings per circuit, so an image-level hash filter alone would not establish topology or symbol-instance independence. A credible cleaned split needs source revision, image hashes, drawing and circuit group IDs, designer IDs and complete lineage through the initialization checkpoint. [CGHD dataset record](https://zenodo.org/records/17469897)

## Local analog corpus

170 images, 163 usable YOLO label sidecars, 6 missing sidecars and 0 malformed rows. Byte-exact duplicates: 0. near-duplicate candidates: 0. Resolution spread: 26 unique resolutions, 56,834–12,192,768 pixels. 2 portrait, 168 landscape.

The folder has no source class dictionary or train membership manifest. Representative existing annotation crops show class 0 as a circle with polarity marks, class 1 as zigzag resistors, class 2 as arrow-in-circle current sources, class 3 as inductors and class 4 as capacitors with varied plate styles. The three unambiguous diagnostic mappings are 0 → voltage.dc, 1 → resistor and 3 → inductor. Current sources have no direct checkpoint class. A single capacitor ID cannot resolve the checkpoint's polarized and unpolarized split. The visually distinct `circuit6.png` shares a stem with `circuit6.jpg`. the existing sidecar describes the JPG, so the PNG was prediction-only. No bounding box was created or altered. Raw support was ID 0: 113, ID 1: 583, ID 2: 132, ID 3: 157, ID 4: 122.

The drawings and framing are visually similar and lack author IDs or netlists. Local metrics cannot establish held-out topology or style performance. Text, junctions, terminals and crossovers are unannotated for this corpus.

## Independent logic corpus

The independently collected DLC-OD corpus is described as 295 sketches from 20 participants. The deposited archive contains Roboflow export v5 and has an identifiable source and class dictionary. The archive MD5 matched the published checksum. Its published train, valid and test folder names are for its own benchmark. All 295 images were included as a cross-dataset corpus for InkCircuit because its documented training lineage references CGHD and the parent artifact is unavailable for stronger verification. No claim of proven pretraining exclusion is made. Credit for the example imagery and annotations goes to Noha ElMasry, Fahima Maghraby, and Mohamed Waleed Fakhr under CC BY 4.0. The panels add model predictions and scoring overlays. [DLC-OD dataset record](https://zenodo.org/records/22553254)

294 images had usable labels. One invalid normalized annotation caused its whole image to be excluded from scoring and retained for inference. The audit supplies the file and line. Exact duplicate groups: 0. near-duplicate candidates: 0. Cross-corpus hits: 0 exact and 0 near. Resolution spread: 187 unique resolutions, 36,108–1,960,200 pixels. 153 landscape, 142 portrait.

In a scoring-only sensitivity check, clipping the out-of-bounds edge by 0.0050 px restored the excluded image and changed mAP@50 from 0.516 to 0.515. The primary result keeps the stricter annotation policy. The sensitivity check leaves the source annotation unchanged. See [annotation_boundary_sensitivity.json](annotation_boundary_sensitivity.json).

Exact checks use SHA-256 of original file bytes. Near checks use Hamming distance ≤12 on a 256-bit grayscale difference hash. This screen can miss crops, rotation, compression or redrawn variants. Visual and metadata grouping are still needed to rule out drawing and topology leakage, particularly against unavailable CGHD manifests.

| DLC ID | DLC class | InkCircuit class |
|---:|---|---|
| 0 | AND | and |
| 1 | NAND | nand |
| 2 | NOR | nor |
| 3 | NOT | not |
| 4 | OR | or |
| 5 | XNOR | Unscored, no equivalent |
| 6 | XOR | xor |

XNOR ground truth is excluded from support. Predictions of mapped labels on XNOR or other unannotated symbols can count as false positives under the six-class protocol. Predictions outside the six-class mapping are preserved and can contribute to misses of mapped classes, but their precision is undefined here. The separately published Digitize-HCD archive was identified and not scored in this run. DLC-OD supplied the executable independent corpus. [Digitize-HCD data paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11808513/)
