# Error analysis

## Counts and localization

- External logic corpus: 342 FP and 457 FN. FP diagnostic decomposition: 2 duplicate. 171 different mapped class. 44 low-overlap same class. 125 background or unlabeled.
- Local analog diagnostic: 163 FP and 35 FN. FP diagnostic decomposition: 2 duplicate. 0 different mapped class. 29 low-overlap same class. 132 background or unlabeled.
- Small mapped boxes (area <32² pixels at the 640 px scaled input): external 13/61 missed. local 0/0 missed.
- Top external mapped overlap-of-wrong-class pairs: nor → or (58), xor → or (31), nand → and (30), and → or (29), nand → or (7), not → and (3), not → or (2), or → and (2).
- Top local mapped overlap-of-wrong-class pairs: None at IoU ≥0.50 among mapped classes.

The FP labels are geometric diagnostics, not manual adjudications. A class-aware prediction overlapping an already matched instance is a duplicate candidate. A background-or-unlabeled result can be a genuine box outside the published annotation scope. Near misses of the same class at IoU 0.10–<0.50 are localization candidates.

## Cross-taxonomy errors

At confidence 0.25 and IoU ≥0.50, **128 of 132 local current-source boxes overlapped a prediction labeled voltage.dc**. That direction of confusion matters for simulation because the two source types produce different netlists. It also explains most unmatched voltage predictions. The model calling 120 of 122 local generic capacitor annotations unpolarized cannot establish subtype accuracy.

59 of 156 excluded XNOR reference boxes overlapped a highest-confidence XOR prediction at the same settings. XNOR has no equivalent output class. These are supplementary overlap counts on genuine existing labels, separate from mapped AP.

## Text, junctions and crossovers

The local corpus predictions above 0.25 include text: 1173, junction: 1344, crossover: 3, terminal: 2. Neither corpus has exhaustive reference boxes for those classes, so these counts are proposal volume only. False text, junction or crossover rates cannot be measured from them. The original-class confidence and box coordinates remain in the prediction JSON files for later review.

The smallest and visually confusable classes need additional adjudicated data. Review in particular the mapped overlap pairs, XNOR versus XOR, resistor/capacitor variants, voltage versus current sources, and junction versus crossover versus terminal. With the current annotations it is possible to observe mismatches but impossible to apportion all gaps between model limitations, missing labels, class imbalance and domain shift.

## Saved examples

In each annotated panel the ground-truth boxes are on the left and predictions are on the right. Green denotes a match at the fixed operating point. Red marks a missed reference or unmatched prediction. The failure folders contain high-error examples and the success folders contain the best observed cases. Filenames identify the original images.

- [External predictions](predictions/), [failure panels](failure_examples/), and [success panels](success_examples/).
- [Local analog diagnostics](diagnostics/local/) with separate predictions and overlays for each perturbation.
