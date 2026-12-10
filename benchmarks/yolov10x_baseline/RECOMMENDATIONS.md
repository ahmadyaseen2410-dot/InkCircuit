# InkCircuit V2 recommendations

**Keep YOLOv10x as the frozen comparison baseline. Plan targeted fine-tuning after the dataset audit and holdout are complete. There is not enough evidence to justify replacing the architecture or deploying this checkpoint without review.**

The independent benchmark measured 0.516 mAP@50, 0.562 recall and 457 misses across six mapped classes. The local corpus addresses three analog classes with unverified exposure. A production decision must include text and topology classes and the analog components actually carried into a netlist.

1. Recover exact CGHD revision, prepared YAML, train and validation manifests, the pilot checkpoint and logs. Quarantine candidate holdouts until image, drawing, circuit and author-group overlap is checked across both stages.
2. Freeze a newly collected V2 test set by author and circuit family. Include repeated components, rotation, clutter, real shadows and photographed or scanned pages. Adjudicate box edges and near-equivalent classes. Target at least 30 instances per class for screening and substantially more across different writers for critical classes.
3. Prioritize the current-source versus voltage-source confusion and keep an explicit review step for ambiguous sources. Add and verify annotations for text, junctions, terminals, crossovers and supported analog types. Resolve capacitor subtypes before collecting hard negatives.
4. Prioritize XOR, NAND and NOR, the three poorly performing external classes. Address the measured rotation and blur sensitivity. Assemble paired rotated and original drawings, reconcile box extent rules, and test whether targeted data, class balancing or higher-resolution inference improves small or dense symbols. Select models and confidence thresholds on a separate development split and lock them before retest.
5. Re-run this frozen benchmark and compare end-to-end topology accuracy on reviewed graphs. Keep human review for ambiguous crossings, electrical labels and topology changes until their failure rates are characterized.

The next release gate should use both per-class bounds and circuit-level checks. Aggregate mAP cannot protect against a single missed voltage source or a false connection that changes the simulation.
